from __future__ import annotations

import copy
import socket
import struct

import numpy as np
import pytest
import torch

from chessgo.config import config_from_dict
from chessgo.constants import (
    ENCODED_BYTES,
    INPUT_PLANES,
    INVALID_POLICY_INDEX,
    MAX_POLICY_INDEX,
    NEURAL_MAGIC,
    NEURAL_VERSION,
    REPLAY_MAX_LEGAL_MOVES,
)
from chessgo.encoding import pack_planes
from chessgo.model import ChessNet, ModelConfig, gather_action_logits, parameter_count, wdl_to_value
from chessgo.protocol import (
    EvalRequest,
    EvalResponse,
    ProtocolError,
    pack_request,
    pack_response,
    read_request,
    read_response,
)
from chessgo.replay import ReplayBuffer, make_synthetic_shard
from chessgo.trainer import (
    CHECKPOINT_FORMAT,
    TrainConfig,
    Trainer,
    learning_rate,
    load_model_from_checkpoint,
    read_checkpoint_metadata,
    training_steps_for_generation,
)


def _tiny_model() -> ChessNet:
    return ChessNet(ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4))


def _sample_planes(batch: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.integers(0, 2, size=(batch, INPUT_PLANES, 8, 8)).astype(np.float32))


def test_mini_model_shape_parameter_count_and_eval() -> None:
    model = ChessNet(ModelConfig())
    count = parameter_count(model)
    # PLAN.md lists Mini as ~0.4M parameters.
    assert 350_000 <= count <= 550_000, count
    planes = _sample_planes(3)
    model.eval()
    output = model(planes)
    assert output.base_logits.shape == (3, 4096)
    assert output.promo_bias.shape == (4,)
    assert output.wdl_logits.shape == (3, 3)
    assert torch.isfinite(output.base_logits).all()
    assert torch.isfinite(output.wdl_logits).all()
    # Zero-initialised value head: untrained network is near 0 value.
    values = wdl_to_value(output.wdl_logits)
    assert values.shape == (3,)
    assert torch.allclose(values, torch.zeros(3), atol=1e-6)

    legal_indices = torch.tensor([[0, 65, 19519, 0], [100, 200, 300, 400], [4096, 4097, 4098, 4099]])
    legal_mask = torch.tensor([[True, True, True, False], [True, True, True, True], [True, False, False, False]])
    with torch.no_grad():
        values, probs = model.evaluate_indices(planes, legal_indices, legal_mask)
    assert probs.shape == (3, 4)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert probs[0, 3].item() == 0.0
    assert probs[2, 1].item() == 0.0 and probs[2, 2].item() == 0.0
    assert values.shape == (3,)
    assert ((values >= -1) & (values <= 1)).all()

    with pytest.raises(ValueError):
        model(torch.zeros((1, 55, 8, 8)))


def test_factorized_policy_head_promotion_bias_and_gather() -> None:
    model = _tiny_model()
    model.eval()
    planes = _sample_planes(1)
    with torch.no_grad():
        output = model(planes)
        output.promo_bias.copy_(torch.tensor([0.5, -0.25, 1.0, 0.0]))
        output = model(planes)
        base = output.base_logits
        from_sq, to_sq = 12, 20
        base_index = from_sq * 64 + to_sq
        indices = torch.tensor(
            [[base_index, base_index | (1 << 12), base_index | (2 << 12), base_index | (4 << 12), 0xFFFF]]
        )
        gathered = gather_action_logits(base, output.promo_bias, indices)
        expected = torch.tensor(
            [
                [
                    base[0, base_index].item(),
                    base[0, base_index].item() + 0.5,
                    base[0, base_index].item() - 0.25,
                    base[0, base_index].item() + 0.0,
                    base[0, 0].item() + 0.0,  # invalid padding -> dummy index 0, no promo bias
                ]
            ]
        )
        assert torch.allclose(gathered, expected, atol=1e-6)
        # Padding index must be masked by evaluate_indices and receive no probability.
        legal_indices = torch.tensor([[base_index, base_index | (1 << 12), 0xFFFF]])
        mask = torch.tensor([[True, True, False]])
        _, probs = model.evaluate_indices(planes, legal_indices, mask)
        assert probs[0, 2].item() == 0.0
        assert probs[0, :2].sum().item() == pytest.approx(1.0, abs=1e-5)


def test_protocol_pack_and_socket_roundtrip() -> None:
    planes = np.zeros((INPUT_PLANES, 8, 8), dtype=np.uint8)
    planes[0, 0, 0] = 1
    flat = pack_planes(planes)
    request = EvalRequest(
        model_id=7,
        positions=[flat, flat],
        legal_indices=[[0, 65, 19519], [4096]],
    )
    payload = pack_request(request)
    header = struct.unpack_from("<IIIIII", payload, 0)
    assert header == (NEURAL_MAGIC, NEURAL_VERSION, 2, 7, INPUT_PLANES, ENCODED_BYTES)
    # 24-byte v2 header + 2 x (160 + 2) + 3*2 + 1*2 bytes
    assert len(payload) == 24 + 2 * (ENCODED_BYTES + 2) + 8

    left, right = socket.socketpair()
    try:
        left.sendall(payload)
        parsed = read_request(right)
        assert parsed.model_id == 7
        assert parsed.positions == [flat, flat]
        assert parsed.legal_indices == [[0, 65, 19519], [4096]]

        responses = [EvalResponse(value=0.25, policy=[0.2, 0.3, 0.5]), EvalResponse(value=-1.0, policy=[1.0])]
        left.sendall(pack_response(responses))
        parsed_responses = read_response(right)
        assert parsed_responses[0].value == pytest.approx(0.25)
        assert parsed_responses[0].policy == pytest.approx([0.2, 0.3, 0.5])
        assert parsed_responses[1].value == pytest.approx(-1.0)
        assert parsed_responses[1].policy == pytest.approx([1.0])
    finally:
        left.close()
        right.close()


def test_dual_featureset_checkpoints_and_v1_frames(tmp_path) -> None:
    """Old (56-plane) and new (20-plane) checkpoints coexist on one server."""
    from chessgo.constants import LEGACY_ENCODED_BYTES, LEGACY_INPUT_PLANES

    tiny = dict(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    paths = {}
    for planes, name in ((INPUT_PLANES, "new.pt"), (LEGACY_INPUT_PLANES, "old.pt")):
        trainer = Trainer(ModelConfig(input_planes=planes, **tiny), TrainConfig(), device="cpu", seed=3)
        path = tmp_path / name
        trainer.save_checkpoint(path, generation=1)
        paths[planes] = path
        metadata = read_checkpoint_metadata(path)
        assert metadata["input_planes"] == planes
        assert metadata["featureset"] == ("nohistory20" if planes == 20 else "history56")
        loaded = load_model_from_checkpoint(path)
        assert loaded.input_planes == planes
        out = loaded(torch.zeros(1, planes, 8, 8))
        assert out.base_logits.shape == (1, 4096)

    # A hand-built legacy v1 frame (16-byte header, 448-byte positions, as an
    # already-built old C++ binary sends) parses via the resolver.
    flat56 = bytes(LEGACY_ENCODED_BYTES)
    left, right = socket.socketpair()
    try:
        frame = struct.pack("<IIII", NEURAL_MAGIC, 1, 1, 3) + flat56 + struct.pack("<H", 1) + struct.pack("<H", 65)
        left.sendall(frame)
        parsed = read_request(right, resolve_input_planes=lambda _mid: LEGACY_INPUT_PLANES)
        assert parsed.input_planes == LEGACY_INPUT_PLANES
        assert parsed.positions == [flat56]
        assert parsed.legal_indices == [[65]]
    finally:
        left.close()
        right.close()

    # v2 packing of a 56-plane request round-trips and self-describes.
    request = EvalRequest(model_id=3, positions=[flat56], legal_indices=[[65]])
    assert request.input_planes == LEGACY_INPUT_PLANES
    left, right = socket.socketpair()
    try:
        left.sendall(pack_request(request))
        parsed = read_request(right)
        assert parsed.input_planes == LEGACY_INPUT_PLANES
        assert parsed.positions == [flat56]
    finally:
        left.close()
        right.close()


def test_protocol_rejects_malformed_frames() -> None:
    flat = bytes(ENCODED_BYTES)
    with pytest.raises(ProtocolError):
        pack_request(EvalRequest(model_id=0, positions=[flat], legal_indices=[]))
    with pytest.raises(ProtocolError):
        pack_request(EvalRequest(model_id=0, positions=[b"x"], legal_indices=[[0]]))
    with pytest.raises(ProtocolError):
        pack_request(EvalRequest(model_id=0, positions=[flat], legal_indices=[[20480]]))
    with pytest.raises(ProtocolError):
        pack_request(EvalRequest(model_id=-1, positions=[flat], legal_indices=[[]]))
    with pytest.raises(ProtocolError):
        pack_request(EvalRequest(model_id=0, positions=[], legal_indices=[]))
    with pytest.raises(ProtocolError):
        pack_response([])
    with pytest.raises(ProtocolError):
        pack_response([EvalResponse(value=0.0, policy=[1.0] * 257)])

    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("<IIII", 0xDEADBEEF, 1, 1, 0))
        with pytest.raises(ProtocolError):
            read_request(right)
    finally:
        left.close()
        right.close()

    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("<III", NEURAL_MAGIC, 99, 1))
        with pytest.raises(ProtocolError):
            read_response(right)
    finally:
        left.close()
        right.close()


def test_learning_rate_schedule() -> None:
    cfg = TrainConfig(lr_max=0.1, lr_min=0.01, warmup_steps=10, decay_steps=110)
    assert learning_rate(0, cfg) == pytest.approx(0.01)
    assert learning_rate(9, cfg) == pytest.approx(0.1)
    assert learning_rate(10, cfg) == pytest.approx(0.1)
    assert learning_rate(60, cfg) == pytest.approx(0.055)
    assert learning_rate(110, cfg) == pytest.approx(0.01)
    assert learning_rate(1000, cfg) == pytest.approx(0.01)
    no_warmup = TrainConfig(lr_max=0.1, lr_min=0.01, warmup_steps=0, decay_steps=10)
    assert learning_rate(0, no_warmup) == pytest.approx(0.1)
    assert learning_rate(10, no_warmup) == pytest.approx(0.01)


def test_losses_are_finite_and_trainer_overfits_batch() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    trainer = Trainer(
        ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4),
        TrainConfig(
            batch_size=16,
            lr_max=0.2,
            lr_min=0.05,
            warmup_steps=0,
            decay_steps=100,
            weight_decay=0.0,
            amp=False,
        ),
        device="cpu",
        seed=1,
    )
    rng = np.random.default_rng(42)
    batch_size = 16
    batch = {
        "planes": rng.integers(0, 2, size=(batch_size, INPUT_PLANES, 8, 8)).astype(np.float32),
        "policy_index": np.full((batch_size, 32), INVALID_POLICY_INDEX, dtype=np.int64),
        "policy_probability": np.zeros((batch_size, 32), dtype=np.float32),
        "legal_move_count": np.full(batch_size, 4, dtype=np.int64),
        "legal_move_index": np.full(
            (batch_size, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.int64
        ),
        "flags": np.zeros(batch_size, dtype=np.int64),
        "value": rng.integers(-1, 2, size=batch_size).astype(np.int64),
    }
    for row in range(batch_size):
        moves = rng.choice(19520, size=3, replace=False)
        batch["policy_index"][row, :3] = moves
        probs = np.array([0.6, 0.3, 0.1], dtype=np.float32)
        batch["policy_probability"][row, :3] = probs
        decoy = next(index for index in range(19520) if index not in set(moves.tolist()))
        batch["legal_move_index"][row, :4] = [*moves.tolist(), decoy]

    # All-invalid policy row should still give a finite zero policy loss for that row.
    masked = copy.deepcopy(batch)
    masked["policy_index"][0] = INVALID_POLICY_INDEX
    masked["policy_probability"][0] = 0.0
    output = trainer.model(torch.from_numpy(masked["planes"]))
    losses = trainer.compute_losses(
        (output.base_logits, output.promo_bias, output.wdl_logits),
        torch.from_numpy(masked["policy_index"]),
        torch.from_numpy(masked["policy_probability"]),
        torch.from_numpy(masked["value"]),
        legal_move_index=torch.from_numpy(masked["legal_move_index"]),
        legal_move_count=torch.from_numpy(masked["legal_move_count"]),
        flags=torch.from_numpy(masked["flags"]),
        adjudicated_value_weight=0.0,
    )
    for name in (
        "total_loss",
        "policy_loss",
        "value_loss",
        "policy_confidence",
        "policy_entropy",
        "policy_target_entropy",
    ):
        assert torch.isfinite(losses[name]), name
    assert losses["policy_loss"].item() >= 0.0
    assert 0.0 < losses["policy_confidence"].item() <= 1.0
    assert losses["policy_entropy"].item() >= 0.0

    losses_before = []
    for _ in range(30):
        metrics = trainer.train_step(batch)
        losses_before.append(metrics["total_loss"])
    early = float(np.mean(losses_before[:3]))
    late = float(np.mean(losses_before[-3:]))
    assert late < early * 0.5, (early, late)
    assert trainer.global_step == 30
    assert trainer.history[-1]["step"] == 30
    # Both heads improve on the repeated batch (total loss also trends down).
    assert trainer.history[-1]["policy_loss"] < trainer.history[0]["policy_loss"]
    assert trainer.history[-1]["value_loss"] < trainer.history[0]["value_loss"]
    # Confidence need not rise monotonically from a random init (a He-init
    # random policy can start spuriously sharp and fitting the 0.6-max
    # target distribution softens it); loss improvement above is the
    # overfitting signal. Just require a sane final confidence.
    assert trainer.history[-1]["policy_confidence"] > 0.4
    assert trainer.history[-1]["policy_entropy"] >= 0.0  # init-dependent direction; see above
    assert losses_before[-1] < 1.2


def test_trainer_checkpoint_save_load_resume(tmp_path) -> None:
    model_cfg = ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    train_cfg = TrainConfig(
        batch_size=8,
        lr_max=0.05,
        lr_min=0.005,
        warmup_steps=2,
        decay_steps=50,
        amp=False,
    )
    shard = tmp_path / "s.cgr"
    make_synthetic_shard(shard, 24, seed=5)
    replay = ReplayBuffer()
    replay.add_shard_file(shard)
    trainer = Trainer(model_cfg, train_cfg, device="cpu", seed=123)
    first = trainer.train_steps(replay, 4)
    assert len(first) == 4
    checkpoint = tmp_path / "ckpt.pt"
    info = trainer.save_checkpoint(checkpoint, generation=3, extra={"note": "test"})
    assert info["format"] == CHECKPOINT_FORMAT
    assert info["generation"] == 3
    assert info["global_step"] == 4

    metadata = read_checkpoint_metadata(checkpoint)
    assert metadata["generation"] == 3
    assert metadata["global_step"] == 4
    # save_checkpoint merges the declared inference mask (RL v3 §4.3).
    assert metadata["extra"] == {"note": "test", "inference_zero_planes": []}
    assert metadata["model_config"] == model_cfg.to_dict()

    # Eval-mode loader returns same weights.
    eval_model = load_model_from_checkpoint(checkpoint, "cpu")
    trainer.model.eval()
    planes = _sample_planes(2, seed=9)
    with torch.no_grad():
        expected = trainer.model(planes)
        actual = eval_model(planes)
    assert torch.allclose(expected.base_logits, actual.base_logits)
    assert torch.allclose(expected.wdl_logits, actual.wdl_logits)

    # A fresh trainer restores optimizer/global step and continues.
    resumed = Trainer(model_cfg, train_cfg, device="cpu", seed=None)
    loaded = resumed.load_checkpoint(checkpoint)
    assert loaded["generation"] == 3
    assert resumed.global_step == 4
    assert resumed.current_lr() == pytest.approx(trainer.current_lr())
    assert trainer.history[-1]["total_loss"] == resumed.history[-1]["total_loss"]

    # Config mismatch is rejected.
    wrong = Trainer(ModelConfig(channels=8, blocks=1, embedding=4), train_cfg, device="cpu")
    with pytest.raises(ValueError):
        wrong.load_checkpoint(checkpoint, strict_config=True)
    # Atomic save leaves no temporary file behind.
    assert not checkpoint.with_name(checkpoint.name + ".tmp").exists()
    bogus = tmp_path / "not_a_checkpoint.pt"
    torch.save({"format": "something-else"}, bogus)
    with pytest.raises(ValueError):
        read_checkpoint_metadata(bogus)

    # The remaining smoke loop uses the resumed trainer normally.
    more = resumed.train_steps(replay, 3)
    assert len(more) == 3
    assert resumed.global_step == 7


def test_full_legal_policy_ce_and_metrics() -> None:
    import math

    # Legal moves include two promotions, one at MAX_POLICY_INDEX (outside any
    # sparse top-32 target), and one non-target legal move per row.
    a = 0
    b = (1 << 12) | 1  # base 1, promotion class 1
    c = (4 << 12) | 2  # base 2, promotion class 4
    d = MAX_POLICY_INDEX  # 20479 = (4 << 12) | 4095
    assert d == 20479

    base = torch.full((2, 4096), -50.0)
    # Non-legal square with huge logit must be ignored by masking.
    base[:, 3] = 100.0
    base[0, 0], base[0, 1], base[0, 2], base[0, 4095] = 2.0, 0.0, 1.0, -1.0
    base[1, 0], base[1, 2], base[1, 4095] = 2.0, 1.0, 0.0
    promo_bias = torch.zeros(4)
    wdl_logits = torch.zeros((2, 3))

    policy_index = torch.full((2, 32), INVALID_POLICY_INDEX, dtype=torch.long)
    policy_index[0, 0] = a
    policy_index[0, 1] = b
    policy_index[1, 0] = c
    policy_probability = torch.zeros((2, 32))
    policy_probability[0, 0] = 0.75
    policy_probability[0, 1] = 0.25
    policy_probability[1, 0] = 1.0

    legal = torch.full((2, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=torch.long)
    legal[0, :4] = torch.tensor([a, b, c, d])
    legal[1, :3] = torch.tensor([a, c, d])
    counts = torch.tensor([4, 3])
    flags = torch.zeros(2, dtype=torch.long)

    losses = Trainer.compute_losses(
        (base, promo_bias, wdl_logits),
        policy_index,
        policy_probability,
        torch.tensor([1, -1]),
        legal_move_index=legal,
        legal_move_count=counts,
        flags=flags,
    )

    row0_logits = torch.tensor([2.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    row1_logits = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
    log_p0 = torch.log_softmax(row0_logits, dim=0)
    log_p1 = torch.log_softmax(row1_logits, dim=0)
    expected_policy_loss = 0.5 * (
        -(0.75 * log_p0[0] + 0.25 * log_p0[1]) - log_p1[1]
    )
    p0 = row0_logits.softmax(0)
    p1 = row1_logits.softmax(0)
    expected_entropy = 0.5 * (
        -(p0 * torch.log(p0)).sum() -(p1 * torch.log(p1)).sum()
    )
    expected_confidence = 0.5 * (p0.max() + p1.max())
    expected_target_entropy = 0.5 * (
        -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    )

    assert losses["policy_loss"].item() == pytest.approx(float(expected_policy_loss), abs=1e-5)
    assert losses["policy_entropy"].item() == pytest.approx(float(expected_entropy), abs=1e-5)
    assert losses["policy_confidence"].item() == pytest.approx(float(expected_confidence), abs=1e-5)
    assert losses["policy_target_entropy"].item() == pytest.approx(
        expected_target_entropy, abs=1e-5
    )
    # Row 0 predicts its target top move; row 1 predicts a non-target legal move.
    assert losses["policy_top1_accuracy"].item() == pytest.approx(0.5)
    for key in ("total_loss", "value_loss", "value_accuracy"):
        assert torch.isfinite(losses[key]), key


def test_adjudicated_value_loss_exclusion_and_weighting() -> None:
    count = 2
    base = torch.zeros((count, 4096))
    promo = torch.zeros(4)
    # Row 0 predicts win correctly; row 1 strongly predicts loss instead of win.
    wdl = torch.tensor([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    policy_index = torch.full((count, 32), INVALID_POLICY_INDEX, dtype=torch.long)
    policy_index[:, 0] = 0
    probs = torch.zeros((count, 32))
    probs[:, 0] = 1.0
    legal = torch.full((count, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=torch.long)
    legal[:, 0] = 0
    counts = torch.ones(count, dtype=torch.long)
    values = torch.tensor([1, 1])
    flags = torch.tensor([0, 2])  # row 1 adjudicated
    row_losses = torch.nn.functional.cross_entropy(wdl, torch.tensor([2, 2]), reduction="none")

    excluded = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        flags=flags,
        adjudicated_value_weight=0.0,
    )
    assert excluded["value_loss"].item() == pytest.approx(float(row_losses[0]), abs=1e-6)
    assert excluded["value_accuracy"].item() == pytest.approx(1.0)

    weighted = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        flags=flags,
        adjudicated_value_weight=0.25,
    )
    expected_weighted_loss = (row_losses[0] + 0.25 * row_losses[1]) / 1.25
    assert weighted["value_loss"].item() == pytest.approx(float(expected_weighted_loss), abs=1e-6)
    assert weighted["value_accuracy"].item() == pytest.approx(1.0 / 1.25)

    unflagged = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
    )
    assert unflagged["value_loss"].item() == pytest.approx(float(row_losses.mean()), abs=1e-6)


def test_train_step_logs_adjudication_and_replay_generation_metadata() -> None:
    model_cfg = ModelConfig(
        channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4
    )
    trainer = Trainer(
        model_cfg,
        TrainConfig(
            batch_size=4,
            warmup_steps=0,
            decay_steps=10,
            amp=False,
            adjudicated_value_weight=0.0,
        ),
        device="cpu",
        seed=3,
    )
    batch_size = 4
    rng = np.random.default_rng(0)
    batch = {
        "planes": rng.integers(0, 2, size=(batch_size, INPUT_PLANES, 8, 8)).astype(np.float32),
        "policy_index": np.full((batch_size, 32), INVALID_POLICY_INDEX, dtype=np.int64),
        "policy_probability": np.zeros((batch_size, 32), dtype=np.float32),
        "legal_move_count": np.full(batch_size, 3, dtype=np.int64),
        "legal_move_index": np.full(
            (batch_size, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.int64
        ),
        "value": np.array([1, -1, 0, 1], dtype=np.int64),
        "flags": np.array([0, 2, 0, 2], dtype=np.int64),
        "generation": np.array([1, 4, 2, 3], dtype=np.int64),
        "game_id": np.array([10, 11, 12, 13], dtype=np.int64),
        "ply": np.array([0, 1, 2, 3], dtype=np.int64),
    }
    for row in range(batch_size):
        targets = [row, row + 100]
        batch["policy_index"][row, :2] = targets
        batch["policy_probability"][row, :2] = [0.4, 0.6]
        batch["legal_move_index"][row, :3] = [targets[0], targets[1], row + 200]

    metrics = trainer.train_step(batch)
    assert metrics["step"] == 1.0
    assert metrics["adjudicated_fraction"] == pytest.approx(0.5)
    assert metrics["replay_generation_mean"] == pytest.approx(2.5)
    assert metrics["replay_generation_min"] == pytest.approx(1.0)
    assert metrics["replay_generation_max"] == pytest.approx(4.0)
    for key in (
        "total_loss",
        "policy_loss",
        "value_loss",
        "value_accuracy",
        "policy_top1_accuracy",
        "policy_confidence",
        "policy_entropy",
        "policy_target_entropy",
    ):
        assert np.isfinite(metrics[key]), key


def test_training_steps_for_generation_and_train_config_validation() -> None:
    cfg = TrainConfig(batch_size=100, replay_ratio=3.0, min_train_steps_per_generation=2)
    assert training_steps_for_generation(0, cfg) == 0
    assert training_steps_for_generation(-5, cfg) == 0
    assert training_steps_for_generation(20, cfg) == 2  # raw 0.6 -> clamped to min 2
    assert training_steps_for_generation(50, cfg) == 2
    assert training_steps_for_generation(100, cfg) == 3
    assert training_steps_for_generation(1000, cfg) == 30

    cfg2 = TrainConfig(batch_size=128, replay_ratio=4.0, min_train_steps_per_generation=1)
    assert training_steps_for_generation(1, cfg2) == 1
    assert training_steps_for_generation(96, cfg2) == 3

    defaults = config_from_dict({"train": {}})
    assert defaults.train.replay_ratio == 3.0
    assert defaults.train.min_train_steps_per_generation == 1
    assert defaults.train.recent_fraction == 0.6
    assert defaults.train.recent_generations == 4
    assert defaults.train.adjudicated_value_weight == 0.0
    tuned = config_from_dict(
        {
            "train": {
                "replay_ratio": 4.5,
                "min_train_steps_per_generation": 2,
                "recent_fraction": 0.5,
                "recent_generations": 2,
                "adjudicated_value_weight": 0.25,
            }
        }
    )
    assert tuned.train.replay_ratio == 4.5
    assert tuned.train.min_train_steps_per_generation == 2
    assert tuned.train.recent_fraction == 0.5
    assert tuned.train.recent_generations == 2
    assert tuned.train.adjudicated_value_weight == 0.25

    invalid = [
        {"train": {"train_steps_per_generation": 5}},
        {"train": {"replay_ratio": 0}},
        {"train": {"replay_ratio": -1.0}},
        {"train": {"replay_ratio": float("nan")}},
        {"train": {"min_train_steps_per_generation": 0}},
        {"train": {"recent_fraction": -0.1}},
        {"train": {"recent_fraction": 1.1}},
        {"train": {"recent_generations": 0}},
        {"train": {"adjudicated_value_weight": -0.01}},
        {"train": {"adjudicated_value_weight": 1.01}},
    ]
    for payload in invalid:
        with pytest.raises(ValueError):
            config_from_dict(payload)
