from __future__ import annotations

import copy
import socket
import struct

import numpy as np
import pytest
import torch

from chessgo.constants import ENCODED_BYTES, INPUT_PLANES, NEURAL_MAGIC, NEURAL_VERSION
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
                    base[0, 4095].item() + 0.0,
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
    planes = np.zeros((56, 8, 8), dtype=np.uint8)
    planes[0, 0, 0] = 1
    flat = pack_planes(planes)
    request = EvalRequest(
        model_id=7,
        positions=[flat, flat],
        legal_indices=[[0, 65, 19519], [4096]],
    )
    payload = pack_request(request)
    header = struct.unpack_from("<IIII", payload, 0)
    assert header == (NEURAL_MAGIC, NEURAL_VERSION, 2, 7)
    # 16-byte header + 2 x (448 + 2) + 3*2 + 1*2 bytes
    assert len(payload) == 16 + 2 * 450 + 8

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
        left.sendall(struct.pack("<III", NEURAL_MAGIC, 2, 1))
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
            train_steps_per_generation=50,
        ),
        device="cpu",
        seed=1,
    )
    rng = np.random.default_rng(42)
    batch_size = 16
    batch = {
        "planes": rng.integers(0, 2, size=(batch_size, INPUT_PLANES, 8, 8)).astype(np.float32),
        "policy_index": np.full((batch_size, 32), 0xFFFF, dtype=np.int64),
        "policy_probability": np.zeros((batch_size, 32), dtype=np.float32),
        "value": rng.integers(-1, 2, size=batch_size).astype(np.int64),
    }
    for row in range(batch_size):
        moves = rng.choice(19520, size=3, replace=False)
        batch["policy_index"][row, :3] = moves
        probs = np.array([0.6, 0.3, 0.1], dtype=np.float32)
        batch["policy_probability"][row, :3] = probs

    # All-invalid policy row should still give a finite zero policy loss for that row.
    masked = copy.deepcopy(batch)
    masked["policy_index"][0] = 0xFFFF
    masked["policy_probability"][0] = 0.0
    output = trainer.model(torch.from_numpy(masked["planes"]))
    losses = trainer.compute_losses(
        (output.base_logits, output.promo_bias, output.wdl_logits),
        torch.from_numpy(masked["policy_index"]),
        torch.from_numpy(masked["policy_probability"]),
        torch.from_numpy(masked["value"]),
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
    # Fitting the repeated 3-way targets makes the predicted policy sharper.
    assert trainer.history[-1]["policy_confidence"] > trainer.history[0]["policy_confidence"]
    assert trainer.history[-1]["policy_entropy"] < trainer.history[0]["policy_entropy"]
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
        train_steps_per_generation=5,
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
    assert metadata["extra"] == {"note": "test"}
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
