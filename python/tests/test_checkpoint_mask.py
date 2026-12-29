"""RL v3 reward/training wiring (docs/rl-v3-design.md §4.3/§4.4/§6.3).

Covers: SL rows excluded from the value loss (value head learns only from
terminal ±1/0 RL outcomes), history-plane stem zeroing at warm-start, and
the checkpoint inference-mask metadata contract.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from chessgo.checkpoint_mask import mask_for_checkpoint
from chessgo.constants import INVALID_POLICY_INDEX, REPLAY_MAX_LEGAL_MOVES
from chessgo.model import ModelConfig
from chessgo.trainer import TrainConfig, Trainer, read_checkpoint_metadata


def _tiny_trainer(**train_kwargs) -> Trainer:
    model_cfg = ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    defaults = dict(batch_size=4, warmup_steps=0, decay_steps=100, lr_max=0.01, lr_min=0.001, amp=False)
    defaults.update(train_kwargs)
    return Trainer(model_cfg, TrainConfig(**defaults), device="cpu", seed=3)


def _value_fixture(count: int = 2):
    base = torch.zeros((count, 4096))
    promo = torch.zeros(4)
    wdl = torch.tensor([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])[:count]
    policy_index = torch.full((count, 32), INVALID_POLICY_INDEX, dtype=torch.long)
    policy_index[:, 0] = 0
    probs = torch.zeros((count, 32))
    probs[:, 0] = 1.0
    legal = torch.full((count, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=torch.long)
    legal[:, 0] = 0
    counts = torch.ones(count, dtype=torch.long)
    values = torch.ones(count, dtype=torch.long)
    return base, promo, wdl, policy_index, probs, legal, counts, values


def test_sl_rows_contribute_zero_value_loss_and_gradient() -> None:
    base, promo, wdl_raw, policy_index, probs, legal, counts, values = _value_fixture()
    wdl = wdl_raw.clone().requires_grad_(True)
    row_losses = torch.nn.functional.cross_entropy(wdl_raw, torch.tensor([2, 2]), reduction="none")

    losses = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        source=torch.tensor([0, 1]),  # row 1 is sl-general
        sl_value_weight=0.0,
    )
    # Value loss is exactly the RL row's loss; accuracy likewise.
    assert losses["value_loss"].item() == pytest.approx(float(row_losses[0]), abs=1e-6)
    assert losses["value_accuracy"].item() == pytest.approx(1.0)
    losses["weighted_value_loss"].backward()
    assert wdl.grad is not None
    assert wdl.grad[1].abs().sum().item() == 0.0  # SL row: no value gradient
    assert wdl.grad[0].abs().sum().item() > 0.0


def test_all_sl_batch_value_loss_is_finite_zero() -> None:
    base, promo, wdl, policy_index, probs, legal, counts, values = _value_fixture()
    losses = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        source=torch.tensor([1, 2]),
        sl_value_weight=0.0,
    )
    assert losses["value_loss"].item() == 0.0
    assert torch.isfinite(losses["total_loss"])


def test_sl_value_weight_partial_and_default_unchanged() -> None:
    base, promo, wdl, policy_index, probs, legal, counts, values = _value_fixture()
    row_losses = torch.nn.functional.cross_entropy(wdl, torch.tensor([2, 2]), reduction="none")
    source = torch.tensor([0, 2])
    weighted = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        source=source,
        sl_value_weight=0.5,
    )
    expected = (row_losses[0] + 0.5 * row_losses[1]) / 1.5
    assert weighted["value_loss"].item() == pytest.approx(float(expected), abs=1e-6)

    # No source tensor (legacy batches): sl_value_weight is a no-op.
    plain = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        probs,
        values,
        legal_move_index=legal,
        legal_move_count=counts,
        sl_value_weight=0.0,
    )
    assert plain["value_loss"].item() == pytest.approx(float(row_losses.mean()), abs=1e-6)


def test_stem_zeroing_output_invariance_and_gradient_flow(tmp_path) -> None:
    source_trainer = _tiny_trainer()
    ckpt = tmp_path / "sl_best.pt"
    source_trainer.save_checkpoint(ckpt, generation=1)

    fresh = _tiny_trainer()
    meta = fresh.load_weights_only(ckpt, zero_input_planes=(17, 18, 19))
    assert meta["zeroed_input_planes"] == [17, 18, 19]
    stem = fresh.model.stem.weight.detach()
    source_stem = source_trainer.model.stem.weight.detach()
    assert torch.equal(stem[:, (17, 18, 19)], torch.zeros_like(stem[:, (17, 18, 19)]))
    assert torch.equal(stem[:, :17], source_stem[:, :17])

    # At the warm-start instant the model cannot see planes 17-19 at all.
    fresh.model.eval()
    rng = np.random.default_rng(0)
    planes = rng.integers(0, 2, size=(2, 20, 8, 8)).astype(np.float32)
    flipped = planes.copy()
    flipped[:, 17:20] = 1.0 - flipped[:, 17:20]
    with torch.no_grad():
        out_a = fresh.model(torch.from_numpy(planes))
        out_b = fresh.model(torch.from_numpy(flipped))
    for a, b in zip(out_a, out_b):
        assert torch.allclose(a, b, atol=1e-6)

    # One optimizer step on history-varying data moves the zeroed slices.
    batch = {
        "planes": planes,
        "policy_index": np.zeros((2, 32), dtype=np.int64),
        "policy_probability": np.tile(np.eye(1, 32, dtype=np.float32), (2, 1)),
        "legal_move_count": np.full(2, 4, dtype=np.int64),
        "legal_move_index": np.tile(np.arange(4, dtype=np.int64), (2, REPLAY_MAX_LEGAL_MOVES // 4))[
            :, :REPLAY_MAX_LEGAL_MOVES
        ],
        "value": np.zeros(2, dtype=np.int64),
        "flags": np.zeros(2, dtype=np.int64),
        "source": np.zeros(2, dtype=np.int64),
    }
    batch["legal_move_index"][:] = INVALID_POLICY_INDEX
    batch["legal_move_index"][:, :4] = np.arange(4, dtype=np.int64)
    batch["planes"][:, 17:20] = 1.0
    metrics = fresh.train_step(batch)
    assert metrics["optimizer_stepped"] == 1.0
    assert metrics["history_plane_nonzero_fraction"] == 1.0
    assert metrics["sl_fraction"] == 0.0
    moved = fresh.model.stem.weight.detach()[:, 17:20].abs().sum().item()
    assert moved > 0.0


def test_load_weights_only_default_preserves_stem(tmp_path) -> None:
    source_trainer = _tiny_trainer()
    ckpt = tmp_path / "sl_best.pt"
    source_trainer.save_checkpoint(ckpt, generation=1)
    fresh = _tiny_trainer()
    meta = fresh.load_weights_only(ckpt)
    assert meta["zeroed_input_planes"] == []
    assert torch.equal(
        fresh.model.stem.weight.detach(), source_trainer.model.stem.weight.detach()
    )


def test_checkpoint_mask_metadata_precedence_and_legacy(tmp_path) -> None:
    # RL-style checkpoint: declares [] explicitly -> never masked, even with
    # the legacy filename.
    trainer = _tiny_trainer(inference_zero_planes=())
    rl_path = tmp_path / "finalstockfish.pt"
    trainer.save_checkpoint(rl_path, generation=1, extra={"source": "Lichess/chess-position-evaluations x"})
    assert mask_for_checkpoint(str(rl_path)) == ()
    metadata = read_checkpoint_metadata(rl_path)
    assert metadata["inference_zero_planes"] == []

    # SL-style checkpoint: declares the mask under an ordinary name.
    trainer_masked = _tiny_trainer(inference_zero_planes=(17, 18, 19))
    sl_path = tmp_path / "best.pt"
    trainer_masked.save_checkpoint(sl_path, generation=1)
    assert mask_for_checkpoint(str(sl_path)) == (17, 18, 19)

    # Legacy checkpoint without the key: filename rule applies, and the
    # top-level metadata key is absent (None).
    payload = torch.load(rl_path, map_location="cpu", weights_only=False)
    payload["extra"].pop("inference_zero_planes", None)
    payload["extra"]["source"] = "some/human-games"
    legacy_path = tmp_path / "finalstockfish_legacy.pt"
    torch.save(payload, legacy_path)
    assert read_checkpoint_metadata(legacy_path)["inference_zero_planes"] is None
    assert mask_for_checkpoint(str(legacy_path)) == ()
    legacy_named = tmp_path / "finalstockfish.pt"
    torch.save(payload, legacy_named)
    assert mask_for_checkpoint(str(legacy_named)) == (17, 18, 19)

    # Legacy source-marker rule under a retrain name.
    payload["extra"]["source"] = "someone/chess-stockfish (from Lichess/chess-position-evaluations)"
    dec_path = tmp_path / "dec23.pt"
    torch.save(payload, dec_path)
    assert mask_for_checkpoint(str(dec_path)) == (17, 18, 19)


def test_train_config_roundtrip_normalizes_zero_planes() -> None:
    cfg = TrainConfig.from_dict({"inference_zero_planes": [17, 18, 19], "sl_value_weight": 0.0})
    assert cfg.inference_zero_planes == (17, 18, 19)
    assert cfg.sl_value_weight == 0.0
    assert TrainConfig.from_dict(cfg.to_dict()).inference_zero_planes == (17, 18, 19)
    # Old checkpoints without the new fields default to legacy behaviour.
    legacy = TrainConfig.from_dict({"batch_size": 128})
    assert legacy.inference_zero_planes == ()
    assert legacy.sl_value_weight == 1.0
    assert legacy.history_unmask is False
