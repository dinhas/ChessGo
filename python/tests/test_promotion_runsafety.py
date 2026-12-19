"""Promotion gate (SPRT/CI), run-safety and tuning-option tests."""

from __future__ import annotations

import contextlib
import math

import numpy as np
import pytest
import torch

from chessgo.config import config_from_dict
from chessgo.constants import INPUT_PLANES, INVALID_POLICY_INDEX, REPLAY_MAX_LEGAL_MOVES
from chessgo.match_runner import paired_candidate_scores, promotion_decision
from chessgo.model import ChessNet, ModelConfig, gather_action_logits, model_config_for_size, parameter_count
from chessgo.replay import ReplayBuffer, make_synthetic_shard
from chessgo.trainer import CODE_VERSION, TrainConfig, Trainer, read_checkpoint_metadata


# --------------------------------------------------------------------- SPRT
def test_sprt_promotes_only_on_credible_evidence() -> None:
    # 16-20 games at a 55% edge is well inside the continue region: the old
    # point-estimate gate promoted here, SPRT must not.
    weak = promotion_decision(11, 0, 9, promote_min_games=16)
    assert weak["decision"] == "continue" and weak["promoted"] is False
    assert weak["llr"] < weak["sprtUpper"]

    # Hundreds of games with a clear edge cross the upper boundary.
    strong = promotion_decision(340, 60, 200, promote_min_games=100)
    assert strong["decision"] == "promote" and strong["promoted"] is True
    assert strong["llr"] >= strong["sprtUpper"]

    # A clear deficit crosses the lower (reject) boundary.
    losing = promotion_decision(180, 40, 380, promote_min_games=100)
    assert losing["decision"] == "reject" and losing["promoted"] is False
    assert losing["llr"] <= losing["sprtLower"]

    # Below the minimum game count nothing promotes, however good the score.
    few = promotion_decision(20, 0, 0, promote_min_games=100)
    assert few["decision"] == "insufficient_games" and few["promoted"] is False

    # All draws carry no SPRT evidence either way.
    drawn = promotion_decision(0, 200, 0, promote_min_games=100)
    assert drawn["llr"] == pytest.approx(0.0) and drawn["promoted"] is False


def test_ci_promotion_requires_ci_clearing_half() -> None:
    # Point score 0.875 over 4 games with the fake CI used in orchestrator
    # tests clears 0.5; a modest edge over 20 games does not.
    edge = promotion_decision(7, 6, 7, method="ci", promote_score=0.55, promote_min_games=16)
    assert edge["promoted"] is False  # CI [~0.28, ~0.72] straddles 0.5
    sweep = promotion_decision(6, 0, 0, method="ci", promote_score=0.6, promote_min_games=4)
    assert sweep["promoted"] is True  # zero-variance CI [1, 1]


def test_paired_scores_and_paired_ci() -> None:
    details = [
        {"game": 0, "candidateResult": 1},
        {"game": 1, "candidateResult": 0},
        {"game": 2, "candidateResult": -1},
        {"game": 3, "candidateResult": 1},
    ]
    assert paired_candidate_scores(details) == [1.5, 1.0]
    assert paired_candidate_scores([{"game": 0, "plies": 3}]) is None
    assert paired_candidate_scores(None) is None

    # Consistent pair wins (candidate scores 2 or 1.5 in every pair) give a
    # tight paired CI that promotes under the CI gate even though the
    # aggregate count alone is unremarkable.
    decision = promotion_decision(
        15, 5, 0, method="ci", promote_score=0.55, promote_min_games=20,
        paired_scores=[2.0] * 8 + [1.5] * 2,
    )
    assert decision["pairedCi95"] is not None and decision["pairedCi95"][0] > 0.5
    assert decision["promoted"] is True


def test_promotion_config_validation() -> None:
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"games_vs_champion": 10, "promote_min_games": 16}})
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"promote_method": "point"}})
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"promote_alpha": 0.6, "promote_beta": 0.6}})
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"screening_visits": -1}})
    with pytest.raises(ValueError):
        config_from_dict({"selfplay": {"concurrent_games": 0}})
    with pytest.raises(ValueError):
        config_from_dict({"selfplay": {"fpu_reduction": -0.1}})
    # SPEC-style SPRT aliases canonicalise onto promote_*.
    aliased = config_from_dict({"eval": {"sprt_alpha": 0.1, "sprt_beta": 0.2}})
    assert aliased.eval.promote_alpha == 0.1 and aliased.eval.promote_beta == 0.2


# ------------------------------------------------------------------ trainer
def _tiny_trainer(tmp_path, **train_overrides):
    model_cfg = ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    params = dict(batch_size=4, lr_max=0.05, lr_min=0.005, warmup_steps=0, decay_steps=50, amp=False)
    params.update(train_overrides)
    trainer = Trainer(model_cfg, TrainConfig(**params), device="cpu", seed=7)
    shard = tmp_path / "s.cgr"
    make_synthetic_shard(shard, 32, seed=3)
    replay = ReplayBuffer()
    replay.add_shard_file(shard)
    return trainer, replay


def test_checkpoint_resume_validates_train_config_and_records_code_version(tmp_path) -> None:
    trainer, replay = _tiny_trainer(tmp_path, momentum=0.9, weight_decay=1e-4)
    trainer.train_steps(replay, 2)
    ckpt = tmp_path / "ck.pt"
    trainer.save_checkpoint(ckpt, generation=1)
    payload_meta = read_checkpoint_metadata(ckpt)
    assert payload_meta["code_version"] == CODE_VERSION

    # Momentum is an optimizer-dynamics field: changing it must fail strict
    # resume rather than silently inheriting the saved value.
    changed, _ = _tiny_trainer(tmp_path, momentum=0.5, weight_decay=1e-4)
    with pytest.raises(ValueError, match="train_config"):
        changed.load_checkpoint(ckpt, strict_config=True)

    # Sampling fields (batch_size) may be retuned; the resumed optimizer
    # groups still carry the current config's momentum/weight decay.
    retuned, _ = _tiny_trainer(tmp_path, momentum=0.9, weight_decay=1e-4, batch_size=8)
    info = retuned.load_checkpoint(ckpt, strict_config=True)
    assert info["code_version"] == CODE_VERSION
    assert retuned.optimizer.param_groups[0]["momentum"] == pytest.approx(0.9)
    assert retuned.optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert retuned.global_step == 2


def test_amp_overflow_attempt_does_not_advance_step_or_history(tmp_path) -> None:
    trainer, replay = _tiny_trainer(tmp_path)
    batch = replay.sample_batch(4, rng=np.random.default_rng(0))
    # NaN plane input -> NaN loss: the attempt must be skipped, not counted.
    batch["planes"] = np.full_like(batch["planes"], np.nan)
    metrics = trainer.train_step(batch)
    assert metrics["optimizer_stepped"] == 0.0 and metrics["amp_skipped"] == 1.0
    assert trainer.global_step == 0 and trainer.history == []
    assert trainer.amp_skipped_steps == 1
    assert all(math.isfinite(v) for v in metrics.values())

    # train_steps likewise returns successful steps only and retries past
    # the overflow with fresh batches.
    results = trainer.train_steps(replay, 2, batch_size=4)
    assert len(results) == 2 and trainer.global_step == 2


def test_adamw_and_gradient_accumulation(tmp_path) -> None:
    trainer, replay = _tiny_trainer(
        tmp_path, optimizer="adamw", lr_max=0.01, weight_decay=0.01, gradient_accumulation_steps=2
    )
    assert type(trainer.optimizer).__name__ == "AdamW"
    results = trainer.train_steps(replay, 2, batch_size=4)
    assert len(results) == 2 and trainer.global_step == 2
    assert results[0]["accumulation_steps"] == 2.0
    assert all(math.isfinite(v) for v in results[0].values())
    # Unweighted components and their weights are logged alongside total.
    for key in ("policy_loss", "weighted_policy_loss", "value_loss", "weighted_value_loss",
                "policy_weight_used", "value_weight_used", "policy_mass_outside_target"):
        assert key in results[0], key
    with pytest.raises(ValueError):
        config_from_dict({"train": {"optimizer": "rmsprop"}})
    with pytest.raises(ValueError):
        config_from_dict({"train": {"gradient_accumulation_steps": 0}})


def test_amp_scaler_skip_backs_off_then_retries_cleanly(tmp_path, monkeypatch) -> None:
    trainer, replay = _tiny_trainer(tmp_path)
    trainer.use_amp = True
    monkeypatch.setattr(trainer, "_autocast", lambda: contextlib.nullcontext())

    class _FakeScaler:
        def __init__(self, skip_steps: int) -> None:
            self.scale_value = 1024.0
            self.skip_steps = skip_steps
            self.steps = 0
            self._skipped_last = False

        def scale(self, loss):
            return loss * self.scale_value

        def unscale_(self, optimizer) -> None:
            inv = 1.0 / self.scale_value
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.mul_(inv)

        def step(self, optimizer):
            self.steps += 1
            if self.steps <= self.skip_steps:
                self._skipped_last = True
                return None
            self._skipped_last = False
            return optimizer.step()

        def update(self) -> None:
            if self._skipped_last:
                self.scale_value *= 0.5
                self._skipped_last = False

        def get_scale(self) -> float:
            return self.scale_value

    scaler = _FakeScaler(skip_steps=1)
    trainer.scaler = scaler
    batch = replay.sample_batch(4, rng=np.random.default_rng(0))

    # GradScaler skips the update and halves its scale: no step/history/LR advance.
    skipped = trainer.train_step(batch)
    assert skipped["optimizer_stepped"] == 0.0 and skipped["amp_skipped"] == 1.0
    assert trainer.global_step == 0 and trainer.history == []
    assert trainer.amp_skipped_steps == 1
    assert scaler.get_scale() == pytest.approx(512.0)

    # The backoff takes effect so the next attempt steps at the lower scale.
    active = trainer.train_step(batch)
    assert active["optimizer_stepped"] == 1.0 and active["amp_skipped"] == 0.0
    assert trainer.global_step == 1 and len(trainer.history) == 1
    assert trainer.amp_skipped_steps == 1
    assert scaler.get_scale() == pytest.approx(512.0)


# -------------------------------------------------------------------- model
def test_model_presets_se_and_invalid_gather() -> None:
    mini = model_config_for_size("mini")
    base = model_config_for_size("base")
    main = model_config_for_size("main")
    assert (base.blocks, base.channels) == (8, 96)
    with pytest.raises(ValueError):
        model_config_for_size("huge")

    small_base = ChessNet(ModelConfig(channels=16, blocks=2, embedding=8, value_channels=8,
                                      value_hidden=32, groups=4, use_se=True))
    out = small_base(torch.zeros(2, INPUT_PLANES, 8, 8))
    assert out.wdl_logits.shape == (2, 3)
    assert parameter_count(small_base) > 0
    assert parameter_count(ChessNet(base)) > parameter_count(ChessNet(mini))

    # Invalid promo class 7 / padding must not borrow the knight bias slot:
    # both map to dummy base index 0 with no bias.
    base_logits = torch.arange(4096, dtype=torch.float32).reshape(1, -1)
    promo = torch.tensor([10.0, 20.0, 30.0, 40.0])
    gathered = gather_action_logits(base_logits, promo, torch.tensor([[0xFFFF, (7 << 12) | 5, 0]]))
    assert gathered.tolist() == [[0.0, 0.0, 0.0]]
    # ...while a real knight promotion still gets the knight bias.
    knight = gather_action_logits(base_logits, promo, torch.tensor([[(4 << 12) | 5]]))
    assert knight.item() == pytest.approx(5.0 + 40.0)
