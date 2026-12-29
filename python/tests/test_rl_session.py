"""Tests for the lean RL session runner and Q-blended value target path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import chessgo.rl_session as rl_session
from chessgo.constants import INVALID_POLICY_INDEX, REPLAY_MAX_LEGAL_MOVES
from chessgo.model import ModelConfig
from chessgo.replay import make_synthetic_shard
from chessgo.rl_session import (
    CANDIDATE_MODEL_ID,
    CHAMPION_MODEL_ID,
    GENERATION_MODEL_ID,
    RLSessionConfig,
    run_session,
)
from chessgo.trainer import TrainConfig, Trainer


def _tiny_model_dict() -> dict:
    return {
        "input_planes": 20,
        "channels": 16,
        "blocks": 1,
        "embedding": 4,
        "value_channels": 4,
        "value_hidden": 16,
        "groups": 4,
        "use_se": False,
    }


def _tiny_session_config(tmp_path: Path, **overrides) -> RLSessionConfig:
    data = {
        "name": "rl_test",
        "seed": 11,
        "init_checkpoint": "",
        "work_dir": str(tmp_path / "work"),
        "trainer_device": "cpu",
        "inference_device": "cpu",
        "inference_amp": False,
        "max_forward_batch": 16,
        "coalesce_ms": 0.0,
        "eval_cache_size": 1000,
        "use_compile": False,
        "channels_last": False,
        "generations": 1,
        "model": _tiny_model_dict(),
        "train": {
            "optimizer": "adamw",
            "batch_size": 4,
            "gradient_accumulation_steps": 1,
            "lr_max": 0.001,
            "lr_min": 0.0001,
            "warmup_steps": 1,
            "decay_steps": 20,
            "amp": False,
            "replay_ratio": 1.0,
            "min_train_steps_per_generation": 1,
            "recent_fraction": 0.6,
            "recent_generations": 2,
            "adjudicated_value_weight": 0.0,
            "q_value_ratio": 0.15,
            "inference_zero_planes": [],
            "history_unmask": False,
            "compile_model": False,
            "memory_format": "contiguous",
        },
        "selfplay": {
            "workers": 1,
            "games_per_worker": 1,
            "visits": 4,
            "batch_size": 2,
            "temperature": 0.8,
            "temperature_decay": 0.93,
            "max_plies": 8,
            "shard_size": 100,
        },
        "gate": {
            "enabled": True,
            "games": 4,
            "promote_min_games": 4,
            "visits": 4,
            "batch_size": 2,
            "max_plies": 8,
            "method": "ci",
            "promote_score": 0.5,
            "opening_plies": 2,
        },
    }
    data.update(overrides)
    return RLSessionConfig.from_dict(data)


def test_blended_wdl_targets_math_and_validation() -> None:
    # WDL logit order is [loss, draw, win].
    value = torch.tensor([1, 0, -1, 1], dtype=torch.long)
    root_q = torch.tensor([0.4, -0.2, float("nan"), float("inf")], dtype=torch.float32)
    blended = Trainer.blended_wdl_targets(value, root_q, 0.15)
    assert blended.shape == (4, 3)
    # Row 0: 0.85 * [0, 0, 1] + 0.15 * [0, 0.6, 0.4]
    torch.testing.assert_close(blended[0], torch.tensor([0.0, 0.09, 0.91]), atol=1e-6, rtol=0)
    # Row 1: 0.85 * [0, 1, 0] + 0.15 * [0.2, 0.8, 0]
    torch.testing.assert_close(blended[1], torch.tensor([0.03, 0.97, 0.0]), atol=1e-6, rtol=0)
    # Rows 2 & 3 (NaN / inf): exact fallback to outcome one-hot.
    torch.testing.assert_close(blended[2], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(blended[3], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(blended.sum(dim=-1), torch.ones(4), atol=1e-6, rtol=0)

    # ratio=0 matches hard cross-entropy exactly.
    base = torch.zeros((4, 4096))
    promo = torch.zeros(4)
    wdl = torch.tensor([[0.1, 0.2, 0.7], [0.5, -0.1, 0.2], [1.2, 0.0, -0.5], [-0.3, 0.4, 0.8]])
    pi = torch.full((4, 32), INVALID_POLICY_INDEX, dtype=torch.long)
    pi[:, 0] = 0
    pp = torch.zeros((4, 32))
    pp[:, 0] = 1.0
    legal = torch.full((4, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=torch.long)
    legal[:, 0] = 0
    counts = torch.ones(4, dtype=torch.long)

    hard = Trainer.compute_losses(
        (base, promo, wdl), pi, pp, value, legal_move_index=legal, legal_move_count=counts
    )
    zero_ratio = Trainer.compute_losses(
        (base, promo, wdl),
        pi,
        pp,
        value,
        legal_move_index=legal,
        legal_move_count=counts,
        root_q=root_q,
        q_value_ratio=0.0,
    )
    assert zero_ratio["value_loss"].item() == pytest.approx(hard["value_loss"].item(), abs=1e-6)

    with pytest.raises(ValueError):
        TrainConfig(q_value_ratio=1.5)
    with pytest.raises(ValueError):
        TrainConfig(q_value_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Trainer.blended_wdl_targets(value, root_q, -0.1)


def test_trainer_respects_train_config_memory_format() -> None:
    model_cfg = ModelConfig.from_dict(_tiny_model_dict())
    trainer = Trainer(model_cfg, TrainConfig(memory_format="channels_last", amp=False), device="cpu", seed=1)
    assert trainer.memory_format == "channels_last"
    assert trainer.use_channels_last is True


def test_rl_session_clears_partial_gen_dir_and_promotes_with_paired_scores(tmp_path, monkeypatch) -> None:
    config = _tiny_session_config(tmp_path, generations=1)
    work = Path(config.work_dir)
    partial_gen = work / "replay" / "gen_000000"
    partial_gen.mkdir(parents=True)
    # Write a partial/corrupt shard WITHOUT _complete.json.
    make_synthetic_shard(partial_gen / "stale_partial.cgr", 4, seed=1, generation=0)
    (partial_gen / "stale_partial.cgr.q").write_bytes(b"\x00" * 3)  # corrupt odd-byte sidecar

    calls = {"selfplay": 0, "match": 0}
    seen_details_out: list[Path | None] = []

    def fake_selfplay(_binary, _cfg, generation, output_dir: Path, _port, _featureset):
        calls["selfplay"] += 1
        # Partial stale shard must have been wiped before invoking self-play.
        assert not (output_dir / "stale_partial.cgr").exists()
        assert not (output_dir / "stale_partial.cgr.q").exists()
        shard = output_dir / f"gen{generation:06d}_worker0_game0_0.cgr"
        make_synthetic_shard(shard, 8, seed=10 + generation, generation=generation)
        np.full(8, 0.25, dtype="<f2").tofile(Path(f"{shard}.q"))
        return {"games": 1, "positions": 8}

    def fake_match(_binary, _candidate, _opponent, settings):
        calls["match"] += 1
        seen_details_out.append(settings.details_out)
        # Candidate sweeps every colour-swapped pair -> paired CI promotes.
        details = [
            {"game": g, "candidateResult": 1}
            for g in range(settings.games)
        ]
        return {
            "games": settings.games,
            "wins": settings.games,
            "draws": 0,
            "losses": 0,
            "score": 1.0,
            "details": details,
        }

    monkeypatch.setattr(rl_session, "_run_selfplay_binary", fake_selfplay)
    monkeypatch.setattr(rl_session, "run_match", fake_match)

    reports = run_session(config, resume=False)
    assert len(reports) == 1
    assert calls["selfplay"] == 1
    assert calls["match"] == 1
    assert seen_details_out[0] is not None
    assert reports[0]["promoted"] is True
    assert reports[0]["gate"]["decision"]["pairedGames"] == 4
    assert reports[0]["replay"]["rootQPositions"] == 8
    assert (partial_gen / rl_session._GEN_COMPLETE_MARKER).is_file()
    log_path = work / "training_log.json"
    assert log_path.is_file()
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    assert log_data["schema"] == "chessgo-rl-session-log-v1"
    assert log_data["status"] == "completed"
    assert log_data["finished_at"] is not None
    assert len(log_data["generations"]) == 1
    gen0_log = log_data["generations"][0]
    assert gen0_log["generation"] == 0
    assert gen0_log["promoted"] is True
    assert "timings" in gen0_log and "selfplay_seconds" in gen0_log["timings"]
    assert "step_summary" in gen0_log and "total_loss" in gen0_log["step_summary"]
    assert len(gen0_log["steps"]) == gen0_log["train_steps"]
    assert not list(work.glob("*.tmp"))


def test_rl_session_resume_after_gate_crash_does_not_double_train(tmp_path, monkeypatch) -> None:
    config = _tiny_session_config(tmp_path, generations=1)
    work = Path(config.work_dir)
    calls = {"selfplay": [], "match": 0}

    def fake_selfplay(_binary, _cfg, generation, output_dir: Path, _port, _featureset):
        calls["selfplay"].append(generation)
        shard = output_dir / f"gen{generation:06d}_worker0_game0_0.cgr"
        make_synthetic_shard(shard, 8, seed=20 + generation, generation=generation)
        np.full(8, -0.25, dtype="<f2").tofile(Path(f"{shard}.q"))
        return {"games": 1, "positions": 8}

    def crashing_match(_binary, _candidate, _opponent, _settings):
        calls["match"] += 1
        raise RuntimeError("simulated gate crash")

    monkeypatch.setattr(rl_session, "_run_selfplay_binary", fake_selfplay)
    monkeypatch.setattr(rl_session, "run_match", crashing_match)

    with pytest.raises(RuntimeError, match="simulated gate crash"):
        run_session(config, resume=False)

    # Gen 0 trained and saved last_candidate.pt, but session.json was NOT written.
    assert calls["selfplay"] == [0]
    assert (work / "last_candidate.pt").is_file()
    assert not (work / "session.json").exists()
    failed_log = json.loads((work / "training_log.json").read_text(encoding="utf-8"))
    assert failed_log["status"] == "failed"
    assert "simulated gate crash" in (failed_log["last_error"] or "")

    # Now resume with a working (rejecting) gate: must advance straight to gen 1
    # rather than re-training gen 0 on top of last_candidate.pt.
    def rejecting_match(_binary, _candidate, _opponent, settings):
        calls["match"] += 1
        return {
            "games": settings.games,
            "wins": 0,
            "draws": 0,
            "losses": settings.games,
            "score": 0.0,
            "details": [{"game": g, "candidateResult": -1} for g in range(settings.games)],
        }

    monkeypatch.setattr(rl_session, "run_match", rejecting_match)
    reports = run_session(config, resume=True)
    assert len(reports) == 1
    assert reports[0]["generation"] == 1
    assert reports[0]["promoted"] is False
    assert calls["selfplay"] == [0, 1]
    session = json.loads((work / "session.json").read_text(encoding="utf-8"))
    assert session["next_generation"] == 2
    resumed_log = json.loads((work / "training_log.json").read_text(encoding="utf-8"))
    assert resumed_log["status"] == "completed"
    assert len(resumed_log["runs"]) == 2
    assert [g["generation"] for g in resumed_log["generations"]] == [1]
    assert (work / "champion.pt").is_file()
    assert {GENERATION_MODEL_ID, CANDIDATE_MODEL_ID, CHAMPION_MODEL_ID} == {0, 1, 2}


def test_rl_session_removes_candidate_model_when_match_raises(tmp_path, monkeypatch) -> None:
    config = _tiny_session_config(tmp_path, generations=1)
    removed: list[int] = []
    orig_remove = rl_session.InferenceServer.remove_model

    def tracking_remove(self, model_id: int) -> None:
        removed.append(int(model_id))
        orig_remove(self, model_id)

    def fake_selfplay(_binary, _cfg, generation, output_dir: Path, _port, _featureset):
        shard = output_dir / f"gen{generation:06d}_worker0_game0_0.cgr"
        make_synthetic_shard(shard, 4, seed=30, generation=generation)
        np.zeros(4, dtype="<f2").tofile(Path(f"{shard}.q"))
        return {"games": 1, "positions": 4}

    def boom_match(*_args, **_kwargs):
        raise RuntimeError("match failed")

    monkeypatch.setattr(rl_session.InferenceServer, "remove_model", tracking_remove)
    monkeypatch.setattr(rl_session, "_run_selfplay_binary", fake_selfplay)
    monkeypatch.setattr(rl_session, "run_match", boom_match)

    with pytest.raises(RuntimeError, match="match failed"):
        run_session(config, resume=False)
    assert CANDIDATE_MODEL_ID in removed
