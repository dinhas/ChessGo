"""Orchestrator restore/publish/eval loop exercised with fake C++ workers.

The real end-to-end C++ test lives in ``test_e2e_smoke.py``; this test runs fast
on CPU-only laptops and deterministically checks the session lifecycle,
manifest compare-and-swap, champion promotion and cross-session resume.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import chessgo.orchestrator as orchestrator
from chessgo.config import config_from_dict
from chessgo.orchestrator import Binaries, SessionRunner
from chessgo.replay import make_synthetic_shard, read_replay_header
from chessgo.state import LocalStateStore

POSITIONS_PER_GAME = 6


def _make_config(state_dir: Path, *, max_generations: int = 2) -> dict:
    return {
        "name": "unit_session",
        "seed": 77,
        "max_generations": max_generations,
        "max_minutes": 10.0,
        "finalize_reserve_seconds": 2.0,
        "publish_every_generations": 1,
        "publish_every_minutes": 5.0,
        "trainer_device": "cpu",
        "inference_device": "cpu",
        "inference_amp": False,
        "max_forward_batch": 32,
        "coalesce_ms": 0.0,
        "state": {
            "backend": "local",
            "local_dir": str(state_dir),
            "hf_repo": "",
            "hf_repo_type": "dataset",
            "max_replay_positions": 100000,
            "verify_restore": True,
        },
        "model": {
            "channels": 16,
            "blocks": 1,
            "embedding": 4,
            "value_channels": 4,
            "value_hidden": 16,
            "groups": 4,
        },
        "train": {
            "batch_size": 4,
            "lr_max": 0.05,
            "lr_min": 0.005,
            "warmup_steps": 2,
            "decay_steps": 100,
            "momentum": 0.9,
            "weight_decay": 0.0001,
            "value_weight": 1.0,
            "policy_weight": 1.0,
            "grad_clip": 1.0,
            "amp": False,
            "replay_ratio": 3.0,
            "min_train_steps_per_generation": 1,
            "recent_fraction": 0.6,
            "recent_generations": 4,
            "adjudicated_value_weight": 0.0,
        },
        "selfplay": {
            "workers": 2,
            "games_per_worker": 1,
            "visits": 8,
            "batch_size": 4,
            "temperature_plies": 6,
            "temperature": 1.0,
            "c_puct": 1.5,
            "dirichlet_alpha": 0.3,
            "dirichlet_epsilon": 0.25,
            "max_plies": 60,
            "timeout_seconds": 60.0,
        },
        "eval": {
            "enabled": True,
            "every_generations": 2,
            "visits": 8,
            "batch_size": 4,
            "c_puct": 1.5,
            "max_plies": 80,
            "opening_plies": 2,
            "seed": 9001,
            "games_vs_random": 4,
            "games_vs_champion": 4,
            # CI gate: the fake 3W/1D champion block clears 0.5 on its CI.
            # (Default SPRT correctly refuses to promote on 4 games.)
            "promote_method": "ci",
            "promote_score": 0.55,
            "promote_min_games": 4,
            "timeout_seconds": 60.0,
        },
    }


def _fake_selfplay_workers(specs):
    summaries = []
    for spec in specs:
        for game_index in range(spec.games):
            game_id = ((spec.worker_id & 0xFF) << 24) | game_index
            game_seed = (spec.seed + game_index * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            base = f"shard_{spec.generation}_{spec.worker_id}_{game_index}"
            shard_path = Path(spec.output_dir) / f"{base}.cgr"
            make_synthetic_shard(
                shard_path,
                POSITIONS_PER_GAME,
                seed=game_seed & 0xFFFFFFFF,
                generation=spec.generation,
                game_id=game_id,
            )
            header = read_replay_header(shard_path)
            sidecar = {
                "file": f"{base}.cgr",
                "records": header.record_count,
                "crc32": header.crc32,
                "generation": spec.generation,
                "worker": spec.worker_id,
                "game": game_id,
                "seed": header.seed,
                "result": 1 if game_index % 2 == 0 else -1,
                "reason": "checkmate",
                "adjudicated": False,
                "plies": header.record_count,
            }
            (shard_path.with_name(shard_path.name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
        summaries.append(
            {
                "games": spec.games,
                "positions": spec.games * POSITIONS_PER_GAME,
                "whiteWins": spec.games,
                "blackWins": 0,
                "draws": 0,
                "adjudicated": 0,
                "elapsedMs": 10,
                "positionsPerSecond": 100.0,
                "gamesPerHour": 3600.0,
                "workerId": spec.worker_id,
                "generation": spec.generation,
                "seed": spec.seed,
                "outputDir": str(spec.output_dir),
            }
        )
    return summaries


def _fake_run_match(binary, candidate, opponent, settings):
    games = int(settings.games)
    if opponent.kind == "random":
        wins, losses, draws = games, 0, 0
    else:
        wins, losses, draws = max(1, games - 1), 0, min(1, games - 1)
    score = (wins + 0.5 * draws) / games if games else 0.0
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "adjudicated": 0,
        "score": score,
        "score_ci95": [max(0.0, score - 0.1), min(1.0, score + 0.1)],
        "elo_diff": 100.0 if score > 0.5 else None,
        "elapsedMs": 25,
        "candidateVisits": settings.visits,
        "opponentVisits": settings.visits,
        "candidateKind": candidate.kind,
        "opponentKind": opponent.kind,
        "details": [{"game": i, "plies": 12} for i in range(games)],
        "gamesPerSecond": 10.0,
    }


def test_session_lifecycle_restore_promote_and_resume(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(orchestrator, "run_selfplay_workers", _fake_selfplay_workers)
    monkeypatch.setattr(orchestrator, "run_match", _fake_run_match)

    state_dir = tmp_path / "shared_state"
    report_path = tmp_path / "reports" / "session1.json"
    config = config_from_dict(_make_config(state_dir, max_generations=2))
    assert config.eval.every_generations == 2
    store = LocalStateStore(state_dir)
    runner = SessionRunner(
        config,
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work1",
        report_path=report_path,
        gpu_sample_interval_seconds=60.0,
    )
    buffer = runner._make_replay_buffer()
    assert buffer.recent_fraction == 0.6 and buffer.recent_generations == 4
    report = runner.run()
    assert report["verifiedRestore"] is True
    assert report["session"] == 1
    assert report["generation"] == 2
    assert report["globalStep"] == 18
    assert report["generationsRun"] == 2
    assert report["replayPositions"] == 2 * 2 * POSITIONS_PER_GAME
    assert report["replayShards"] == 4
    assert report["stopReason"] == "max_generations"
    assert report["published"]["generation"] == 2
    assert report["published"]["publishedThisSession"] is True
    # Dynamic steps: 12 new positions/generation * replay_ratio 3 / batch 4 = 9.
    gen1_train = report["generations"][0]["train"]
    gen2_train = report["generations"][1]["train"]
    assert gen1_train["steps"] == 9 and gen1_train["samples"] == 36
    assert gen1_train["newPositions"] == 12
    assert gen1_train["presentationsPerNewPosition"] == pytest.approx(3.0)
    assert gen1_train["batchSize"] == 4 and gen1_train["globalStep"] == 9
    assert gen2_train["steps"] == 9 and gen2_train["globalStep"] == 18
    for key in (
        "policy_top1_accuracy",
        "policy_confidence",
        "policy_entropy",
        "policy_target_entropy",
        "adjudicated_fraction",
        "replay_generation_mean",
        "replay_generation_min",
        "replay_generation_max",
    ):
        assert key in gen1_train, key
    training_throughput = report["throughput"]["training"]
    assert training_throughput["steps"] == 18
    assert training_throughput["samples"] == 72
    assert training_throughput["newPositions"] == 24
    assert training_throughput["presentationsPerNewPosition"] == pytest.approx(3.0)
    # Evaluation only runs on generations divisible by every_generations=2.
    assert report["generations"][0]["eval"] == []
    gen2_eval = report["generations"][1]["eval"]
    assert [entry["opponentLabel"] for entry in gen2_eval] == ["random", "champion"]
    assert gen2_eval[1]["promoted"] is True
    assert gen2_eval[1]["opponentChampionGeneration"] == 0
    assert gen2_eval[1]["newChampionGeneration"] == 2
    assert report["evalHistory"] == gen2_eval
    # init publish, periodic gen1, periodic gen2 (its eval was already included; no extra final publish).
    assert [entry["reason"] for entry in report["publishHistory"]] == ["init", "periodic", "periodic"]
    assert report_path.is_file()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["runId"] == report["runId"]

    manifest = store.load_manifest()
    assert manifest is not None
    assert manifest["generation"] == 2
    assert manifest["session"] == 1
    assert manifest["run_id"] == report["runId"]
    assert manifest["global_step"] == 18
    assert manifest["checkpoint"]["generation"] == 2
    assert manifest["checkpoint"]["path"] == manifest["champion"]["path"]
    assert manifest["champion"]["generation"] == 2
    assert len(manifest["replay_shards"]) == 4
    assert manifest["latest_eval"]["opponentLabel"] == "champion"
    assert store.exists(manifest["checkpoint"]["path"])
    assert store.exists(manifest["champion"]["path"])
    assert store.exists("state/runs/" + report["runId"] + "_report.json")
    run_log_remote = state_dir / "state" / "runs" / f"{report['runId']}.jsonl"
    assert run_log_remote.is_file()
    log_entries = [
        json.loads(line) for line in run_log_remote.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert [entry["generation"] for entry in log_entries] == [1, 2]
    assert [entry["train"]["steps"] for entry in log_entries] == [9, 9]
    assert [entry["train"]["newPositions"] for entry in log_entries] == [12, 12]

    # Second session resumes from the published manifest and continues at generation 3.
    config2 = config_from_dict(_make_config(state_dir, max_generations=1))
    report2_path = tmp_path / "reports" / "session2.json"
    runner2 = SessionRunner(
        config2,
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work2",
        report_path=report2_path,
        gpu_sample_interval_seconds=60.0,
    )
    report2 = runner2.run()
    assert report2["verifiedRestore"] is True
    assert report2["runId"] != report["runId"]
    assert report2["session"] == 2
    assert report2["generation"] == 3
    assert report2["globalStep"] == 27
    assert report2["generationsRun"] == 1
    assert [entry["generation"] for entry in report2["generations"]] == [3]
    gen3_train = report2["generations"][0]["train"]
    assert gen3_train["steps"] == 9 and gen3_train["samples"] == 36
    assert gen3_train["newPositions"] == 12 and gen3_train["globalStep"] == 27
    assert gen3_train["presentationsPerNewPosition"] == pytest.approx(3.0)
    assert report2["replayPositions"] == 3 * 2 * POSITIONS_PER_GAME
    assert report2["replayShards"] == 6
    assert report2["published"]["session"] == 2
    assert report2["published"]["generation"] == 3
    # Generation 3 is odd, so the periodic eval is skipped; finalize runs it.
    assert report2["generations"][0]["eval"] == []
    assert [entry["opponentLabel"] for entry in report2["finalEval"]] == ["random", "champion"]
    # Champion is still generation 2, candidate gen 3 wins the fake match and is promoted.
    assert report2["finalEval"][1]["opponentChampionGeneration"] == 2
    assert report2["finalEval"][1]["promoted"] is True
    assert report2["published"]["champion"] == report2["published"]["checkpoint"]
    assert [entry["reason"] for entry in report2["publishHistory"]] == ["periodic", "final"]

    manifest2 = store.load_manifest()
    assert manifest2 is not None
    assert manifest2["generation"] == 3
    assert manifest2["session"] == 2
    assert manifest2["run_id"] == report2["runId"]
    assert manifest2["global_step"] == 27
    assert manifest2["latest_train_metrics"]["steps"] == 9
    assert manifest2["latest_train_metrics"]["newPositions"] == 12
    assert len(manifest2["replay_shards"]) == 6
    assert manifest2["champion"]["generation"] == 3
    # Restored shards keep their remote paths; new shards were uploaded.
    remote_paths = [entry["path"] for entry in manifest2["replay_shards"]]
    assert len(set(remote_paths)) == 6
    for remote_path in remote_paths:
        assert store.exists(remote_path)
    # Local verification directory in work2 contains a downloaded checkpoint copy, not the store copy.
    assert (tmp_path / "work2" / "verify").is_dir()
    assert (tmp_path / "work2" / "manifest.json").is_file()

    # Work dirs are separate: new self-play shards land in selfplay/gen_*; restored
    # shards are re-downloaded into the session's own replay/ scratch space.
    assert len(list((tmp_path / "work1" / "selfplay").rglob("*.cgr"))) == 4
    assert len(list((tmp_path / "work2" / "selfplay").rglob("*.cgr"))) == 2
    assert len(list((tmp_path / "work2" / "replay").glob("*.cgr"))) == 4
    assert report2_path.is_file()


def test_publish_only_at_end_and_replay_bundle_resume(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(orchestrator, "run_selfplay_workers", _fake_selfplay_workers)
    monkeypatch.setattr(orchestrator, "run_match", _fake_run_match)

    class _BundledCountingStore(LocalStateStore):
        bundle_replay = True

        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.upload_calls: list[str] = []
            self.upload_many_calls: list[list[str]] = []
            self._in_batch = False

        def upload(self, local_path, remote_path: str) -> None:
            if not self._in_batch:
                self.upload_calls.append(remote_path)
            super().upload(local_path, remote_path)

        def upload_many(self, items, *, commit_message=None) -> None:
            self.upload_many_calls.append([remote for _, remote in items])
            self._in_batch = True
            try:
                super().upload_many(items, commit_message=commit_message)
            finally:
                self._in_batch = False

    state_dir = tmp_path / "bundled_state"
    store = _BundledCountingStore(state_dir)

    cfg1 = _make_config(state_dir, max_generations=2)
    cfg1["publish_only_at_end"] = True
    runner1 = SessionRunner(
        config_from_dict(cfg1),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work1",
        report_path=tmp_path / "report1.json",
        gpu_sample_interval_seconds=60.0,
    )
    report1 = runner1.run()
    assert report1["verifiedRestore"] is True
    assert [entry["reason"] for entry in report1["publishHistory"]] == ["final"]
    # Exactly one batched state commit + one single-file upload for report.json.
    assert len(store.upload_many_calls) == 1
    assert store.upload_calls == [f"state/runs/{report1['runId']}_report.json"]
    committed = store.upload_many_calls[0]
    assert committed[-1] == "state/latest/manifest.json"
    bundle_paths = [p for p in committed if p.startswith("state/replay/bundles/")]
    assert len(bundle_paths) == 1
    assert not list((state_dir / "state" / "replay").glob("*.cgr"))
    manifest1 = store.load_manifest()
    assert manifest1 is not None
    assert len(manifest1["replay_shards"]) == 4
    assert all(entry["bundle"] == bundle_paths[0] for entry in manifest1["replay_shards"])
    run_log1 = state_dir / "state" / "runs" / f"{report1['runId']}.jsonl"
    assert [
        json.loads(line)["generation"]
        for line in run_log1.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] == [1, 2]

    # Session 2 restores from session 1's single bundle, runs gen 3, and commits 1 new bundle.
    store.upload_calls.clear()
    store.upload_many_calls.clear()
    cfg2 = _make_config(state_dir, max_generations=1)
    cfg2["publish_only_at_end"] = True
    runner2 = SessionRunner(
        config_from_dict(cfg2),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work2",
        report_path=tmp_path / "report2.json",
        gpu_sample_interval_seconds=60.0,
    )
    report2 = runner2.run()
    assert report2["verifiedRestore"] is True
    assert report2["session"] == 2 and report2["generation"] == 3
    assert report2["replayShards"] == 6
    assert [entry["reason"] for entry in report2["publishHistory"]] == ["final"]
    assert len(store.upload_many_calls) == 1
    assert store.upload_calls == [f"state/runs/{report2['runId']}_report.json"]
    bundle_paths2 = [p for p in store.upload_many_calls[0] if p.startswith("state/replay/bundles/")]
    assert len(bundle_paths2) == 1
    assert bundle_paths2[0] != bundle_paths[0]
    manifest2 = store.load_manifest()
    assert manifest2 is not None
    assert len(manifest2["replay_shards"]) == 6
    assert {entry["bundle"] for entry in manifest2["replay_shards"]} == {bundle_paths[0], bundle_paths2[0]}
    assert len(list((tmp_path / "work2" / "replay").glob("*.cgr"))) == 4


def test_deferred_publish_uploads_unpromoted_initial_champion(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(orchestrator, "run_selfplay_workers", _fake_selfplay_workers)
    monkeypatch.setattr(orchestrator, "run_match", _fake_run_match)

    class _BundledStore(LocalStateStore):
        bundle_replay = True

        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.upload_many_calls: list[list[str]] = []

        def upload_many(self, items, *, commit_message=None) -> None:
            self.upload_many_calls.append([remote for _, remote in items])
            super().upload_many(items, commit_message=commit_message)

    state_dir = tmp_path / "state"
    store = _BundledStore(state_dir)
    cfg = _make_config(state_dir, max_generations=1)
    cfg["publish_only_at_end"] = True
    cfg["eval"]["enabled"] = False

    runner = SessionRunner(
        config_from_dict(cfg),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work",
        report_path=tmp_path / "report.json",
        gpu_sample_interval_seconds=60.0,
    )
    report = runner.run()
    # No promotion happened, so the champion is still the generation-0 init
    # checkpoint; it must be uploaded even though the init publish was deferred.
    assert report["verifiedRestore"] is True
    assert len(store.upload_many_calls) == 1
    manifest = store.load_manifest()
    assert manifest is not None
    assert manifest["champion"]["path"].endswith("gen_000000_init.pt")
    assert manifest["champion"]["path"] != manifest["checkpoint"]["path"]
    assert store.exists(manifest["champion"]["path"])
    assert store.exists(manifest["checkpoint"]["path"])


def test_failed_eval_is_retried_at_finalization(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(orchestrator, "run_selfplay_workers", _fake_selfplay_workers)
    champion_attempts = {"count": 0}

    def flaky_match(binary, candidate, opponent, settings):
        if opponent.kind == "neural":
            champion_attempts["count"] += 1
            if champion_attempts["count"] == 1:
                raise RuntimeError("simulated match timeout")
        return _fake_run_match(binary, candidate, opponent, settings)

    monkeypatch.setattr(orchestrator, "run_match", flaky_match)
    state_dir = tmp_path / "retry_state"
    store = LocalStateStore(state_dir)
    cfg = _make_config(state_dir, max_generations=2)
    runner = SessionRunner(
        config_from_dict(cfg),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work",
        report_path=tmp_path / "report.json",
        gpu_sample_interval_seconds=60.0,
    )
    report = runner.run()
    # Gen-2 periodic champion eval failed; finalize must retry the whole
    # eval block for generation 2 (not mark it done), and promotion then
    # succeeds under the CI gate.
    assert champion_attempts["count"] == 2
    assert report["lastEvalGeneration"] == 2
    assert report["evalStatusByGeneration"] == {"2": "completed"}
    assert report["finalEval"][1]["opponentLabel"] == "champion"
    assert report["finalEval"][1]["promoted"] is True
    assert report["finalEval"][1]["promotion"]["method"] == "ci"
    assert report["verifiedRestore"] is True


def test_zero_step_generation_publishes_without_checkpoint_and_restores(tmp_path, monkeypatch) -> None:
    """A generation with zero training steps advances the manifest generation
    without saving a checkpoint; the next session must restore and continue."""
    seen_generations: list[int] = []

    def no_positions_gen1(specs):
        seen_generations.append(specs[0].generation if specs else None)
        if specs and specs[0].generation == 1:
            return []
        return _fake_selfplay_workers(specs)

    monkeypatch.setattr(orchestrator, "run_selfplay_workers", no_positions_gen1)
    monkeypatch.setattr(orchestrator, "run_match", _fake_run_match)

    state_dir = tmp_path / "zero_step_state"
    store = LocalStateStore(state_dir)
    cfg1 = _make_config(state_dir, max_generations=1)
    cfg1["eval"]["enabled"] = False
    runner1 = SessionRunner(
        config_from_dict(cfg1),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work1",
        report_path=tmp_path / "report1.json",
        gpu_sample_interval_seconds=60.0,
    )
    report1 = runner1.run()
    assert report1["verifiedRestore"] is True
    assert report1["generation"] == 1
    assert report1["globalStep"] == 0
    gen1_train = report1["generations"][0]["train"]
    assert gen1_train["steps"] == 0
    assert gen1_train["checkpoint"] is None
    assert gen1_train["checkpointRegistered"] is False
    assert not (tmp_path / "work1" / "checkpoints" / "gen_000001_step_000000.pt").exists()

    manifest1 = store.load_manifest()
    assert manifest1 is not None
    assert manifest1["generation"] == 1
    assert manifest1["global_step"] == 0
    assert manifest1["checkpoint"]["generation"] == 0
    assert manifest1["replay_shards"] == []
    assert manifest1["checkpoint"]["path"].endswith("gen_000000_init.pt")
    assert store.exists(manifest1["checkpoint"]["path"])

    # Session 2 restores the manifest (generation 1) whose checkpoint entry is
    # still generation 0, then runs generation 2 normally.
    cfg2 = _make_config(state_dir, max_generations=1)
    cfg2["eval"]["enabled"] = False
    runner2 = SessionRunner(
        config_from_dict(cfg2),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        store,
        tmp_path / "work2",
        report_path=tmp_path / "report2.json",
        gpu_sample_interval_seconds=60.0,
    )
    report2 = runner2.run()
    assert report2["verifiedRestore"] is True
    assert report2["session"] == 2
    assert report2["generation"] == 2
    assert report2["globalStep"] == 9
    assert [entry["generation"] for entry in report2["generations"]] == [2]
    gen2_train = report2["generations"][0]["train"]
    assert gen2_train["steps"] == 9 and gen2_train["checkpointRegistered"] is True
    manifest2 = store.load_manifest()
    assert manifest2 is not None
    assert manifest2["generation"] == 2
    assert manifest2["session"] == 2
    assert manifest2["checkpoint"]["generation"] == 2
    assert store.exists(manifest2["checkpoint"]["path"])
    assert seen_generations == [1, 2]


def test_eval_time_budget_skip_records_skipped_status(tmp_path) -> None:
    state_dir = tmp_path / "eval_skip_state"
    cfg = _make_config(state_dir, max_generations=1)
    runner = SessionRunner(
        config_from_dict(cfg),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        LocalStateStore(state_dir),
        tmp_path / "work",
        gpu_sample_interval_seconds=60.0,
    )
    runner.server = SimpleNamespace(port=43210)
    runner.trainer = object()
    runner._soft_deadline = time.monotonic() - 10.0
    assert runner._run_eval(1) == []
    assert runner._eval_status == {1: "skipped"}
    assert runner._last_eval_status == "skipped"
    assert runner._last_eval_generation is None
    # A skipped eval is not marked done, so finalize retries it.
    assert runner._last_eval_generation != 1


def test_eval_match_failure_records_failed_or_partial(tmp_path, monkeypatch) -> None:
    state_dir = tmp_path / "eval_fail_state"
    cfg = _make_config(state_dir, max_generations=1)
    runner = SessionRunner(
        config_from_dict(cfg),
        Binaries(selfplay="fake-selfplay", match="fake-match"),
        LocalStateStore(state_dir),
        tmp_path / "work",
        gpu_sample_interval_seconds=60.0,
    )
    runner.server = SimpleNamespace(port=43210)
    runner.trainer = object()
    runner._soft_deadline = time.monotonic() + 600.0
    runner.champion = {"path": "state/checkpoints/champion.pt", "generation": 0}
    runner.latest_checkpoint_remote = "state/checkpoints/latest.pt"

    # Random block succeeds, champion block errors -> partial.
    def fail_champion(binary, candidate, opponent, settings):
        if opponent.kind == "neural":
            raise RuntimeError("simulated champion timeout")
        return _fake_run_match(binary, candidate, opponent, settings)

    monkeypatch.setattr(orchestrator, "run_match", fail_champion)
    results = runner._run_eval(2)
    assert [entry["opponentLabel"] for entry in results] == ["random"]
    assert runner._eval_status == {2: "partial"}
    assert runner._last_eval_status == "partial"
    assert runner._last_eval_generation is None

    # First block errors -> failed.
    def fail_random(binary, candidate, opponent, settings):
        raise RuntimeError("simulated random timeout")

    monkeypatch.setattr(orchestrator, "run_match", fail_random)
    assert runner._run_eval(3) == []
    assert runner._eval_status[3] == "failed"
    assert runner._last_eval_status == "failed"
    assert runner._last_eval_generation is None
