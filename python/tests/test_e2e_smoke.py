#!/usr/bin/env python3
"""Real end-to-end smoke: C++ self-play -> Python training -> publish -> restore -> eval.

Runs two tiny local sessions against the real ``chessgo-selfplay`` and
``chessgo-match`` binaries with CPU PyTorch, using a shared local state
directory. The second session restores the state published by the first.

Usage:
    python python/tests/test_e2e_smoke.py --selfplay build/chessgo-selfplay --match build/chessgo-match
    CHESSGO_SELFPLAY=... CHESSGO_MATCH=... python -m pytest python/tests/test_e2e_smoke.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

import chessgo.orchestrator as orchestrator  # noqa: E402
from chessgo.config import config_from_dict, load_config, config_to_dict  # noqa: E402
from chessgo.orchestrator import Binaries, SessionRunner  # noqa: E402
from chessgo.replay import load_sidecar_entries, read_replay_shard  # noqa: E402
from chessgo.state import LocalStateStore  # noqa: E402
from chessgo.trainer import read_checkpoint_metadata, training_steps_for_generation  # noqa: E402


def _e2e_overrides(state_dir: Path, max_generations: int) -> dict:
    return {
        "name": "e2e_smoke",
        "seed": 424242,
        "max_generations": max_generations,
        "max_minutes": 10.0,
        "finalize_reserve_seconds": 5.0,
        "publish_every_generations": 1,
        "publish_every_minutes": 5.0,
        "trainer_device": "cpu",
        "inference_device": "cpu",
        "inference_amp": False,
        "max_forward_batch": 64,
        "coalesce_ms": 0.0,
        "state.local_dir": str(state_dir),
        "selfplay.workers": 2,
        "selfplay.games_per_worker": 1,
        "selfplay.visits": 8,
        "selfplay.batch_size": 4,
        "selfplay.temperature_plies": 4,
        "selfplay.max_plies": 24,
        "selfplay.timeout_seconds": 180.0,
        "train.batch_size": 16,
        "train.replay_ratio": 3.0,
        "train.min_train_steps_per_generation": 1,
        "train.warmup_steps": 2,
        "train.decay_steps": 200,
        "train.amp": False,
        "eval.enabled": True,
        "eval.every_generations": 1,
        "eval.visits": 4,
        "eval.batch_size": 4,
        "eval.max_plies": 20,
        "eval.opening_plies": 2,
        "eval.seed": 9001,
        "eval.games_vs_random": 2,
        "eval.games_vs_champion": 2,
        "eval.promote_min_games": 2,
        "eval.promote_score": 0.55,
        "eval.timeout_seconds": 180.0,
    }


def _run_session(binaries: Binaries, config, state_dir: Path, work_dir: Path, report_path: Path) -> dict:
    store = LocalStateStore(state_dir)
    runner = SessionRunner(
        config,
        binaries,
        store,
        work_dir,
        report_path=report_path,
        gpu_sample_interval_seconds=60.0,
    )
    return runner.run()


def run_e2e(selfplay: Path, match: Path, work_dir: Path | None = None, *, keep: bool = False) -> dict:
    binaries = Binaries(selfplay=str(selfplay), match=str(match))
    created = work_dir is None
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="chessgo_e2e_smoke_"))
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
    state_dir = work_dir / "remote_state"
    config_path = _REPO_ROOT / "configs" / "mini_smoke.yaml"
    store = LocalStateStore(state_dir)
    try:
        # ---- Session 1: fresh state, one generation.
        config1 = load_config(config_path, _e2e_overrides(state_dir, 1))
        report1 = _run_session(
            binaries, config1, state_dir, work_dir / "work1", work_dir / "report1.json"
        )
        assert report1["verifiedRestore"] is True
        assert report1["session"] == 1 and report1["generation"] == 1
        assert report1["generationsRun"] == 1
        assert report1["replayShards"] == 2 and report1["replayPositions"] >= 2
        gen1 = report1["generations"][0]
        assert gen1["selfplay"]["games"] == 2
        assert gen1["selfplay"]["inference"]["requests"] > 0
        assert gen1["selfplay"]["inference"]["positions"] > 0
        gen1_positions = int(gen1["selfplay"]["positions"])
        expected_steps1 = training_steps_for_generation(gen1_positions, config1.train)
        assert expected_steps1 >= config1.train.min_train_steps_per_generation
        assert report1["globalStep"] == expected_steps1
        train1 = gen1["train"]
        assert train1["steps"] == expected_steps1
        assert train1["samples"] == expected_steps1 * config1.train.batch_size
        assert train1["newPositions"] == gen1_positions
        assert train1["batchSize"] == config1.train.batch_size
        assert train1["globalStep"] == expected_steps1
        assert train1["presentationsPerNewPosition"] == round(
            train1["samples"] / gen1_positions, 4
        )
        for key in (
            "total_loss",
            "policy_loss",
            "value_loss",
            "policy_top1_accuracy",
            "policy_confidence",
            "policy_entropy",
            "policy_target_entropy",
            "adjudicated_fraction",
            "replay_generation_mean",
            "replay_generation_min",
            "replay_generation_max",
        ):
            assert key in train1 and train1[key] == train1[key], (key, train1)  # not NaN
            if key.endswith("_loss"):
                assert train1[key] >= 0.0
        assert len(gen1["eval"]) == 2
        assert [entry["opponentLabel"] for entry in gen1["eval"]] == ["random", "champion"]
        for entry in gen1["eval"]:
            assert entry["games"] == 2
            assert entry["wins"] + entry["losses"] + entry["draws"] == 2
            assert 0.0 <= entry["score"] <= 1.0
            assert len(entry["score_ci95"]) == 2

        # Every C++ shard parses and matches its sidecar and the manifest.
        sidecars = load_sidecar_entries(work_dir / "work1" / "selfplay" / "gen_000001")
        assert len(sidecars) == 2
        total_records = 0
        for entry in sidecars:
            shard_path = work_dir / "work1" / "selfplay" / "gen_000001" / entry["file"]
            info, records = read_replay_shard(shard_path, verify_records=True)
            assert info.record_count == entry["records"] == len(records) > 0
            assert info.generation == 1
            assert min(records["legal_move_count"].tolist()) >= 1
            total_records += len(records)
        assert total_records == report1["replayPositions"]
        manifest1 = store.load_manifest()
        assert manifest1 is not None
        assert manifest1["generation"] == 1 and manifest1["session"] == 1
        assert manifest1["run_id"] == report1["runId"]
        assert manifest1["global_step"] == expected_steps1
        checkpoint1 = work_dir / "work1" / "checkpoints" / Path(manifest1["checkpoint"]["path"]).name
        metadata1 = read_checkpoint_metadata(checkpoint1)
        assert metadata1["generation"] == 1 and metadata1["global_step"] == expected_steps1
        print(
            f"[ok] session 1: gen=1 positions={report1['replayPositions']} "
            f"loss={train1['total_loss']:.4f} verified={report1['verifiedRestore']}"
        )

        # ---- Session 2: restore published state and run generation 2.
        config2 = load_config(config_path, _e2e_overrides(state_dir, 1))
        assert config_to_dict(config2)["state"]["local_dir"] == str(state_dir)
        report2 = _run_session(
            binaries, config2, state_dir, work_dir / "work2", work_dir / "report2.json"
        )
        assert report2["verifiedRestore"] is True
        assert report2["runId"] != report1["runId"]
        assert report2["session"] == 2 and report2["generation"] == 2
        assert report2["generationsRun"] == 1
        assert report2["replayShards"] == 4
        assert report2["replayPositions"] > report1["replayPositions"]
        assert [entry["generation"] for entry in report2["generations"]] == [2]
        assert len(report2["generations"][0]["eval"]) == 2
        gen2 = report2["generations"][0]
        gen2_positions = int(gen2["selfplay"]["positions"])
        expected_steps2 = training_steps_for_generation(gen2_positions, config2.train)
        expected_global_step2 = expected_steps1 + expected_steps2
        assert report2["globalStep"] == expected_global_step2
        manifest2 = store.load_manifest()
        assert manifest2 is not None
        assert manifest2["generation"] == 2 and manifest2["session"] == 2
        assert manifest2["run_id"] == report2["runId"]
        assert manifest2["global_step"] == expected_global_step2
        assert len(manifest2["replay_shards"]) == 4
        # Restore verification downloaded and evaluated the published checkpoint.
        assert (work_dir / "work2" / "verify").is_dir()
        assert list((work_dir / "work2" / "verify").glob("*.pt"))
        train2 = gen2["train"]
        assert train2["steps"] == expected_steps2
        assert train2["samples"] == expected_steps2 * config2.train.batch_size
        assert train2["newPositions"] == gen2_positions
        assert train2["globalStep"] == expected_global_step2
        for key in ("total_loss", "policy_loss", "value_loss"):
            assert train2[key] == train2[key] and train2[key] >= 0.0
        print(
            f"[ok] session 2: restored gen=1, ran gen=2 positions={report2['replayPositions']} "
            f"loss={train2['total_loss']:.4f} verified={report2['verifiedRestore']}"
        )
        print(
            "[ok] throughput: "
            f"selfplay {gen1['selfplay']['positionsPerSecond']:.1f} pos/s, "
            f"inference {gen1['selfplay']['inference']['positionsPerSecond']:.1f} pos/s, "
            f"train {train1['samplesPerSecond']:.1f} samples/s (CPU smoke, not a benchmark)"
        )
        result = {
            "session1": {key: report1[key] for key in ("runId", "generation", "globalStep", "verifiedRestore")},
            "session2": {key: report2[key] for key in ("runId", "generation", "globalStep", "verifiedRestore")},
            "replayPositions": report2["replayPositions"],
            "throughput": {"gen1": gen1["selfplay"], "train1": train1},
        }
        print("End-to-end smoke test passed")
        return result
    finally:
        if created and not keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        elif keep:
            print(f"work dir kept at {work_dir}")


def _default_binaries() -> tuple[Path | None, Path | None]:
    def resolve(name: str) -> Path | None:
        env = os.environ.get("CHESSGO_" + name.upper().replace("-", "_"))
        if env:
            return Path(env)
        exe = f"{name}.exe" if os.name == "nt" else name
        for candidate in (
            _REPO_ROOT / "build" / exe,
            _REPO_ROOT / "build" / "Release" / exe,
            _REPO_ROOT / "build" / "Debug" / exe,
        ):
            if candidate.is_file():
                return candidate
        return None

    return resolve("chessgo-selfplay"), resolve("chessgo-match")


def test_e2e_smoke() -> None:
    """Pytest hook: runs only when both binaries are discoverable."""
    import pytest

    selfplay, match = _default_binaries()
    if selfplay is None or match is None:
        pytest.skip("chessgo-selfplay/chessgo-match binaries not found (set CHESSGO_SELFPLAY/CHESSGO_MATCH)")
    run_e2e(selfplay, match)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selfplay_default, match_default = _default_binaries()
    parser.add_argument("--selfplay", type=Path, default=selfplay_default)
    parser.add_argument("--match", type=Path, default=match_default)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    if args.selfplay is None or not args.selfplay.is_file():
        print(f"error: chessgo-selfplay binary not found: {args.selfplay}", file=sys.stderr)
        return 2
    if args.match is None or not args.match.is_file():
        print(f"error: chessgo-match binary not found: {args.match}", file=sys.stderr)
        return 2
    try:
        run_e2e(args.selfplay, args.match, args.work_dir, keep=args.keep)
    except AssertionError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
