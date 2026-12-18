#!/usr/bin/env python3
"""Real-binary parallel self-play smoke test.

Runs three ``chessgo-selfplay`` worker processes concurrently against a single
in-process PyTorch ``InferenceServer`` (CPU, tiny model) and verifies that all
workers complete, every shard is valid, worker/game IDs are distinct, and at
least one forward pass coalesced requests from more than one worker.

Skipped by default when the C++ binaries are absent; CI sets
``CHESSGO_SELFPLAY`` (or builds into ``build/``).

Usage:
    python python/tests/test_parallel_selfplay_smoke.py --selfplay build/chessgo-selfplay
    CHESSGO_SELFPLAY=build/chessgo-selfplay python -m pytest python/tests/test_parallel_selfplay_smoke.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

import torch  # noqa: E402

from chessgo.inference_server import InferenceServer  # noqa: E402
from chessgo.model import ChessNet, ModelConfig  # noqa: E402
from chessgo.replay import load_sidecar_entries, read_replay_shard  # noqa: E402
from chessgo.selfplay_bridge import make_worker_specs, run_selfplay_workers  # noqa: E402

WORKERS = 3
GAMES_PER_WORKER = 2
GENERATION = 7
BATCH_SIZE = 4


def _resolve_selfplay() -> Path | None:
    env = os.environ.get("CHESSGO_SELFPLAY")
    if env:
        return Path(env)
    exe = "chessgo-selfplay.exe" if os.name == "nt" else "chessgo-selfplay"
    for candidate in (
        _REPO_ROOT / "build" / exe,
        _REPO_ROOT / "build" / "Release" / exe,
        _REPO_ROOT / "build" / "Debug" / exe,
    ):
        if candidate.is_file():
            return candidate
    return None


def run_parallel_selfplay(selfplay: Path) -> dict:
    torch.manual_seed(123)
    model = ChessNet(
        ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    )
    server = InferenceServer(
        device="cpu",
        amp=False,
        max_forward_batch=64,
        coalesce_seconds=0.02,
        models={0: model},
    )
    server.start()
    try:
        with tempfile.TemporaryDirectory(prefix="chessgo_parallel_selfplay_") as tmp:
            output_dir = Path(tmp) / "selfplay"
            specs = make_worker_specs(
                binary=str(selfplay),
                output_dir=output_dir,
                host="127.0.0.1",
                port=server.port,
                model_id=0,
                generation=GENERATION,
                base_seed=20261219,
                workers=WORKERS,
                games_per_worker=GAMES_PER_WORKER,
                visits=8,
                batch_size=BATCH_SIZE,
                temperature_plies=6,
                temperature=1.0,
                c_puct=1.5,
                dirichlet_alpha=0.3,
                dirichlet_epsilon=0.25,
                max_plies=20,
                timeout_seconds=300.0,
                session_salt=1,
            )
            summaries = run_selfplay_workers(specs)
            stats = server.stats()

            assert [int(summary["workerId"]) for summary in summaries] == list(range(WORKERS))
            assert [int(summary["games"]) for summary in summaries] == [GAMES_PER_WORKER] * WORKERS
            expected_pairs = {(w, g) for w in range(WORKERS) for g in range(GAMES_PER_WORKER)}
            entries = load_sidecar_entries(output_dir)
            assert len(entries) == WORKERS * GAMES_PER_WORKER

            seen_pairs: set[tuple[int, int]] = set()
            total_records = 0
            for entry in entries:
                worker = int(entry["worker"])
                sidecar_game_id = int(entry["game"])  # combined worker<<24 | gameIndex
                assert 0 <= worker < WORKERS
                assert sidecar_game_id == ((worker & 0xFF) << 24) | (sidecar_game_id & 0xFFFFFF)
                game_index = sidecar_game_id & 0xFFFFFF
                assert game_index < GAMES_PER_WORKER
                assert entry["file"] == f"shard_{GENERATION}_{worker}_{game_index}.cgr"
                seen_pairs.add((worker, game_index))

                shard_path = output_dir / str(entry["file"])
                info, records = read_replay_shard(shard_path, verify_records=True)
                assert info.record_count == int(entry["records"]) == len(records) > 0
                assert info.generation == GENERATION
                assert info.worker_id == worker
                assert info.game_id == sidecar_game_id
                assert info.crc32 == int(entry["crc32"])
                total_records += len(records)
            assert seen_pairs == expected_pairs
            assert total_records == sum(int(summary["positions"]) for summary in summaries)

            assert stats["failures"] == 0
            assert stats["requests"] >= WORKERS * GAMES_PER_WORKER
            assert stats["positions"] > 0
            # A single request holds at most BATCH_SIZE positions, so a larger
            # forward batch proves that requests from multiple workers coalesced.
            assert stats["max_batch_positions"] > BATCH_SIZE, stats
            return {
                "workers": WORKERS,
                "records": total_records,
                "requests": stats["requests"],
                "batches": stats["batches"],
                "maxBatchPositions": stats["max_batch_positions"],
                "meanBatchPositions": stats["mean_batch_positions"],
            }
    finally:
        server.stop()


def test_parallel_selfplay_smoke() -> None:
    """Pytest hook: runs only when the ``chessgo-selfplay`` binary is discoverable."""
    import pytest

    selfplay = _resolve_selfplay()
    if selfplay is None:
        pytest.skip("chessgo-selfplay binary not found (set CHESSGO_SELFPLAY)")
    result = run_parallel_selfplay(selfplay)
    print(
        "[ok] parallel self-play: {workers} workers, {records} records, "
        "{requests} requests in {batches} batches (max {maxBatchPositions}, mean {meanBatchPositions:.2f})".format(
            **result
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfplay", type=Path, default=_resolve_selfplay())
    args = parser.parse_args(argv)
    if args.selfplay is None or not args.selfplay.is_file():
        print(f"error: chessgo-selfplay binary not found: {args.selfplay}", file=sys.stderr)
        return 2
    try:
        result = run_parallel_selfplay(args.selfplay)
    except AssertionError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    print(
        "[ok] parallel self-play: {workers} workers, {records} records, "
        "{requests} requests in {batches} batches (max {maxBatchPositions}, mean {meanBatchPositions:.2f})".format(
            **result
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
