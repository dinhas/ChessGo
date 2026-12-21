#!/usr/bin/env python3
"""lichess-bot engine entry point for Chessgo.

lichess-bot launches this file with the configured interpreter (see
config.yml.example: interpreter "python", name "chessgo_engine.py") and then
speaks plain UCI to its stdout/stdin. This wrapper simply forwards to
python/scripts/play_uci.py, which starts the in-process CGN1 inference
server with the checkpoint and proxies stdio to the real chessgo-uci binary
(all logs go to stderr, stdout stays pure UCI).

Defaults (override with env vars, no paid anything involved):
  checkpoint : $CHESSGO_CHECKPOINT or <repo>/models/best.pt
  engine     : $CHESSGO_UCI or <repo>/build/Release/chessgo-uci.exe
               (falls back to play_uci.py's normal discovery if that file
               does not exist)
  device     : $CHESSGO_DEVICE or "cpu" (this laptop; use "cuda" on Kaggle)
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    play_uci_path = REPO_ROOT / "python" / "scripts" / "play_uci.py"
    spec = importlib.util.spec_from_file_location("chessgo_play_uci", play_uci_path)
    if spec is None or spec.loader is None:
        print(f"cannot load {play_uci_path}", file=sys.stderr)
        return 2
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    checkpoint = os.environ.get("CHESSGO_CHECKPOINT") or str(REPO_ROOT / "models" / "best.pt")
    argv = ["--checkpoint", checkpoint, "--device", os.environ.get("CHESSGO_DEVICE", "cpu")]
    # MCTS leaves per neural RPC (play_uci --batch, library default 4).
    # Measured on the dev laptop (5s search): batch 4 -> ~230 nodes,
    # batch 16 -> ~480, batch 32 -> ~544 (inference-bound single game, so
    # bigger batches amortize the forward pass). Default 32 here; override
    # with $env:CHESSGO_BATCH before launching lichess-bot.
    argv += ["--batch", os.environ.get("CHESSGO_BATCH", "32")]
    uci_bin = os.environ.get("CHESSGO_UCI") or str(REPO_ROOT / "build" / "Release" / "chessgo-uci.exe")
    if Path(uci_bin).is_file():
        argv += ["--uci-bin", uci_bin]
    return int(module.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
