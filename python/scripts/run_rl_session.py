#!/usr/bin/env python3
"""Run RL self-play fine-tuning generations (generate -> train -> gate).

Example (Kaggle GPU, after building the C++ binaries):
    python python/scripts/run_rl_session.py --config configs/rl_kaggle_gpu.yaml

CPU/mini smoke (no init checkpoint, tiny net):
    python python/scripts/run_rl_session.py --config configs/rl_mini_cpu.yaml

Overrides use dotted paths with JSON-parsed values, e.g.
    --set selfplay.visits=128 --set train.init_checkpoint=models/dec27.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.rl_session import RLSessionConfig, run_session  # noqa: E402


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _apply_set(data: dict[str, Any], assignment: str) -> None:
    key, separator, raw = assignment.partition("=")
    if not separator or not key.strip():
        raise ValueError(f"--set expects dotted.path=value, got {assignment!r}")
    parts = [part.strip() for part in key.split(".") if part.strip()]
    cursor: dict[str, Any] = data
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    cursor[parts[-1]] = _parse_value(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="RL session YAML config")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE", help="dotted-path override (repeatable)")
    parser.add_argument("--generations", type=int, default=None, help="override number of generations this run")
    parser.add_argument("--resume", action="store_true", help="resume from work_dir last_candidate.pt/session.json")
    parser.add_argument("--log-file", default="", help="path to JSON training session log (default: <work_dir>/training_log.json)")
    parser.add_argument("--selfplay-binary", default="", help="path to chessgo-selfplay (default: build/)")
    parser.add_argument("--match-binary", default="", help="path to chessgo-match (default: build/)")
    args = parser.parse_args(argv)

    data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    for assignment in args.set:
        _apply_set(data, assignment)
    if args.generations is not None:
        data["generations"] = int(args.generations)
    if args.selfplay_binary:
        data["selfplay_binary"] = args.selfplay_binary
    if args.match_binary:
        data["match_binary"] = args.match_binary
    if args.log_file:
        data["log_file"] = args.log_file

    config = RLSessionConfig.from_dict(data)
    log_file = str(Path(config.log_file) if config.log_file else Path(config.work_dir) / "training_log.json")
    reports = run_session(config, resume=bool(args.resume))
    print(
        json.dumps(
            {
                "generations_completed": len(reports),
                "work_dir": config.work_dir,
                "log_file": log_file,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
