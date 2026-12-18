#!/usr/bin/env python3
"""Run one stateless Chessgo training session (restore -> loop -> publish).

Local example:
    python python/scripts/run_session.py --config configs/mini_smoke.yaml

Kaggle example (from the repository root):
    python python/scripts/run_session.py --config configs/kaggle_smoke.yaml \
        --work-dir /kaggle/working/chessgo

The session stops at max_generations, at max_minutes (minus finalize reserve),
or on Ctrl+C and always tries to publish and verify the final state.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Allow running as a plain script from a fresh clone without installing the package.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.config import SessionConfig, load_config  # noqa: E402
from chessgo.orchestrator import Binaries, SessionRunner  # noqa: E402
from chessgo.state import create_store  # noqa: E402

LOGGER = logging.getLogger("chessgo.run")


def _parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"--set expects dotted.path=value, got {raw!r}")
        key, text = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"empty config key in --set {raw!r}")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        overrides[key] = value
    return overrides


def _default_binary(name: str) -> str | None:
    env_name = "CHESSGO_" + name.upper().replace("-", "_")
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    executable = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        _REPO_ROOT / "build" / executable,
        _REPO_ROOT / "build" / "Release" / executable,
        _REPO_ROOT / "build" / "Debug" / executable,
        _REPO_ROOT / "build" / "bin" / executable,
        _REPO_ROOT / executable,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    return found


def _resolve_binary(explicit: str | None, name: str) -> str:
    resolved = explicit or _default_binary(name)
    if not resolved:
        env_name = "CHESSGO_" + name.upper().replace("-", "_")
        raise SystemExit(
            f"could not find {name}; pass --{name}-bin, set {env_name}, "
            "or build the C++ targets first (see README.md)"
        )
    if not Path(resolved).is_file():
        raise SystemExit(f"binary does not exist: {resolved}")
    return resolved


def _kaggle_secret(key: str) -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret(key)
    except Exception:
        return None


def _resolve_hf_token(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CHESSGO_HF_TOKEN"):
        if os.environ.get(env_name):
            return os.environ[env_name]
    for secret_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CHESSGO_HF_TOKEN"):
        secret = _kaggle_secret(secret_name)
        if secret:
            return secret
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "mini_smoke.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--selfplay-bin", default=None, help="path to chessgo-selfplay")
    parser.add_argument("--match-bin", default=None, help="path to chessgo-match")
    parser.add_argument("--work-dir", type=Path, default=None, help="scratch directory for this session")
    parser.add_argument("--state-dir", type=Path, default=None, help="override state.local_dir")
    parser.add_argument("--report-out", type=Path, default=None, help="where to write the JSON report")
    parser.add_argument("--hf-repo", default=None, help="override state.hf_repo")
    parser.add_argument("--hf-repo-type", choices=("dataset", "model"), default=None)
    parser.add_argument("--hf-token", default=None, help="prefer Kaggle Secrets/env; never pass on shared shells")
    parser.add_argument("--max-generations", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--trainer-device", default=None)
    parser.add_argument("--inference-device", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    overrides = _parse_overrides(args.overrides)
    for key, value in (
        ("max_generations", args.max_generations),
        ("max_minutes", args.max_minutes),
        ("seed", args.seed),
        ("trainer_device", args.trainer_device),
        ("inference_device", args.inference_device),
        ("state.local_dir", str(args.state_dir) if args.state_dir is not None else None),
        ("state.hf_repo", args.hf_repo),
        ("state.hf_repo_type", args.hf_repo_type),
    ):
        if value is not None:
            overrides[key] = value

    config: SessionConfig = load_config(args.config, overrides)
    binaries = Binaries(
        selfplay=_resolve_binary(args.selfplay_bin, "chessgo-selfplay"),
        match=_resolve_binary(args.match_bin, "chessgo-match"),
    )
    work_dir = args.work_dir if args.work_dir is not None else _REPO_ROOT / "runs" / config.name
    report_path = args.report_out if args.report_out is not None else work_dir / "report.json"

    hf_token = _resolve_hf_token(args.hf_token) if config.state.backend == "hf" else None
    if config.state.backend == "hf" and not hf_token:
        LOGGER.warning(
            "HF backend selected but no token found in env or Kaggle Secrets; "
            "only public repos or anonymous access will work"
        )
    store = create_store(
        config.state.backend,
        state_dir=config.state.local_dir,
        hf_repo=config.state.hf_repo or None,
        hf_token=hf_token,
        hf_repo_type=config.state.hf_repo_type,
    )

    runner = SessionRunner(
        config,
        binaries,
        store,
        work_dir,
        report_path=report_path,
        logger=LOGGER,
    )
    try:
        report = runner.run()
    except KeyboardInterrupt:
        LOGGER.error("interrupted; state from the last publish remains authoritative")
        return 130
    summary = {
        "runId": report["runId"],
        "session": report["session"],
        "generation": report["generation"],
        "globalStep": report["globalStep"],
        "generationsRun": report["generationsRun"],
        "stopReason": report["stopReason"],
        "wallSeconds": report["wallSeconds"],
        "verifiedRestore": report["verifiedRestore"],
        "reportPath": str(report_path),
        "published": report["published"],
        "throughput": report["throughput"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
