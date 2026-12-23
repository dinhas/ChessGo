#!/usr/bin/env python3
"""Launch neural ``chessgo-uci`` backed by the in-process CGN1 inference server.

All Python logs go strictly to ``stderr`` so ``stdout`` stays pure UCI traffic
for GUIs and command-line clients.

Example:
    python python/scripts/play_uci.py --checkpoint runs/sl_mini_cpu/best.pt
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.inference_server import InferenceServer  # noqa: E402

LOGGER = logging.getLogger("chessgo.play_uci")


def _default_uci_binary() -> str | None:
    env_value = os.environ.get("CHESSGO_UCI")
    if env_value:
        return env_value
    executable = "chessgo-uci.exe" if os.name == "nt" else "chessgo-uci"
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
    return shutil.which("chessgo-uci")


def build_uci_command(
    binary: str,
    *,
    host: str,
    port: int,
    model_id: int = 0,
    batch_size: int = 4,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.15,
    fpu_value: float = 0.0,
    mate_discount: float = 0.99,
    timeout_ms: int = 30000,
    featureset: int | str | None = None,
) -> list[str]:
    command = [
        binary,
        "--evaluator",
        "neural",
        "--host",
        host,
        "--port",
        str(int(port)),
        "--model-id",
        str(int(model_id)),
        "--timeout-ms",
        str(int(timeout_ms)),
        "--batch",
        str(int(batch_size)),
        "--c-puct",
        str(float(c_puct)),
        "--fpu-reduction",
        str(float(fpu_reduction)),
        "--fpu-value",
        str(float(fpu_value)),
        "--mate-discount",
        str(float(mate_discount)),
    ]
    if featureset is not None:
        from chessgo.constants import featureset_for_planes, planes_for_featureset

        command.extend(["--featureset", featureset_for_planes(planes_for_featureset(featureset))])
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="path to trained .pt checkpoint")
    parser.add_argument("--uci-bin", default=None, help="path to chessgo-uci binary")
    parser.add_argument("--device", default="cpu", help="inference device (default cpu)")
    # AMP only takes effect on CUDA (the server gates it on device type), so
    # defaulting it on is a free GPU speedup and a no-op on CPU.
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mate-discount", type=float, default=0.99)
    parser.add_argument("--max-forward-batch", type=int, default=64)
    parser.add_argument("--coalesce-ms", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=4, help="MCTS batch size per neural RPC")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--fpu-reduction", type=float, default=0.15)
    parser.add_argument("--fpu-value", type=float, default=0.0)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--log-level", default="WARNING")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, str(args.log_level).upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not args.checkpoint.is_file():
        LOGGER.error("checkpoint not found: %s", args.checkpoint)
        return 2
    binary = args.uci_bin or _default_uci_binary()
    if not binary or not Path(binary).is_file():
        LOGGER.error("could not find chessgo-uci; pass --uci-bin or set CHESSGO_UCI")
        return 2

    server = InferenceServer(
        host="127.0.0.1",
        port=0,
        device=args.device,
        amp=args.amp,
        max_forward_batch=args.max_forward_batch,
        coalesce_seconds=args.coalesce_ms / 1000.0,
    )
    server.register_checkpoint(0, str(args.checkpoint))
    # The checkpoint's stem width decides the encoding the C++ process must
    # use (20-plane current vs 56-plane legacy) — never guess it.
    featureset = server.model_input_planes(0)
    server.start()
    cmd = build_uci_command(
        binary,
        host="127.0.0.1",
        port=server.port,
        model_id=0,
        batch_size=args.batch,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction,
        fpu_value=args.fpu_value,
        mate_discount=args.mate_discount,
        timeout_ms=args.timeout_ms,
        featureset=featureset,
    )
    LOGGER.info("starting neural UCI server on 127.0.0.1:%d, cmd=%s", server.port, cmd)

    proc: subprocess.Popen[bytes] | None = None

    def _forward_signal(signum, _frame) -> None:
        if proc is not None and proc.poll() is None:
            proc.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _forward_signal)
        except (ValueError, OSError):
            pass

    try:
        proc = subprocess.Popen(cmd, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
        return int(proc.wait())
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
