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
    mate_discount: float = 1.0,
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


def _parse_zero_planes(value: str) -> tuple[int, ...]:
    """Parse ``--zero-planes 17,18,19`` (empty string = explicitly no mask)."""
    cleaned: list[int] = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            plane = int(token)
        except ValueError:
            raise argparse.ArgumentTypeError(f"zero plane must be an int, got {token!r}") from None
        if plane < 0 or plane > 255:
            raise argparse.ArgumentTypeError(f"zero plane out of range: {plane}")
        if plane not in cleaned:
            cleaned.append(plane)
    return tuple(sorted(cleaned))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="path to trained .pt checkpoint")
    parser.add_argument("--uci-bin", default=None, help="path to chessgo-uci binary")
    parser.add_argument("--device", default="cpu", help="inference device (default cpu)")
    # AMP only takes effect on CUDA (the server gates it on device type), so
    # defaulting it on is a free GPU speedup and a no-op on CPU.
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--onnx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "evaluate on CPU via ONNX Runtime (same fp32 graph/weights; ~1.9x forward "
            "speedup measured at batch 4). Falls back to eager PyTorch when "
            "onnxruntime/onnx are unavailable or export fails. Use --no-onnx for parity A/B."
        ),
    )
    parser.add_argument("--mate-discount", type=float, default=1.0)
    parser.add_argument("--max-forward-batch", type=int, default=64)
    # Default 0 (was 0.5): this process serves exactly one sequential C++
    # client, so a timed coalesce wait can never merge requests (the next
    # request only arrives after the previous response) — it only adds
    # latency, measured at ~18ms/batch on Windows (timeout oversleep) for
    # 200-node batch-4 searches. The inference server still coalesces
    # already-queued requests; pass --coalesce-ms >0 only for multi-client
    # servers. No effect on model outputs or search: batches are identical.
    parser.add_argument("--coalesce-ms", type=float, default=0.0)
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help=(
            "MCTS leaves collected per neural RPC (default 32; was 4). Larger "
            "batches amortize the per-call inference/RPC overhead - the "
            "single-game search is inference-bound, so this is the main "
            "nodes/sec lever (virtual loss keeps the leaves in a batch "
            "diverse, at some search-staleness cost vs batch 4)."
        ),
    )
    parser.add_argument(
        "--eval-cache-size",
        type=int,
        default=50_000,
        help=(
            "per-model exact position-evaluation cache entries in the "
            "inference server (0 disables). Cache hits (transpositions, "
            "subtree positions re-searched next move) return bit-identical "
            "value/policy without a forward pass."
        ),
    )
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--fpu-reduction", type=float, default=0.15)
    parser.add_argument("--fpu-value", type=float, default=0.0)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument(
        "--zero-planes",
        type=_parse_zero_planes,
        default=None,
        help=(
            "comma-separated input planes to force to zero at inference, e.g. 17,18,19 "
            "(empty string = no mask). Default: auto from the checkpoint via "
            "chessgo.checkpoint_mask.mask_for_checkpoint — the same rule the play UI uses "
            "(ui_server.zero_planes_for_checkpoint), so legacy 20-plane Stockfish-eval "
            "checkpoints such as models/dec23.pt mask planes 17,18,19."
        ),
    )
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
        use_onnx_cpu=bool(args.onnx),
        eval_cache_size=args.eval_cache_size,
    )
    server.register_checkpoint(0, str(args.checkpoint))
    # RL v3 (§4.3): apply the checkpoint's declared inference plane mask
    # (legacy SL checkpoints mask 17-19; RL-fine-tuned ones declare []).
    # This is the same decision the play UI makes in
    # ui_server.zero_planes_for_checkpoint (both delegate to
    # chessgo.checkpoint_mask). --zero-planes overrides it explicitly
    # (the Lichess wrapper passes the resolved mask through).
    from chessgo.checkpoint_mask import mask_for_checkpoint

    mask = tuple(args.zero_planes) if args.zero_planes is not None else mask_for_checkpoint(str(args.checkpoint))
    # The checkpoint's stem width decides the encoding the C++ process must
    # use (20-plane current vs 56-plane legacy) — never guess it.
    featureset = server.model_input_planes(0)
    out_of_range = [p for p in mask if not 0 <= p < int(featureset)]
    if out_of_range:
        LOGGER.error(
            "zero_planes %s are outside the %s-plane input of %s",
            out_of_range,
            featureset,
            args.checkpoint,
        )
        server.stop()
        return 2
    if mask:
        server.set_zero_planes(0, mask)
    LOGGER.info(
        "checkpoint %s input_planes=%s zero_planes=%s onnx_cpu=%s batch=%s",
        args.checkpoint,
        featureset,
        list(mask),
        server.using_onnx_cpu(0),
        args.batch,
    )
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
