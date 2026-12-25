#!/usr/bin/env python3
"""Serve one or more checkpoints over the Chessgo neural inference protocol.

Most users will not need this: ``run_session.py`` starts an in-process
inference server for self-play and evaluation. This standalone entry point is
useful for manual diagnostics and for driving ``chessgo-selfplay`` or
``chessgo-match`` by hand.

Example:
    python python/scripts/serve_model.py --model 0=state/checkpoints/gen_000001_step_000050.pt \
        --port 5000 --device cuda:1
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.inference_server import InferenceServer  # noqa: E402

LOGGER = logging.getLogger("chessgo.serve")


def _parse_models(values: list[str]) -> dict[int, str]:
    models: dict[int, str] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"--model expects MODEL_ID=PATH, got {raw!r}")
        key, path = raw.split("=", 1)
        try:
            model_id = int(key)
        except ValueError as error:
            raise SystemExit(f"invalid model id in {raw!r}") from error
        if model_id < 0:
            raise SystemExit("model id must be non-negative")
        if not Path(path).is_file():
            raise SystemExit(f"checkpoint not found: {path}")
        models[model_id] = path
    return models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-forward-batch", type=int, default=512)
    parser.add_argument("--coalesce-ms", type=float, default=0.5)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO))

    models = _parse_models(args.model)
    if not models:
        parser.error("at least one --model ID=PATH is required")

    server = InferenceServer(
        host=args.host,
        port=args.port,
        device=args.device,
        amp=args.amp,
        max_forward_batch=args.max_forward_batch,
        coalesce_seconds=args.coalesce_ms / 1000.0,
        # CPU-only ONNX fast path (gated inside the server; CUDA unchanged).
        use_onnx_cpu=True,
    )
    from chessgo.checkpoint_mask import mask_for_checkpoint

    for model_id, path in sorted(models.items()):
        server.register_checkpoint(model_id, path)
        # RL v3 (§4.3): per-checkpoint declared inference mask (legacy SL
        # checkpoints mask 17-19; RL-fine-tuned ones declare []).
        mask = mask_for_checkpoint(path)
        if mask:
            server.set_zero_planes(model_id, mask)
        LOGGER.info("registered model_id=%d from %s (zero_planes=%s)", model_id, path, list(mask))
    server.start()
    print(json.dumps({"listening": f"{args.host}:{server.port}", "models": sorted(models)}), flush=True)

    stop = threading.Event()

    def handle_signal(signum, _frame) -> None:
        LOGGER.info("signal %s received; shutting down", signum)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, handle_signal)
        except (ValueError, OSError):
            pass

    try:
        while not stop.wait(0.5):
            pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
