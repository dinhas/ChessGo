#!/usr/bin/env python3
"""Launch the Chessgo web UI (FastAPI backend + optional built frontend).

Examples:
    # material placeholder opponent (no checkpoint needed):
    python python/scripts/play_ui.py

    # trained bot (one checkpoint, reused for both sides until changed):
    python python/scripts/play_ui.py --model-a runs/sl_mini_cpu/best.pt

    # two checkpoints for bot-vs-bot at startup (more can be picked in the UI):
    python python/scripts/play_ui.py --model-a runs/a/best.pt --model-b runs/b/best.pt --device cpu

Then open the printed URL in a browser. In development, run the Vite dev
server instead (see docs/ui.md); it proxies /api and /ws to this backend.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.inference_server import InferenceServer  # noqa: E402
from chessgo.ui_server import create_app, default_match_binary, default_uci_binary  # noqa: E402

LOGGER = logging.getLogger("chessgo.play_ui")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-a", type=Path, default=None, help="checkpoint for side A / model_id 0")
    parser.add_argument(
        "--model-b",
        type=Path,
        default=None,
        help="checkpoint for side B / model_id 1 (defaults to --model-a when omitted)",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="alias for --model-a")
    parser.add_argument("--uci-bin", default=None, help="path to chessgo-uci binary")
    parser.add_argument("--match-bin", default=None, help="path to chessgo-match binary")
    parser.add_argument("--device", default="cpu", help="inference device (default cpu)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8911)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    model_a = args.model_a or args.checkpoint
    model_b = args.model_b or model_a
    initial_models: dict[int, str] = {}
    for model_id, path in ((0, model_a), (1, model_b)):
        if path is None:
            continue
        if not path.is_file():
            LOGGER.error("checkpoint not found: %s", path)
            return 2
        initial_models[model_id] = str(path)

    uci_binary = args.uci_bin or default_uci_binary()
    if not uci_binary or not Path(uci_binary).is_file():
        LOGGER.error(
            "chessgo-uci not found; build it first (see docs/ui.md) or pass --uci-bin / set CHESSGO_UCI. "
            "The UI server will still start and report this in /api/health."
        )
        uci_binary = uci_binary or "chessgo-uci"
    match_binary = args.match_bin or default_match_binary() or "chessgo-match"

    # Always start an inference server, even when no checkpoint is supplied at
    # launch. The UI lists checkpoints and may register one after startup; a
    # missing server here made selecting a neural model fail with HTTP 503.
    # With no initial models this is a lightweight empty registry until the user
    # selects a checkpoint. The material placeholder still needs no inference.
    server: InferenceServer | None = InferenceServer(
        host="127.0.0.1",
        port=0,
        device=args.device,
        amp=args.amp,
        max_forward_batch=64,
        # UI games are played one move at a time (single sequential client),
        # so a timed coalesce wait can only add latency (~18ms/batch on
        # Windows); already-queued requests still coalesce in the server.
        coalesce_seconds=0.0,
        # ONNX CPU fast path (same fp32 graph; gated to CPU inside the
        # server, so --device cuda is unaffected and missing
        # onnxruntime/onnx falls back to eager PyTorch).
        use_onnx_cpu=True,
    )
    server.start()

    app = create_app(
        uci_binary=uci_binary,
        match_binary=match_binary,
        inference_server=server,
        initial_models=initial_models or None,
    )

    import uvicorn  # local import: only needed when actually serving

    url = f"http://{args.host}:{args.port}"
    print(f"Chessgo UI: {url}")
    print(f"  engine: {uci_binary}")
    print(f"  match:  {match_binary}")
    print(f"  models: {initial_models or 'material placeholder (pick a checkpoint in the UI to register one)'}")
    print("  (dev alternative: npm run dev in ui/frontend, proxies to this backend)")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=str(args.log_level).lower())
    finally:
        if server is not None:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
