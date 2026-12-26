#!/usr/bin/env python3
"""lichess-bot engine entry point for Chessgo.

lichess-bot launches this file with the configured interpreter (see
config.yml.example: interpreter "python", name "chessgo_engine.py") and then
speaks plain UCI to its stdout/stdin. This wrapper simply forwards to
python/scripts/play_uci.py, which starts the in-process CGN1 inference
server with the checkpoint and proxies stdio to the real chessgo-uci binary
(all logs go to stderr, stdout stays pure UCI).

Defaults (override with env vars, no paid anything involved):
  checkpoint : $CHESSGO_CHECKPOINT or <repo>/models/dec23.pt
               (20-plane nohistory20 model; the old 56-plane models/best.pt
               is no longer the default — set CHESSGO_CHECKPOINT to use it)
  engine     : $CHESSGO_UCI or <repo>/build/Release/chessgo-uci.exe
               (falls back to play_uci.py's normal discovery if that file
               does not exist)
  device     : $CHESSGO_DEVICE or "cpu" (this laptop; use "cuda" on Kaggle)
  zero_planes: $CHESSGO_ZERO_PLANES, else resolved from the checkpoint with
               chessgo.checkpoint_mask.mask_for_checkpoint — the same
               shared rule the play UI applies in
               ui_server.zero_planes_for_checkpoint. For dec23.pt (20-plane,
               trained on Lichess/chess-position-evaluations FENs with
               counters fixed at "0 1", no declared inference_zero_planes)
               that is planes 17,18,19 forced to zero, exactly as in the
               UI. Set CHESSGO_ZERO_PLANES="" to serve unmasked instead.
               The resolved mask is passed explicitly as
               play_uci --zero-planes; the encoding (20-plane nohistory20
               vs 56-plane history56) is likewise derived from the loaded
               model's stem width in play_uci and passed to chessgo-uci
               as --featureset, so 20-plane checkpoints play correctly here.
  search     : fixed 512 visits (`go_commands.nodes: 512` in config.yml),
               batch 32 leaves per neural RPC, same c-puct/FPU as the UI.
               Speedups vs the old batch-4/200-visit setup: ONNX CPU
               evaluation (disable with $CHESSGO_ONNX=0), no timed coalesce
               wait in play_uci's single-client path, the larger MCTS batch
               (amortizes per-call inference overhead; virtual loss keeps
               batch leaves diverse), and the inference server's exact
               position-evaluation cache (transpositions and re-searched
               subtree positions skip the forward pass; results are
               bit-identical). Override the batch with $CHESSGO_BATCH.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "dec23.pt"
_UNSET = object()


def resolve_checkpoint() -> str:
    return os.environ.get("CHESSGO_CHECKPOINT") or str(_DEFAULT_CHECKPOINT)


def resolve_zero_planes(checkpoint: str) -> str | None:
    """Comma-separated zero planes for ``checkpoint``, or None to let
    play_uci auto-resolve the mask itself.

    $CHESSGO_ZERO_PLANES wins verbatim ("" = explicitly unmasked).
    Otherwise the shared checkpoint_mask rule (identical to the play UI's
    zero_planes_for_checkpoint) decides; for dec23.pt that is "17,18,19".
    """
    override = os.environ.get("CHESSGO_ZERO_PLANES")
    if override is not None:
        return override.strip()
    try:
        python_dir = str(REPO_ROOT / "python")
        if python_dir not in sys.path:
            sys.path.insert(0, python_dir)
        from chessgo.checkpoint_mask import mask_for_checkpoint

        return ",".join(str(p) for p in mask_for_checkpoint(checkpoint))
    except Exception as exc:  # noqa: BLE001 - play_uci applies the same auto rule
        print(
            f"chessgo_engine: could not resolve zero_planes for {checkpoint} ({exc}); "
            "play_uci auto-mask applies",
            file=sys.stderr,
            flush=True,
        )
        return None


def build_argv(
    *,
    checkpoint: str | None = None,
    zero_planes: str | None = _UNSET,  # type: ignore[assignment]
) -> list[str]:
    """play_uci argv for this wrapper (testable without launching anything)."""
    resolved_checkpoint = checkpoint or resolve_checkpoint()
    resolved_zero_planes = (
        resolve_zero_planes(resolved_checkpoint) if zero_planes is _UNSET else zero_planes
    )
    argv = [
        "--checkpoint",
        resolved_checkpoint,
        "--device",
        os.environ.get("CHESSGO_DEVICE", "cpu"),
        # Mirror the play UI (play_ui.py defaults): AMP off
        # (play_uci defaults it on; gate is CUDA-only so CPU is unaffected,
        # but keep the flag identical), batch 32 below.
        "--no-amp",
    ]
    # MCTS leaves per neural RPC (play_uci --batch default 32, same default
    # as the play UI's ui_server.build_engine_command). The single-game
    # search is inference-bound, so larger batches (amortized per-call
    # overhead, virtual-loss-diverse leaves) are the main nodes/sec lever;
    # override with $CHESSGO_BATCH (e.g. 4 for the old sequential search).
    argv += ["--batch", os.environ.get("CHESSGO_BATCH", "32")]
    # ONNX CPU fast path (play_uci default on; same fp32 graph, no search
    # change). Set CHESSGO_ONNX=0 to force eager PyTorch evaluation.
    argv += ["--no-onnx" if os.environ.get("CHESSGO_ONNX", "1") == "0" else "--onnx"]
    if resolved_zero_planes is not None:
        argv += ["--zero-planes", resolved_zero_planes]
    uci_bin = os.environ.get("CHESSGO_UCI") or str(REPO_ROOT / "build" / "Release" / "chessgo-uci.exe")
    if Path(uci_bin).is_file():
        argv += ["--uci-bin", uci_bin]
    return argv


def main() -> int:
    play_uci_path = REPO_ROOT / "python" / "scripts" / "play_uci.py"
    spec = importlib.util.spec_from_file_location("chessgo_play_uci", play_uci_path)
    if spec is None or spec.loader is None:
        print(f"cannot load {play_uci_path}", file=sys.stderr)
        return 2
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    argv = build_argv()
    print(f"chessgo_engine: play_uci argv={argv}", file=sys.stderr, flush=True)
    return int(module.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
