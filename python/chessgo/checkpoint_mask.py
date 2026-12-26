"""Inference-time plane mask decision for checkpoints (RL v3, §4.3).

Precedence:
  (a) checkpoint metadata ``inference_zero_planes`` present (even ``[]``)
      -> that tuple (``[]`` means explicitly unmasked: RL-fine-tuned models);
  (b) RL session publishing filename ``gen_<n>_step_<n>.pt``
      -> ``()`` (RL-fine-tuned from the SL anchor with ``history_unmask``:
      planes 17-19 were trained on real game history, so the legacy SL
      source rule must not mask them even when the checkpoint carries no
      declared mask, e.g. saved by an older trainer);
  (c) legacy rule: 20-plane AND (filename ``finalstockfish.pt`` OR
      ``extra.source`` contains ``Lichess/chess-position-evaluations``)
      -> ``(17, 18, 19)`` (SL models trained on fixed ``0 1`` FEN counters);
  (d) otherwise ``()``.

Legacy checkpoints without the metadata key keep today's UI behaviour.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

LEGACY_FILENAME = "finalstockfish.pt"
LEGACY_ZERO_PLANES: tuple[int, ...] = (17, 18, 19)
LEGACY_SOURCE_MARKER = "Lichess/chess-position-evaluations"
RL_SESSION_FILENAME_RE = re.compile(r"^gen_\d+_step_\d+\.pt$", re.IGNORECASE)


def is_rl_session_checkpoint(path: str | Path) -> bool:
    """True for session-published RL checkpoints (``gen_<n>_step_<n>.pt``)."""
    return RL_SESSION_FILENAME_RE.match(Path(str(path)).name) is not None


def legacy_mask(path: str | Path, planes: int | None, source: str = "") -> tuple[int, ...]:
    """The pre-metadata filename/source rule (``()`` when it does not apply)."""
    if planes != 20:
        return ()
    if Path(str(path)).name.lower() == LEGACY_FILENAME:
        return LEGACY_ZERO_PLANES
    if LEGACY_SOURCE_MARKER in (source or ""):
        return LEGACY_ZERO_PLANES
    return ()


def declared_mask(metadata: dict[str, Any] | None) -> tuple[int, ...] | None:
    """The mask explicitly declared in metadata, or None when undeclared.

    ``()`` is a valid declared value (explicitly unmasked RL checkpoints).
    """
    if not isinstance(metadata, dict) or not metadata:
        return None
    declared = metadata.get("inference_zero_planes")
    if isinstance(declared, (list, tuple)):
        return tuple(int(p) for p in declared)
    extra = metadata.get("extra") or {}
    if isinstance(extra, dict) and isinstance(extra.get("inference_zero_planes"), (list, tuple)):
        return tuple(int(p) for p in extra["inference_zero_planes"])
    return None


def metadata_mask(metadata: dict[str, Any] | None, path: str | Path = "") -> tuple[int, ...] | None:
    """Mask from already-read metadata, or None when metadata is absent.

    Returns ``()`` for an explicit empty mask (present key), the legacy rule
    for metadata without the key.
    """
    if not isinstance(metadata, dict) or not metadata:
        return None
    declared = declared_mask(metadata)
    if declared is not None:
        return declared
    if is_rl_session_checkpoint(path):
        return ()
    extra = metadata.get("extra") or {}
    source = str(extra.get("source") or "") if isinstance(extra, dict) else ""
    planes = metadata.get("input_planes")
    return legacy_mask(path, int(planes) if planes is not None else None, source)


def mask_for_checkpoint(path: str | Path, metadata: dict[str, Any] | None = None) -> tuple[int, ...]:
    """Planes to zero at inference for the checkpoint at ``path``.

    Reads checkpoint metadata when ``metadata`` is not supplied. When the
    file cannot be read, falls back to the filename-only legacy rule so UI
    serving of ``finalstockfish.pt`` keeps working.
    """
    if metadata is None:
        try:
            from .trainer import read_checkpoint_metadata

            metadata = read_checkpoint_metadata(path)
        except Exception:  # noqa: BLE001 - mask decision falls back to filename only
            metadata = None
    mask = metadata_mask(metadata, path)
    if mask is not None:
        return mask
    if is_rl_session_checkpoint(path):
        return ()
    if Path(str(path)).name.lower() == LEGACY_FILENAME:
        return LEGACY_ZERO_PLANES
    return ()
