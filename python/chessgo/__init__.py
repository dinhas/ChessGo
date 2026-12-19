"""Python side of Chessgo: replay format, Mini network, trainer, inference server
and session orchestration. Everything here consumes data produced by our own
C++ self-play; no external chess code, weights or games are used.
"""

from .constants import (
    ENCODED_BYTES,
    INPUT_PLANES,
    INVALID_POLICY_INDEX,
    NEURAL_MAGIC,
    NEURAL_VERSION,
    POLICY_BASE_LOGITS,
    POLICY_PROMO_CLASSES,
    REPLAY_HEADER_SIZE,
    REPLAY_MAGIC,
    REPLAY_MAX_LEGAL_MOVES,
    REPLAY_RECORD_SIZE,
    REPLAY_TOPK,
    REPLAY_VERSION,
)

__all__ = [
    "ENCODED_BYTES",
    "INPUT_PLANES",
    "INVALID_POLICY_INDEX",
    "NEURAL_MAGIC",
    "NEURAL_VERSION",
    "POLICY_BASE_LOGITS",
    "POLICY_PROMO_CLASSES",
    "REPLAY_HEADER_SIZE",
    "REPLAY_MAGIC",
    "REPLAY_MAX_LEGAL_MOVES",
    "REPLAY_RECORD_SIZE",
    "REPLAY_TOPK",
    "REPLAY_VERSION",
]
