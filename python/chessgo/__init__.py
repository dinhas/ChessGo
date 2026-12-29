"""Python side of Chessgo: replay format, network, trainer and inference server.
Encoding and legal moves come from the C++ side; no external chess code is used.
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
