"""Constants shared with the C++ implementation and locked in docs/encoding.md,
docs/replay.md and docs/inference-protocol.md. Keep these in sync with
cpp/include/chessgo/{encoding,replay,neural_client}.hpp.
"""

from __future__ import annotations

# Position encoding (docs/encoding.md). No-history 20-plane featureset
# (ADR-011): 12 current-board piece planes + castling/ep/clock/repetition.
PIECE_PLANES = 12
INPUT_PLANES = 20
PLANE_BYTES = 8
ENCODED_BYTES = INPUT_PLANES * PLANE_BYTES  # 160
POLICY_SQUARES = 64
POLICY_BASE_LOGITS = POLICY_SQUARES * POLICY_SQUARES  # 4096
POLICY_PROMO_CLASSES = 4  # queen, rook, bishop, knight -> classes 1..4
TOTAL_POLICY_ACTIONS = POLICY_BASE_LOGITS * (1 + POLICY_PROMO_CLASSES)  # 20480
INVALID_POLICY_INDEX = 0xFFFF
MAX_POLICY_INDEX = (POLICY_PROMO_CLASSES << 12) | (63 << 6) | 63  # 20479

# Replay shards (docs/replay.md).
REPLAY_MAGIC = b"CGR1"
REPLAY_MAGIC_INT = 0x31524743  # little-endian bytes "CGR1"
REPLAY_VERSION = 3
REPLAY_HEADER_SIZE = 64
REPLAY_RECORD_SIZE = 820
REPLAY_TOPK = 32
REPLAY_MAX_LEGAL_MOVES = 256

# Neural inference protocol (docs/inference-protocol.md).
NEURAL_MAGIC = 0x314E4743  # little-endian bytes "CGN1"
NEURAL_VERSION = 1
MAX_NEURAL_BATCH = 256
MAX_NEURAL_LEGAL_MOVES = 256
