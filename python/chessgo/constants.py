"""Constants shared with the C++ implementation and locked in docs/encoding.md,
docs/replay.md and docs/inference-protocol.md. Keep these in sync with
cpp/include/chessgo/{encoding,replay,neural_client}.hpp.
"""

from __future__ import annotations

# Position encoding (docs/encoding.md). Two independent featuresets exist so
# an older checkpoint can be matched against a newer one through one server:
# - current (ADR-011): no-history 20-plane — 12 current-board piece planes +
#   castling/ep/clock/repetition. This is what training/replay (v3) use.
# - legacy: 56-plane with 4 history plies (pre-ADR-011 replay v2 layout).
#   Only the legacy *inference* encoder/decoder below produces/consumes it;
#   nothing writes legacy replay records any more.
PIECE_PLANES = 12
INPUT_PLANES = 20
PLANE_BYTES = 8
ENCODED_BYTES = INPUT_PLANES * PLANE_BYTES  # 160
LEGACY_INPUT_PLANES = 56
LEGACY_ENCODED_BYTES = LEGACY_INPUT_PLANES * PLANE_BYTES  # 448
SUPPORTED_INPUT_PLANES = (INPUT_PLANES, LEGACY_INPUT_PLANES)
ENCODED_BYTES_BY_PLANES = {20: ENCODED_BYTES, 56: LEGACY_ENCODED_BYTES}
FEATURESET_NAMES = {20: "nohistory20", 56: "history56"}
PLANE_COUNT_BY_FEATURESET = {"nohistory20": 20, "history56": 56, "20": 20, "56": 56}


def encoded_bytes_for_planes(input_planes: int) -> int:
    try:
        return ENCODED_BYTES_BY_PLANES[int(input_planes)]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"unsupported input_planes {input_planes!r}; expected one of {sorted(ENCODED_BYTES_BY_PLANES)}"
        ) from error


def planes_for_featureset(featureset: str | int) -> int:
    """Map a CLI featureset token ('nohistory20'/'history56'/20/56) to planes."""
    if isinstance(featureset, int):
        encoded_bytes_for_planes(featureset)  # validates
        return featureset
    key = str(featureset).strip().lower()
    if key in PLANE_COUNT_BY_FEATURESET:
        return PLANE_COUNT_BY_FEATURESET[key]
    raise ValueError(f"unknown featureset {featureset!r}; expected 'nohistory20' or 'history56'")


def featureset_for_planes(input_planes: int) -> str:
    encoded_bytes_for_planes(input_planes)  # validates
    return FEATURESET_NAMES[int(input_planes)]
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
# Record "reserved" field carries the RL start type (docs/rl-v3-design.md
# §5.1): 0 startpos, 1 opening, 2 sharp, 3 worse, 4 conversion, 5 endgame,
# 6 history, 7 phaseB. Values above this bound are a format error.
REPLAY_MAX_START_TYPE = 7
START_TYPE_NAMES = {
    0: "startpos",
    1: "opening",
    2: "sharp",
    3: "worse",
    4: "conversion",
    5: "endgame",
    6: "history",
    7: "phaseb",
}
START_TYPE_BY_NAME = {name: code for code, name in START_TYPE_NAMES.items()}

# Neural inference protocol (docs/inference-protocol.md).
# v2 requests carry input_planes/encoded_bytes in the header so one server can
# serve a 20-plane and a 56-plane model side by side; v1 frames (16-byte
# header, fixed 160- or 448-byte positions depending on the binary) are still
# accepted by the server for already-built legacy C++ binaries.
NEURAL_MAGIC = 0x314E4743  # little-endian bytes "CGN1"
NEURAL_VERSION = 2
NEURAL_VERSION_LEGACY = 1
SUPPORTED_NEURAL_VERSIONS = (NEURAL_VERSION_LEGACY, NEURAL_VERSION)
MAX_NEURAL_BATCH = 256
MAX_NEURAL_LEGAL_MOVES = 256
