"""Helpers for the 20-plane (no-history, ADR-011) encoding and canonical policy indices.

The C++ side is authoritative for encoding positions; these helpers decode
bit-packed records for training, tests and diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import ENCODED_BYTES, INPUT_PLANES, PLANE_BYTES, POLICY_BASE_LOGITS


def pack_planes(planes: np.ndarray) -> bytes:
    """Pack a (20, 8, 8) 0/1 array (plane, rank, file) into 160 plane-major bytes.

    Bit order matches docs/encoding.md: square index = rank * 8 + file, plane 0
    starts at byte 0, and within each plane rank r occupies bytes r*8..r*8+7 with
    LSB = file a.
    """
    arr = np.asarray(planes)
    if arr.shape != (INPUT_PLANES, 8, 8):
        raise ValueError(f"expected planes shape {(INPUT_PLANES, 8, 8)}, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = (arr != 0).astype(np.uint8)
    packed = np.packbits(arr, axis=2, bitorder="little")  # (20, 8, 1)
    return packed.reshape(ENCODED_BYTES).tobytes()


def unpack_planes(raw: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Unpack 160 encoded bytes into a (20, 8, 8) uint8 array (1 = occupied/flag)."""
    if isinstance(raw, np.ndarray):
        buf = np.ascontiguousarray(raw, dtype=np.uint8).reshape(INPUT_PLANES, PLANE_BYTES)
    else:
        if len(raw) != ENCODED_BYTES:
            raise ValueError(f"expected {ENCODED_BYTES} bytes, got {len(raw)}")
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(INPUT_PLANES, PLANE_BYTES)
    return np.unpackbits(buf, axis=1, bitorder="little").reshape(INPUT_PLANES, 8, 8)


_UNPACK_LUT_F32 = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
).astype(np.float32)


def unpack_planes_batch(raw: np.ndarray) -> np.ndarray:
    """Unpack (B, 160) uint8 bytes into (B, 20, 8, 8) uint8 planes."""
    arr = np.asarray(raw, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != ENCODED_BYTES:
        raise ValueError(f"expected shape (B, {ENCODED_BYTES}), got {arr.shape}")
    b = arr.shape[0]
    return np.unpackbits(arr.reshape(b, INPUT_PLANES, PLANE_BYTES), axis=2, bitorder="little").reshape(
        b, INPUT_PLANES, 8, 8
    )


def unpack_planes_batch_float32(raw: np.ndarray) -> np.ndarray:
    """Fast LUT unpack of (B, 160) uint8 bytes directly into (B, 20, 8, 8) float32."""
    arr = np.asarray(raw, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != ENCODED_BYTES:
        raise ValueError(f"expected shape (B, {ENCODED_BYTES}), got {arr.shape}")
    b = arr.shape[0]
    return _UNPACK_LUT_F32[arr].reshape(b, INPUT_PLANES, 8, 8)


@dataclass(frozen=True)
class PolicyIndexParts:
    from_square: int  # oriented square 0..63
    to_square: int  # oriented square 0..63
    promo_class: int  # 0 = none, 1 = queen, 2 = rook, 3 = bishop, 4 = knight
    base_index: int  # from_square * 64 + to_square, 0..4095

    @property
    def action_index(self) -> int:
        """Index in the flattened (promo_class, base_index) action space."""
        return self.promo_class * POLICY_BASE_LOGITS + self.base_index


def decode_policy_index(index: int) -> PolicyIndexParts:
    if not isinstance(index, (int, np.integer)):
        raise TypeError("policy index must be an integer")
    index = int(index)
    if index < 0 or index > 0xFFFF or index == 0xFFFF:
        raise ValueError(f"invalid policy index {index}")
    to_square = index & 63
    from_square = (index >> 6) & 63
    promo_class = (index >> 12) & 7
    if promo_class > 4:
        raise ValueError(f"invalid promotion class {promo_class} in policy index {index}")
    return PolicyIndexParts(from_square, to_square, promo_class, (from_square << 6) | to_square)


def encode_policy_index(from_square: int, to_square: int, promo_class: int = 0) -> int:
    if not (0 <= from_square < 64 and 0 <= to_square < 64):
        raise ValueError("squares must be in 0..63")
    if not (0 <= promo_class <= 4):
        raise ValueError("promotion class must be in 0..4")
    return (promo_class << 12) | (from_square << 6) | to_square


def square_from_rank_file(rank: int, file: int) -> int:
    """0-based rank/file -> square index (a1 = 0)."""
    return rank * 8 + file
