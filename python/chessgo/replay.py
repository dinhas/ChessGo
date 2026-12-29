"""Compact fixed-size replay shards (format v3, docs/replay.md).

C++ writes shards during self-play; Python verifies, reads and samples them.
The structured NumPy dtype below mirrors the 820-byte record byte-for-byte.
"""

from __future__ import annotations

import json
import math
import os
import queue
import struct
import threading
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .constants import (
    ENCODED_BYTES,
    INVALID_POLICY_INDEX,
    MAX_POLICY_INDEX,
    REPLAY_HEADER_SIZE,
    REPLAY_MAGIC_INT,
    REPLAY_MAX_LEGAL_MOVES,
    REPLAY_MAX_START_TYPE,
    REPLAY_RECORD_SIZE,
    REPLAY_TOPK,
    REPLAY_VERSION,
)
from .encoding import unpack_planes_batch_float32

_HEADER_STRUCT = struct.Struct("<IHHHHIIIIQI")  # 40 bytes; 24 reserved bytes follow
assert _HEADER_STRUCT.size == 40

RECORD_DTYPE = np.dtype(
    {
        "names": [
            "planes",
            "policy_index",
            "policy_probability",
            "value",
            "ply",
            "flags",
            "game_id",
            "generation",
            "legal_move_count",
            "reserved",
            "legal_move_index",
            "crc32",
        ],
        "formats": [
            ("u1", (ENCODED_BYTES,)),
            ("<u2", (REPLAY_TOPK,)),
            ("<u2", (REPLAY_TOPK,)),
            "i1",
            "<u2",
            "u1",
            "<u4",
            "<u4",
            "<u2",
            "<u2",
            ("<u2", (REPLAY_MAX_LEGAL_MOVES,)),
            "<u4",
        ],
        # Offsets follow the plane bytes (160 in v3 — ADR-011).
        "offsets": [
            0,
            ENCODED_BYTES,
            ENCODED_BYTES + 64,
            ENCODED_BYTES + 128,
            ENCODED_BYTES + 129,
            ENCODED_BYTES + 131,
            ENCODED_BYTES + 132,
            ENCODED_BYTES + 136,
            ENCODED_BYTES + 140,
            ENCODED_BYTES + 142,
            ENCODED_BYTES + 144,
            REPLAY_RECORD_SIZE - 4,
        ],
        "itemsize": REPLAY_RECORD_SIZE,
        "align": False,
    }
)
assert RECORD_DTYPE.itemsize == REPLAY_RECORD_SIZE
_REPLAY_RECORD_CRC_OFFSET = REPLAY_RECORD_SIZE - 4
_REPLAY_RECORD_CRC_BYTES = _REPLAY_RECORD_CRC_OFFSET


class ReplayFormatError(ValueError):
    """Raised when a shard is malformed, truncated or fails a checksum."""


@dataclass
class ShardInfo:
    file: str = ""
    record_count: int = 0
    generation: int = 0
    worker_id: int = 0
    game_id: int = 0
    seed: int = 0
    crc32: int = 0
    version: int = REPLAY_VERSION
    header_size: int = REPLAY_HEADER_SIZE
    record_size: int = REPLAY_RECORD_SIZE
    size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _crc32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _validate_crc_field(value: int, name: str) -> int:
    value = int(value)
    if not 0 <= value <= 0xFFFFFFFF:
        raise ValueError(f"{name} must fit in uint32")
    return value


def _validate_legal_fields(legal_move_count: np.ndarray, legal_move_index: np.ndarray) -> None:
    """Validate legal-move fields: bounds, canonical indices, padding, uniqueness."""
    counts = np.asarray(legal_move_count, dtype=np.int64)
    indices = np.asarray(legal_move_index, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError("legal_move_count must be a 1-D array")
    if indices.shape != (counts.shape[0], REPLAY_MAX_LEGAL_MOVES):
        raise ValueError(
            f"legal_move_index must have shape ({counts.shape[0]}, {REPLAY_MAX_LEGAL_MOVES})"
        )
    if np.any((counts < 0) | (counts > REPLAY_MAX_LEGAL_MOVES)):
        raise ValueError(f"legal_move_count must be in 0..{REPLAY_MAX_LEGAL_MOVES}")
    if np.any((indices < 0) | (indices > INVALID_POLICY_INDEX)):
        raise ValueError("legal_move_index entries must fit in uint16")
    positions = np.arange(REPLAY_MAX_LEGAL_MOVES, dtype=np.int64)[None, :]
    active = positions < counts[:, None]
    active_values = indices[active]
    if np.any((active_values == INVALID_POLICY_INDEX) | (active_values > MAX_POLICY_INDEX)):
        raise ValueError("active legal move indices must be canonical policy indices (0..20479)")
    if np.any(indices[~active] != INVALID_POLICY_INDEX):
        raise ValueError("unused legal_move_index slots must be padded with 0xFFFF")
    padded = np.where(active, indices, INVALID_POLICY_INDEX)
    sorted_rows = np.sort(padded, axis=1)
    if sorted_rows.shape[1] > 1:
        duplicates = (sorted_rows[:, 1:] == sorted_rows[:, :-1]) & (
            sorted_rows[:, 1:] != INVALID_POLICY_INDEX
        )
        if np.any(duplicates):
            raise ValueError("legal_move_index contains duplicate moves in a record")


def _normalize_legal_fields(
    record_count: int,
    legal_move_count: np.ndarray,
    legal_move_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    raw_counts = np.asarray(legal_move_count)
    raw_indices = np.asarray(legal_move_index)
    if raw_counts.shape != (record_count,):
        raise ValueError(f"legal_move_count must have shape ({record_count},)")
    if raw_indices.shape != (record_count, REPLAY_MAX_LEGAL_MOVES):
        raise ValueError(
            f"legal_move_index must have shape ({record_count}, {REPLAY_MAX_LEGAL_MOVES})"
        )
    if raw_counts.dtype.kind not in "iu" or raw_indices.dtype.kind not in "iu":
        raise ValueError("legal_move_count and legal_move_index must contain integers")
    counts = raw_counts.astype(np.int64)
    indices = raw_indices.astype(np.int64)
    _validate_legal_fields(counts, indices)
    return counts.astype(np.uint16), indices.astype(np.uint16)


def _validate_replay_records(records: np.ndarray) -> None:
    # reserved carries the RL start type 0..7 (docs/rl-v3-design.md §5.1);
    # older shards wrote 0 (startpos), which remains valid.
    if records.size and int(np.max(records["reserved"])) > REPLAY_MAX_START_TYPE:
        raise ReplayFormatError("replay record reserved (start type) field exceeds 7")
    _validate_legal_fields(records["legal_move_count"], records["legal_move_index"])


def parse_header(data: bytes) -> ShardInfo:
    if len(data) < REPLAY_HEADER_SIZE:
        raise ReplayFormatError("truncated replay shard header")
    (
        magic,
        version,
        header_size,
        record_size,
        _flags,
        record_count,
        generation,
        worker_id,
        game_id,
        seed,
        crc32,
    ) = _HEADER_STRUCT.unpack_from(data, 0)
    if magic != REPLAY_MAGIC_INT:
        raise ReplayFormatError("bad replay shard magic")
    if version != REPLAY_VERSION:
        raise ReplayFormatError(f"unsupported replay shard version {version}")
    if header_size != REPLAY_HEADER_SIZE:
        raise ReplayFormatError(f"unexpected replay header size {header_size}")
    if record_size != REPLAY_RECORD_SIZE:
        raise ReplayFormatError(f"unexpected replay record size {record_size}")
    if _flags != 0 or any(data[40:REPLAY_HEADER_SIZE]):
        raise ReplayFormatError("non-zero reserved replay shard header field")
    return ShardInfo(
        record_count=record_count,
        generation=generation,
        worker_id=worker_id,
        game_id=game_id,
        seed=seed,
        crc32=crc32,
        version=version,
        header_size=header_size,
        record_size=record_size,
        size_bytes=REPLAY_HEADER_SIZE + record_count * REPLAY_RECORD_SIZE,
    )


def read_replay_shard(
    path: str | os.PathLike[str],
    *,
    verify_records: bool = True,
    mmap: bool = False,
) -> tuple[ShardInfo, np.ndarray]:
    """Read and verify one shard, returning (header info, structured records array).

    When ``mmap=True`` the payload is exposed as a read-only ``np.memmap``
    (avoiding a full-file RAM copy). Header size/magic/version/layout and
    exact file length are always checked; CRC32 checks run when
    ``verify_records=True``.
    """
    shard_path = Path(path)
    if mmap:
        with shard_path.open("rb") as handle:
            header_bytes = handle.read(REPLAY_HEADER_SIZE)
        info = parse_header(header_bytes)
        info.file = shard_path.name
        size = shard_path.stat().st_size
        expected_size = REPLAY_HEADER_SIZE + info.record_count * REPLAY_RECORD_SIZE
        if size < expected_size:
            raise ReplayFormatError(f"truncated replay shard payload: {shard_path}")
        if size > expected_size:
            raise ReplayFormatError(f"unexpected trailing bytes in replay shard: {shard_path}")
        info.size_bytes = size
        if info.record_count == 0:
            if info.crc32 != 0:
                raise ReplayFormatError(f"replay shard checksum mismatch: {shard_path}")
            return info, np.empty(0, dtype=RECORD_DTYPE)
        records = np.memmap(
            shard_path,
            dtype=RECORD_DTYPE,
            mode="r",
            offset=REPLAY_HEADER_SIZE,
            shape=(info.record_count,),
        )
        if verify_records:
            raw_bytes = records.view(np.uint8).reshape(info.record_count, REPLAY_RECORD_SIZE)
            actual_crc = _crc32(memoryview(raw_bytes))
            if actual_crc != info.crc32:
                raise ReplayFormatError(f"replay shard checksum mismatch: {shard_path}")
            for index in range(info.record_count):
                row = raw_bytes[index]
                stored = int(records["crc32"][index])
                if _crc32(memoryview(row[:_REPLAY_RECORD_CRC_BYTES])) != stored:
                    raise ReplayFormatError(
                        f"replay record checksum mismatch in {shard_path} at index {index}"
                    )
            try:
                _validate_replay_records(records)
            except ValueError as error:
                raise ReplayFormatError(f"invalid replay record metadata in {shard_path}: {error}") from error
        return info, records

    data = shard_path.read_bytes()
    info = parse_header(data)
    info.file = shard_path.name
    expected_size = REPLAY_HEADER_SIZE + info.record_count * REPLAY_RECORD_SIZE
    if len(data) < expected_size:
        raise ReplayFormatError(f"truncated replay shard payload: {shard_path}")
    if len(data) > expected_size:
        raise ReplayFormatError(f"unexpected trailing bytes in replay shard: {shard_path}")
    payload = memoryview(data)[REPLAY_HEADER_SIZE:expected_size]
    actual_crc = _crc32(payload)
    if actual_crc != info.crc32:
        raise ReplayFormatError(f"replay shard checksum mismatch: {shard_path}")
    info.size_bytes = len(data)
    if verify_records:
        for index in range(info.record_count):
            start = index * REPLAY_RECORD_SIZE
            row = payload[start : start + REPLAY_RECORD_SIZE]
            stored = struct.unpack_from("<I", row, _REPLAY_RECORD_CRC_OFFSET)[0]
            if _crc32(row[:_REPLAY_RECORD_CRC_BYTES]) != stored:
                raise ReplayFormatError(f"replay record checksum mismatch in {shard_path} at index {index}")
    records = np.frombuffer(payload, dtype=RECORD_DTYPE, count=info.record_count)
    try:
        _validate_replay_records(records)
    except ValueError as error:
        raise ReplayFormatError(f"invalid replay record metadata in {shard_path}: {error}") from error
    return info, records


def read_replay_header(path: str | os.PathLike[str]) -> ShardInfo:
    """Read only the 64-byte header (and verify declared size on disk)."""
    shard_path = Path(path)
    with shard_path.open("rb") as handle:
        data = handle.read(REPLAY_HEADER_SIZE)
    info = parse_header(data)
    info.file = shard_path.name
    size = shard_path.stat().st_size
    expected_size = REPLAY_HEADER_SIZE + info.record_count * REPLAY_RECORD_SIZE
    if size < expected_size:
        raise ReplayFormatError(f"truncated replay shard payload: {shard_path}")
    info.size_bytes = size
    return info


def write_replay_shard(
    path: str | os.PathLike[str],
    *,
    planes: np.ndarray,
    policy_index: np.ndarray,
    policy_probability: np.ndarray,
    legal_move_count: np.ndarray,
    legal_move_index: np.ndarray,
    values: np.ndarray,
    plies: np.ndarray | None = None,
    flags: np.ndarray | None = None,
    game_ids: np.ndarray | None = None,
    generations: np.ndarray | None = None,
    generation: int = 0,
    worker_id: int = 0,
    game_id: int = 0,
    seed: int = 0,
    reserved: int | np.ndarray | None = None,
) -> ShardInfo:
    """Write a v3 shard in the same byte layout as C++ (atomic via temp + replace).

    ``reserved`` is the RL start type stored per record (§5.1): a scalar
    broadcast to all records or a per-record array; values must be in
    0..7. Default 0 (startpos), preserving every existing caller.
    """
    planes_arr = np.ascontiguousarray(planes, dtype=np.uint8)
    if planes_arr.ndim != 2 or planes_arr.shape[1] != ENCODED_BYTES:
        raise ValueError(f"planes must have shape (N, {ENCODED_BYTES}), got {planes_arr.shape}")
    count = planes_arr.shape[0]
    policy_index_arr = np.ascontiguousarray(policy_index, dtype=np.uint16)
    policy_prob_arr = np.ascontiguousarray(policy_probability, dtype=np.uint16)
    if policy_index_arr.shape != (count, REPLAY_TOPK) or policy_prob_arr.shape != (count, REPLAY_TOPK):
        raise ValueError(f"policy arrays must have shape ({count}, {REPLAY_TOPK})")
    legal_count_arr, legal_index_arr = _normalize_legal_fields(count, legal_move_count, legal_move_index)
    values_arr = np.ascontiguousarray(values, dtype=np.int8)
    if values_arr.shape != (count,):
        raise ValueError(f"values must have shape ({count},)")
    if np.any((values_arr < -1) | (values_arr > 1)):
        raise ValueError("values must be -1, 0 or +1")

    if np.any((policy_index_arr != INVALID_POLICY_INDEX) & (policy_index_arr > MAX_POLICY_INDEX)):
        raise ValueError("policy index out of range (valid promotion classes are 0..4)")
    invalid_mask = policy_index_arr == INVALID_POLICY_INDEX
    if np.any(policy_prob_arr[invalid_mask] != 0):
        raise ValueError("padding policy entries must have zero probability")
    if count:
        sorted_policy = np.sort(policy_index_arr, axis=1)
        duplicate_valid = (sorted_policy[:, 1:] == sorted_policy[:, :-1]) & (
            sorted_policy[:, 1:] != INVALID_POLICY_INDEX
        )
        if np.any(duplicate_valid):
            raise ValueError("duplicate policy index in a target record")

    records = np.zeros(count, dtype=RECORD_DTYPE)
    if count:
        records["planes"] = planes_arr
        records["policy_index"] = policy_index_arr
        records["policy_probability"] = policy_prob_arr
        records["value"] = values_arr
        records["ply"] = (
            np.arange(count, dtype=np.uint16) if plies is None else np.asarray(plies, dtype=np.uint16)
        )
        records["flags"] = np.zeros(count, dtype=np.uint8) if flags is None else np.asarray(flags, dtype=np.uint8)
        records["game_id"] = (
            np.full(count, game_id, dtype=np.uint32)
            if game_ids is None
            else np.asarray(game_ids, dtype=np.uint32)
        )
        records["generation"] = (
            np.full(count, generation, dtype=np.uint32)
            if generations is None
            else np.asarray(generations, dtype=np.uint32)
        )
        records["legal_move_count"] = legal_count_arr
        records["legal_move_index"] = legal_index_arr
        if reserved is None:
            records["reserved"] = 0
        elif np.ndim(reserved) == 0:
            reserved_value = int(reserved)  # type: ignore[arg-type]
            if not 0 <= reserved_value <= REPLAY_MAX_START_TYPE:
                raise ValueError(f"reserved start type must be in 0..{REPLAY_MAX_START_TYPE}")
            records["reserved"] = reserved_value
        else:
            reserved_arr = np.asarray(reserved, dtype=np.int64)
            if reserved_arr.shape != (count,):
                raise ValueError(f"reserved must have shape ({count},)")
            if count and (int(reserved_arr.min()) < 0 or int(reserved_arr.max()) > REPLAY_MAX_START_TYPE):
                raise ValueError(f"reserved start types must be in 0..{REPLAY_MAX_START_TYPE}")
            records["reserved"] = reserved_arr.astype(np.uint16)
        for name, expected in (
            ("ply", count),
            ("flags", count),
            ("game_id", count),
            ("generation", count),
            ("legal_move_count", count),
        ):
            if records[name].shape != (expected,):
                raise ValueError(f"{name} must have shape ({expected},)")

        raw = records.view(np.uint8).reshape(count, REPLAY_RECORD_SIZE)
        for index in range(count):
            records["crc32"][index] = _crc32(raw[index, :_REPLAY_RECORD_CRC_BYTES])

    payload = records.tobytes()
    crc = _crc32(payload)
    header = _HEADER_STRUCT.pack(
        REPLAY_MAGIC_INT,
        REPLAY_VERSION,
        REPLAY_HEADER_SIZE,
        REPLAY_RECORD_SIZE,
        0,
        count,
        _validate_crc_field(generation, "generation"),
        _validate_crc_field(worker_id, "worker_id"),
        _validate_crc_field(game_id, "game_id"),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        crc,
    )
    header += b"\x00" * (REPLAY_HEADER_SIZE - len(header))

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(header)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return ShardInfo(
        file=target.name,
        record_count=count,
        generation=int(generation),
        worker_id=int(worker_id),
        game_id=int(game_id),
        seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
        crc32=crc,
        size_bytes=len(header) + len(payload),
    )


def root_q_sidecar_path(shard_path: str | os.PathLike[str]) -> Path:
    """Path of the float16 root_q sidecar for a shard (``<shard>.cgr.q``)."""
    return Path(f"{shard_path}.q")


def load_root_q_sidecar(shard_path: str | os.PathLike[str], record_count: int) -> np.ndarray | None:
    """Load the per-record float16 root_q sidecar written by chessgo-selfplay.

    The 820-byte replay-v3 record stays frozen, so the search root mean value
    (side-to-move perspective in [-1, 1]) travels in this sidecar: one
    little-endian float16 per record in record order. Returns None when no
    sidecar exists (legacy SL shards); callers then emit NaN root_q so the
    trainer falls back to the outcome-only value target. A present sidecar
    whose byte length disagrees with the shard is corruption and fails loudly.
    """
    sidecar = root_q_sidecar_path(shard_path)
    if not sidecar.is_file():
        return None
    expected_records = int(record_count)
    expected_bytes = expected_records * 2
    actual_bytes = sidecar.stat().st_size
    if actual_bytes != expected_bytes:
        raise ReplayFormatError(
            f"root_q sidecar {sidecar} has {actual_bytes} bytes, expected {expected_bytes} "
            f"for {expected_records} records"
        )
    values = np.fromfile(sidecar, dtype="<f2")
    if values.size != expected_records:
        raise ReplayFormatError(
            f"root_q sidecar {sidecar} has {values.size} values, shard has {expected_records} records"
        )
    return values.astype(np.float32)


def load_sidecar_entries(replay_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load and cross-check `*.cgr.json` sidecars written by C++ self-play."""
    directory = Path(replay_dir)
    entries: list[dict[str, Any]] = []
    for sidecar_path in sorted(directory.glob("*.cgr.json")):
        try:
            entry = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ReplayFormatError(f"cannot read replay sidecar {sidecar_path}: {error}") from error
        file_name = entry.get("file")
        if not isinstance(file_name, str) or not file_name:
            raise ReplayFormatError(f"sidecar missing file field: {sidecar_path}")
        shard_path = directory / file_name
        if not shard_path.is_file():
            raise ReplayFormatError(f"sidecar references missing shard {shard_path}")
        header = read_replay_header(shard_path)
        if int(entry.get("records", -1)) != header.record_count:
            raise ReplayFormatError(f"sidecar record count mismatch for {shard_path}")
        if int(entry.get("crc32", -1)) != header.crc32:
            raise ReplayFormatError(f"sidecar crc32 mismatch for {shard_path}")
        entry = dict(entry)
        entry["size_bytes"] = header.size_bytes
        entry["sidecar"] = sidecar_path.name
        entries.append(entry)
    entries.sort(key=lambda item: (int(item.get("generation", 0)), int(item.get("worker", 0)), int(item.get("game", 0))))
    return entries


def collect_shard_files(paths: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """Expand files/directories into a sorted list of `.cgr` shard paths."""
    result: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            result.extend(sorted(path.glob("*.cgr")))
        elif path.is_file():
            result.append(path)
        else:
            raise FileNotFoundError(path)
    return result


class ReplayBuffer:
    """In-memory window over verified replay shards for recency-mixture sampling.

    Each batch mixes positions from the most recent ``recent_generations``
    generations (``recent_fraction`` of the batch) with positions sampled from
    older replay. Sampling is without replacement within each pool where the
    requested count fits, falling back to multiple passes when a pool is tiny.
    """

    def __init__(
        self,
        max_positions: int | None = None,
        *,
        recent_fraction: float = 0.6,
        recent_generations: int = 4,
        mmap: bool = False,
    ) -> None:
        if not 0.0 <= float(recent_fraction) <= 1.0:
            raise ValueError("recent_fraction must be in [0, 1]")
        if int(recent_generations) < 1:
            raise ValueError("recent_generations must be >= 1")
        self.max_positions = max_positions
        self.recent_fraction = float(recent_fraction)
        self.recent_generations = int(recent_generations)
        self.mmap = bool(mmap)
        # (path, info, records, root_q float32 array or None when no sidecar)
        self._shards: list[tuple[Path, ShardInfo, np.ndarray, np.ndarray | None]] = []
        self._paths: set[Path] = set()

    @staticmethod
    def _close_mmap(records: np.ndarray) -> None:
        mm = getattr(records, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

    def clear(self) -> None:
        for _, _, records, _ in self._shards:
            self._close_mmap(records)
        self._shards.clear()
        self._paths.clear()

    def add_shard_file(
        self,
        path: str | os.PathLike[str],
        *,
        verify_records: bool = False,
        mmap: bool | None = None,
    ) -> ShardInfo:
        resolved = Path(path).resolve()
        if resolved in self._paths:
            existing = next(info for p, info, _, _ in self._shards if p == resolved)
            return existing
        use_mmap = self.mmap if mmap is None else bool(mmap)
        info, records = read_replay_shard(resolved, verify_records=verify_records, mmap=use_mmap)
        info.file = resolved.name
        root_q = load_root_q_sidecar(resolved, info.record_count)
        self._shards.append((resolved, info, records, root_q))
        self._paths.add(resolved)
        self._trim()
        return info

    def add_directory(self, directory: str | os.PathLike[str], *, verify_records: bool = False) -> int:
        added = 0
        for shard_path in sorted(Path(directory).glob("*.cgr")):
            resolved = shard_path.resolve()
            if resolved in self._paths:
                continue
            self.add_shard_file(resolved, verify_records=verify_records)
            added += 1
        return added

    def add_files(self, paths: Iterable[str | os.PathLike[str]], *, verify_records: bool = False) -> int:
        added = 0
        for path in paths:
            resolved = Path(path).resolve()
            if resolved in self._paths:
                continue
            self.add_shard_file(resolved, verify_records=verify_records)
            added += 1
        return added

    def _trim(self) -> None:
        if self.max_positions is None or self.max_positions < 0:
            return
        total = sum(info.record_count for _, info, _, _ in self._shards)
        while len(self._shards) > 1 and total > self.max_positions:
            removed_path, info, records, _ = self._shards.pop(0)
            self._close_mmap(records)
            self._paths.discard(removed_path)
            total -= info.record_count

    @property
    def total_positions(self) -> int:
        return sum(info.record_count for _, info, _, _ in self._shards)

    @property
    def shard_infos(self) -> list[ShardInfo]:
        return [info for _, info, _, _ in self._shards]

    @property
    def shard_paths(self) -> list[Path]:
        return [path for path, _, _, _ in self._shards]

    def stats(self) -> dict[str, Any]:
        infos = self.shard_infos
        generations = sorted({info.generation for info in infos})
        # Adjudicated fraction over the loaded window (records are already
        # in memory; this is a cheap vectorised scan when called).
        adjudicated_positions = 0
        for _, _, records, _ in self._shards:
            if records.size:
                adjudicated_positions += int(np.count_nonzero((records["flags"] & 2) != 0))
        total = self.total_positions
        root_q_positions = sum(
            int(root_q.size) for *_, root_q in self._shards if root_q is not None
        )
        return {
            "shards": len(infos),
            "positions": total,
            "rootQPositions": root_q_positions,
            "generations": generations,
            "generationMin": generations[0] if generations else None,
            "generationMax": generations[-1] if generations else None,
            "adjudicatedPositions": adjudicated_positions,
            "adjudicatedFraction": round(adjudicated_positions / total, 6) if total else 0.0,
        }

    def _sampling_pools(self) -> tuple[np.ndarray, np.ndarray]:
        """Return flattened global indices for (recent, older) positions."""
        if not self._shards:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        counts = np.asarray([info.record_count for _, info, _, _ in self._shards], dtype=np.int64)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        max_generation = max(info.generation for _, info, _, _ in self._shards)
        min_recent = max_generation - self.recent_generations + 1
        recent_parts: list[np.ndarray] = []
        older_parts: list[np.ndarray] = []
        for (_, info, _, _), start, count in zip(self._shards, starts, counts):
            if count <= 0:
                continue
            pool = np.arange(int(start), int(start + count), dtype=np.int64)
            if info.generation >= min_recent:
                recent_parts.append(pool)
            else:
                older_parts.append(pool)
        recent = np.concatenate(recent_parts) if recent_parts else np.empty(0, dtype=np.int64)
        older = np.concatenate(older_parts) if older_parts else np.empty(0, dtype=np.int64)
        return recent, older

    @staticmethod
    def _sample_pool(pool_size: int, count: int, rng: np.random.Generator) -> np.ndarray:
        if count <= 0 or pool_size <= 0:
            return np.empty(0, dtype=np.int64)
        chunks: list[np.ndarray] = []
        remaining = count
        while remaining > 0:
            take = min(remaining, pool_size)
            chunks.append(rng.choice(pool_size, size=take, replace=False))
            remaining -= take
        return np.concatenate(chunks).astype(np.int64, copy=False)

    def sample_batch(self, batch_size: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Sample a recency-mixture batch plus replay metadata for the trainer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._shards:
            raise ValueError("replay buffer is empty")
        total = self.total_positions
        if total <= 0:
            raise ValueError("replay buffer contains no positions")
        if rng is None:
            rng = np.random.default_rng()

        recent, older = self._sampling_pools()
        if self.recent_fraction <= 0.0:
            selected = older[self._sample_pool(int(older.size), batch_size, rng)]
        elif self.recent_fraction >= 1.0:
            selected = recent[self._sample_pool(int(recent.size), batch_size, rng)]
        elif recent.size and older.size:
            recent_target = int(math.floor(batch_size * self.recent_fraction + 0.5))
            recent_target = max(0, min(batch_size, recent_target))
            recent_count = min(recent_target, int(recent.size))
            older_count = batch_size - recent_count
            if older_count > int(older.size):
                shift = older_count - int(older.size)
                extra_recent = min(shift, int(recent.size) - recent_count)
                recent_count += extra_recent
                older_count -= extra_recent
            recent_pick = recent[self._sample_pool(int(recent.size), recent_count, rng)]
            older_pick = older[self._sample_pool(int(older.size), older_count, rng)]
            selected = np.concatenate((recent_pick, older_pick))
        elif recent.size:
            selected = recent[self._sample_pool(int(recent.size), batch_size, rng)]
        else:
            selected = older[self._sample_pool(int(older.size), batch_size, rng)]

        counts = np.asarray([info.record_count for _, info, _, _ in self._shards], dtype=np.int64)
        cumulative = np.cumsum(counts)
        shard_indices = np.searchsorted(cumulative, selected, side="right")
        offsets = np.concatenate(([0], cumulative[:-1]))
        local_indices = selected - offsets[shard_indices]

        batch = np.empty(batch_size, dtype=RECORD_DTYPE)
        # NaN where a shard has no root_q sidecar: the trainer's Q-blend then
        # falls back to the outcome-only target for those rows (and batches
        # without root_q at all keep the exact legacy loss).
        root_q = np.full(batch_size, np.nan, dtype=np.float32)
        for shard_index in np.unique(shard_indices):
            mask = shard_indices == shard_index
            shard = self._shards[int(shard_index)]
            batch[mask] = shard[2][local_indices[mask]]
            if shard[3] is not None:
                root_q[mask] = shard[3][local_indices[mask]]

        probabilities = batch["policy_probability"].astype(np.float32) * np.float32(1.0 / 65535.0)
        return {
            "planes": unpack_planes_batch_float32(batch["planes"]),
            "root_q": root_q,
            "policy_index": batch["policy_index"].astype(np.int64),
            "policy_probability": probabilities,
            "legal_move_count": batch["legal_move_count"].astype(np.int64),
            "legal_move_index": batch["legal_move_index"].astype(np.int64),
            "value": batch["value"].astype(np.int64),
            "flags": batch["flags"].astype(np.int64),
            "generation": batch["generation"].astype(np.int64),
            "game_id": batch["game_id"].astype(np.int64),
            "ply": batch["ply"].astype(np.int64),
        }


def _rank_span(length: int, rank: int, world_size: int) -> tuple[int, int]:
    """Balanced ``[start, end)`` slice of one global batch owned by ``rank``.

    Shard sizes differ by at most one sample; a rank can own an empty slice
    only when the global batch is smaller than the world size.
    """
    length = max(0, int(length))
    world_size = max(1, int(world_size))
    base, remainder = divmod(length, world_size)
    start = int(rank) * base + min(int(rank), remainder)
    size = base + (1 if int(rank) < remainder else 0)
    return start, start + size


def load_dataset_manifest(dataset_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Load optional ``dataset_manifest.json`` written by ``chessgo-slimport``."""
    root = Path(dataset_dir)
    manifest_path = root / "dataset_manifest.json"
    if not manifest_path.is_file():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


class SLDataset:
    """Fast epoch-oriented reader over replay-v3 ``.cgr`` shards for CPU/GPU SL.

    Uses a single permutation per epoch (instead of per-batch ``rng.choice``),
    supports read-only ``mmap`` (low RAM) or packed ``preload`` (fastest
    in-memory slicing), unpacks bit-planes via the float32 LUT, and optionally
    prefetches batches on a background thread.
    """

    def __init__(
        self,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        *,
        mmap: bool = True,
        preload: bool = False,
        verify_records: bool = False,
    ) -> None:
        if isinstance(paths, (str, os.PathLike)):
            shard_paths = collect_shard_files([paths])
        else:
            shard_paths = collect_shard_files(paths)
        self.shard_paths = [Path(p).resolve() for p in shard_paths]
        self.mmap = bool(mmap)
        self.preload = bool(preload)
        self.shard_infos: list[ShardInfo] = []
        self._shards: list[np.ndarray] = []
        self._cumulative = np.empty(0, dtype=np.int64)
        self._offsets = np.empty(0, dtype=np.int64)
        self.total_positions = 0

        # Preloaded compact arrays (used when preload=True).
        self._planes: np.ndarray | None = None
        self._policy_index: np.ndarray | None = None
        self._policy_prob: np.ndarray | None = None
        self._legal_count: np.ndarray | None = None
        self._legal_index: np.ndarray | None = None
        self._value: np.ndarray | None = None
        self._flags: np.ndarray | None = None

        counts: list[int] = []
        for path in self.shard_paths:
            info, records = read_replay_shard(
                path,
                verify_records=verify_records,
                mmap=(self.mmap and not self.preload),
            )
            self.shard_infos.append(info)
            if info.record_count > 0:
                self._shards.append(records)
                counts.append(info.record_count)
                self.total_positions += info.record_count

        if counts:
            counts_arr = np.asarray(counts, dtype=np.int64)
            self._cumulative = np.cumsum(counts_arr)
            self._offsets = np.concatenate(([0], self._cumulative[:-1]))

        if self.preload and self.total_positions > 0:
            self._planes = np.concatenate([s["planes"] for s in self._shards], axis=0)
            self._policy_index = np.concatenate([s["policy_index"] for s in self._shards], axis=0)
            self._policy_prob = np.concatenate([s["policy_probability"] for s in self._shards], axis=0)
            self._legal_count = np.concatenate([s["legal_move_count"] for s in self._shards], axis=0)
            self._legal_index = np.concatenate([s["legal_move_index"] for s in self._shards], axis=0)
            self._value = np.concatenate([s["value"] for s in self._shards], axis=0)
            self._flags = np.concatenate([s["flags"] for s in self._shards], axis=0)
            self.close()

    def close(self) -> None:
        """Close any underlying memmap handles (important on Windows)."""
        for arr in self._shards:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._shards.clear()

    def __enter__(self) -> "SLDataset":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self.total_positions

    def slice_batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        if self.preload and self._planes is not None:
            assert (
                self._policy_index is not None
                and self._policy_prob is not None
                and self._legal_count is not None
                and self._legal_index is not None
                and self._value is not None
                and self._flags is not None
            )
            packed = self._planes[indices]
            policy_prob = self._policy_prob[indices].astype(np.float32) * np.float32(1.0 / 65535.0)
            return {
                "planes": unpack_planes_batch_float32(packed),
                "policy_index": self._policy_index[indices].astype(np.int64, copy=False),
                "policy_probability": policy_prob,
                "legal_move_count": self._legal_count[indices].astype(np.int64, copy=False),
                "legal_move_index": self._legal_index[indices].astype(np.int64, copy=False),
                "value": self._value[indices].astype(np.int64, copy=False),
                "flags": self._flags[indices].astype(np.int64, copy=False),
            }

        count = int(indices.shape[0])
        batch = np.empty(count, dtype=RECORD_DTYPE)
        if len(self._shards) == 1:
            batch[:] = self._shards[0][indices]
        else:
            shard_indices = np.searchsorted(self._cumulative, indices, side="right")
            local_indices = indices - self._offsets[shard_indices]
            for shard_idx in np.unique(shard_indices):
                mask = shard_indices == shard_idx
                batch[mask] = self._shards[int(shard_idx)][local_indices[mask]]
        policy_prob = batch["policy_probability"].astype(np.float32) * np.float32(1.0 / 65535.0)
        return {
            "planes": unpack_planes_batch_float32(batch["planes"]),
            "policy_index": batch["policy_index"].astype(np.int64),
            "policy_probability": policy_prob,
            "legal_move_count": batch["legal_move_count"].astype(np.int64),
            "legal_move_index": batch["legal_move_index"].astype(np.int64),
            "value": batch["value"].astype(np.int64),
            "flags": batch["flags"].astype(np.int64),
        }

    def make_epoch_order(self, *, shuffle: bool, perm_seed: int) -> np.ndarray:
        if shuffle:
            return np.random.default_rng(int(perm_seed)).permutation(self.total_positions)
        return np.arange(self.total_positions, dtype=np.int64)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        perm_seed: int = 0,
        start_cursor: int = 0,
        prefetch: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Yield ``(next_cursor, batch)`` for one epoch.

        ``next_cursor`` is the exact sample offset after the batch so training
        can save and deterministically resume mid-epoch.

        With ``world_size > 1`` each rank yields only its balanced slice of
        every *global* batch (``batch_size`` is the global batch), while
        ``next_cursor`` stays the global sample offset — so the sequence of
        global batches, and therefore resume semantics, is identical to the
        single-process run. A rank whose slice is empty (global batch smaller
        than the world size) still yields an empty batch so steps stay aligned.
        """
        batch_size = int(batch_size)
        rank = int(rank)
        world_size = int(world_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError(f"invalid rank/world_size for sharding: rank={rank} world_size={world_size}")
        n = self.total_positions
        if n <= 0 or start_cursor >= n:
            return

        order = self.make_epoch_order(shuffle=shuffle, perm_seed=perm_seed)
        slices: list[tuple[int, np.ndarray]] = []
        cursor = max(0, int(start_cursor))
        while cursor < n:
            end = cursor + batch_size
            if end > n and drop_last:
                break
            end = min(end, n)
            lo, hi = _rank_span(end - cursor, rank, world_size)
            slices.append((end, order[cursor + lo : cursor + hi]))
            cursor = end

        if prefetch <= 0 or len(slices) <= 1:
            for next_cursor, idx in slices:
                yield next_cursor, self.slice_batch(idx)
            return

        buf: queue.Queue[tuple[int, dict[str, np.ndarray]] | BaseException | None] = queue.Queue(
            maxsize=max(1, int(prefetch))
        )
        stop_event = threading.Event()

        def producer() -> None:
            try:
                for next_cursor, idx in slices:
                    if stop_event.is_set():
                        return
                    item = (next_cursor, self.slice_batch(idx))
                    while not stop_event.is_set():
                        try:
                            buf.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # pragma: no cover - surfaced to consumer
                buf.put(exc)
            finally:
                while not stop_event.is_set():
                    try:
                        buf.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=producer, name="chessgo-sl-prefetch", daemon=True)
        worker.start()
        try:
            while True:
                item = buf.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            worker.join(timeout=2.0)


def make_synthetic_shard(
    path: str | os.PathLike[str],
    count: int,
    *,
    seed: int = 0,
    generation: int = 0,
    game_id: int = 0,
    flags: np.ndarray | None = None,
    reserved: int | np.ndarray | None = None,
) -> ShardInfo:
    """Create a small deterministic random shard for tests and smoke dry-runs."""
    rng = np.random.default_rng(seed)
    planes = rng.integers(0, 256, size=(count, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((count, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_probability = np.zeros((count, REPLAY_TOPK), dtype=np.uint16)
    legal_move_count = np.zeros(count, dtype=np.uint16)
    legal_move_index = np.full((count, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.uint16)
    for row in range(count):
        width = int(rng.integers(1, 5))
        legal_total = int(rng.integers(width, width + 5))
        legal_choices = rng.choice(MAX_POLICY_INDEX + 1, size=legal_total, replace=False).astype(np.uint16)
        legal_move_count[row] = legal_total
        legal_move_index[row, :legal_total] = legal_choices
        policy_index[row, :width] = legal_choices[:width]
        probabilities = rng.integers(1, 1000, size=width).astype(np.int64)
        probabilities = (probabilities * 65535 // probabilities.sum()).astype(np.uint16)
        policy_probability[row, :width] = probabilities
    values = rng.integers(-1, 2, size=count, dtype=np.int8)
    return write_replay_shard(
        path,
        planes=planes,
        policy_index=policy_index,
        policy_probability=policy_probability,
        legal_move_count=legal_move_count,
        legal_move_index=legal_move_index,
        values=values,
        flags=flags,
        generation=generation,
        game_id=game_id,
        seed=seed,
        reserved=reserved,
    )
