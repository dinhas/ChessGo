"""Compact fixed-size replay shards (format v1, docs/replay.md).

C++ writes shards during self-play; Python verifies, reads and samples them.
The structured NumPy dtype below mirrors the 592-byte record byte-for-byte.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .constants import (
    ENCODED_BYTES,
    INVALID_POLICY_INDEX,
    MAX_POLICY_INDEX,
    REPLAY_HEADER_SIZE,
    REPLAY_MAGIC_INT,
    REPLAY_RECORD_SIZE,
    REPLAY_TOPK,
    REPLAY_VERSION,
)
from .encoding import unpack_planes_batch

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
            "<u4",
        ],
        "offsets": [0, 448, 512, 576, 577, 579, 580, 584, 588],
        "itemsize": REPLAY_RECORD_SIZE,
        "align": False,
    }
)
assert RECORD_DTYPE.itemsize == REPLAY_RECORD_SIZE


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
    path: str | os.PathLike[str], *, verify_records: bool = True
) -> tuple[ShardInfo, np.ndarray]:
    """Read and verify one shard, returning (header info, structured records array)."""
    shard_path = Path(path)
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
            stored = struct.unpack_from("<I", row, 588)[0]
            if _crc32(row[:588]) != stored:
                raise ReplayFormatError(f"replay record checksum mismatch in {shard_path} at index {index}")
    records = np.frombuffer(payload, dtype=RECORD_DTYPE, count=info.record_count)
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
    values: np.ndarray,
    plies: np.ndarray | None = None,
    flags: np.ndarray | None = None,
    game_ids: np.ndarray | None = None,
    generations: np.ndarray | None = None,
    generation: int = 0,
    worker_id: int = 0,
    game_id: int = 0,
    seed: int = 0,
) -> ShardInfo:
    """Write a shard in the same byte layout as C++ (atomic via temp + replace)."""
    planes_arr = np.ascontiguousarray(planes, dtype=np.uint8)
    if planes_arr.ndim != 2 or planes_arr.shape[1] != ENCODED_BYTES:
        raise ValueError(f"planes must have shape (N, {ENCODED_BYTES}), got {planes_arr.shape}")
    count = planes_arr.shape[0]
    policy_index_arr = np.ascontiguousarray(policy_index, dtype=np.uint16)
    policy_prob_arr = np.ascontiguousarray(policy_probability, dtype=np.uint16)
    if policy_index_arr.shape != (count, REPLAY_TOPK) or policy_prob_arr.shape != (count, REPLAY_TOPK):
        raise ValueError(f"policy arrays must have shape ({count}, {REPLAY_TOPK})")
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
        for name, expected in (
            ("ply", count),
            ("flags", count),
            ("game_id", count),
            ("generation", count),
        ):
            if records[name].shape != (expected,):
                raise ValueError(f"{name} must have shape ({expected},)")

        raw = records.view(np.uint8).reshape(count, REPLAY_RECORD_SIZE)
        for index in range(count):
            records["crc32"][index] = _crc32(raw[index, :588])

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
    """In-memory window over verified replay shards for uniform sampling."""

    def __init__(self, max_positions: int | None = None) -> None:
        self.max_positions = max_positions
        self._shards: list[tuple[Path, ShardInfo, np.ndarray]] = []
        self._paths: set[Path] = set()

    def clear(self) -> None:
        self._shards.clear()
        self._paths.clear()

    def add_shard_file(self, path: str | os.PathLike[str], *, verify_records: bool = False) -> ShardInfo:
        resolved = Path(path).resolve()
        if resolved in self._paths:
            existing = next(info for p, info, _ in self._shards if p == resolved)
            return existing
        info, records = read_replay_shard(resolved, verify_records=verify_records)
        info.file = resolved.name
        self._shards.append((resolved, info, records))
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
        total = sum(info.record_count for _, info, _ in self._shards)
        while len(self._shards) > 1 and total > self.max_positions:
            removed_path, info, _ = self._shards.pop(0)
            self._paths.discard(removed_path)
            total -= info.record_count

    @property
    def total_positions(self) -> int:
        return sum(info.record_count for _, info, _ in self._shards)

    @property
    def shard_infos(self) -> list[ShardInfo]:
        return [info for _, info, _ in self._shards]

    @property
    def shard_paths(self) -> list[Path]:
        return [path for path, _, _ in self._shards]

    def stats(self) -> dict[str, Any]:
        infos = self.shard_infos
        return {
            "shards": len(infos),
            "positions": self.total_positions,
            "generations": sorted({info.generation for info in infos}),
        }

    def sample_batch(self, batch_size: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Uniformly sample positions and return NumPy arrays ready for the trainer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._shards:
            raise ValueError("replay buffer is empty")
        total = self.total_positions
        if total <= 0:
            raise ValueError("replay buffer contains no positions")
        if rng is None:
            rng = np.random.default_rng()
        global_indices = rng.integers(0, total, size=batch_size)
        counts = np.asarray([info.record_count for _, info, _ in self._shards], dtype=np.int64)
        cumulative = np.cumsum(counts)
        shard_indices = np.searchsorted(cumulative, global_indices, side="right")
        offsets = np.concatenate(([0], cumulative[:-1]))
        local_indices = global_indices - offsets[shard_indices]

        batch = np.empty(batch_size, dtype=RECORD_DTYPE)
        for shard_index in np.unique(shard_indices):
            mask = shard_indices == shard_index
            batch[mask] = self._shards[int(shard_index)][2][local_indices[mask]]

        probabilities = batch["policy_probability"].astype(np.float32) / 65535.0
        return {
            "planes": unpack_planes_batch(batch["planes"]).astype(np.float32, copy=False),
            "policy_index": batch["policy_index"].astype(np.int64),
            "policy_probability": probabilities,
            "value": batch["value"].astype(np.int64),
        }


def make_synthetic_shard(
    path: str | os.PathLike[str],
    count: int,
    *,
    seed: int = 0,
    generation: int = 0,
    game_id: int = 0,
) -> ShardInfo:
    """Create a small deterministic random shard for tests and smoke dry-runs."""
    rng = np.random.default_rng(seed)
    planes = rng.integers(0, 256, size=(count, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((count, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_probability = np.zeros((count, REPLAY_TOPK), dtype=np.uint16)
    for row in range(count):
        width = int(rng.integers(1, 5))
        choices = rng.choice(MAX_POLICY_INDEX + 1, size=width, replace=False).astype(np.uint16)
        probabilities = rng.integers(1, 1000, size=width).astype(np.int64)
        probabilities = (probabilities * 65535 // probabilities.sum()).astype(np.uint16)
        policy_index[row, :width] = choices
        policy_probability[row, :width] = probabilities
    values = rng.integers(-1, 2, size=count, dtype=np.int8)
    return write_replay_shard(
        path,
        planes=planes,
        policy_index=policy_index,
        policy_probability=policy_probability,
        values=values,
        generation=generation,
        game_id=game_id,
        seed=seed,
    )
