"""RL start-pool manager (docs/rl-v3-design.md §5.2).

Owns per-type start cursors so a campaign draws start positions without
replacement across generations, resumably: cursors live in the session
manifest (``start_cursors: {type: count_consumed}``) and every generation
materializes per-worker starts files with exactly that worker's games.

Pool files use the published dataset schema (DATASET.md):
``starts_type_{1..7}.jsonl`` with lines
``{"start_fen": <fen|null>, "prefix_moves": [...], "expected_fen": ...,
"type": N, "source": "..."}`` (type 0 startpos has no file). The C++ loader
(``cpp/src/starts.cpp``) consumes these files directly; this module only
selects and annotates lines — it never derives legality or re-encodes
boards. Colour parity reports are computed from FEN side fields / prefix
parity for reporting only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .constants import START_TYPE_NAMES

EXPLORE_TYPES = {2, 3, 4, 5, 6}


def pool_candidates(starts_dir: str | Path, start_type: int) -> list[Path]:
    root = Path(starts_dir)
    return [
        root / f"starts_type_{start_type}.jsonl",
        root / "starts" / f"type_{start_type}.jsonl",
        root / f"starts_type_{start_type}.json",
    ]


def pool_path(starts_dir: str | Path, start_type: int) -> Path:
    for candidate in pool_candidates(starts_dir, start_type):
        if candidate.is_file():
            return candidate
    return pool_candidates(starts_dir, start_type)[0]


def available_types(starts_dir: str | Path) -> list[int]:
    return [t for t in range(1, 8) if pool_path(starts_dir, t).is_file()]


def _entry_moves(entry: dict[str, Any]) -> list[str]:
    moves = entry.get("prefix_moves")
    if moves is None:
        moves = entry.get("moves")
    return list(moves) if isinstance(moves, list) else []


def entry_is_black_to_move(entry: dict[str, Any]) -> bool | None:
    """Side to move at the resulting position, for parity reporting only."""
    expected = entry.get("expected_fen")
    if isinstance(expected, str) and expected.split():
        return expected.split()[1:2] == ["b"]
    start_fen = entry.get("start_fen")
    black = False
    if isinstance(start_fen, str) and start_fen.split():
        black = start_fen.split()[1:2] == ["b"]
    elif isinstance(entry.get("fen"), str) and not _entry_moves(entry):
        fen = str(entry["fen"])
        if fen.split():
            return fen.split()[1:2] == ["b"]
    if len(_entry_moves(entry)) % 2 == 1:
        black = not black
    return black


class PoolManager:
    """Sequential no-replacement cursor draw over per-type pool files."""

    def __init__(self, starts_dir: str | Path, cursors: dict[Any, int] | None = None) -> None:
        self.starts_dir = Path(starts_dir)
        self.cursors: dict[int, int] = {int(k): int(v) for k, v in (cursors or {}).items()}
        self._counts: dict[int, int] = {}

    def count(self, start_type: int) -> int:
        if start_type not in self._counts:
            path = pool_path(self.starts_dir, start_type)
            if not path.is_file():
                raise FileNotFoundError(f"start pool for type {start_type} not found: {path}")
            with path.open(encoding="utf-8") as handle:
                self._counts[start_type] = sum(1 for line in handle if line.strip())
        return self._counts[start_type]

    def draw(
        self,
        start_type: int,
        count: int,
        rng: np.random.Generator,
        *,
        explore_fraction: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Draw ``count`` pool entries sequentially (wrapping at pool end).

        Types 2-6 get an ``explore`` flag on a deterministic
        ``explore_fraction`` share of the drawn entries (§5.4 temperature
        copies); the flag is synthesized here, never read from pool files.
        The cursor always advances by ``count`` so probe/consumed starts are
        never redrawn within a campaign.
        """
        if count < 0:
            raise ValueError("count must be >= 0")
        if count == 0:
            return []
        total = self.count(start_type)
        if total == 0:
            raise ValueError(f"start pool for type {start_type} is empty")
        cursor = self.cursors.get(start_type, 0)
        wanted = [(cursor + offset) % total for offset in range(count)]
        wanted_set = set(wanted)
        by_index: dict[int, dict[str, Any]] = {}
        path = pool_path(self.starts_dir, start_type)
        with path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index in wanted_set and line.strip():
                    by_index[index] = json.loads(line)
                if len(by_index) == len(wanted_set):
                    break
        self.cursors[start_type] = cursor + count

        explore_offsets: set[int] = set()
        if start_type in EXPLORE_TYPES and explore_fraction > 0 and count > 0:
            k = min(count, int(round(count * explore_fraction)))
            if k > 0:
                explore_offsets = {int(i) for i in rng.choice(count, size=k, replace=False)}
        entries: list[dict[str, Any]] = []
        for offset, pool_index in enumerate(wanted):
            entry = dict(by_index[pool_index])
            entry.setdefault("type", start_type)
            entry["pool_index"] = pool_index
            entry["explore"] = offset in explore_offsets
            entries.append(entry)
        return entries

    def materialize(
        self,
        start_type: int,
        count: int,
        out_path: str | Path,
        rng: np.random.Generator,
        *,
        explore_fraction: float = 0.2,
    ) -> Path | None:
        """Write a per-worker starts file; type 0 needs none (startpos)."""
        if start_type == 0:
            return None
        entries = self.draw(start_type, count, rng, explore_fraction=explore_fraction)
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")
        return target

    def parity_report(self, start_type: int) -> dict[str, Any]:
        """Black-to-move share over the whole pool (target ~0.5, §5.2)."""
        path = pool_path(self.starts_dir, start_type)
        black = white = unknown = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                side = entry_is_black_to_move(json.loads(line))
                if side is None:
                    unknown += 1
                elif side:
                    black += 1
                else:
                    white += 1
        total = black + white + unknown
        return {
            "type": start_type,
            "name": START_TYPE_NAMES.get(start_type, str(start_type)),
            "count": total,
            "black_to_move": black,
            "white_to_move": white,
            "unknown": unknown,
            "black_fraction": (black / (black + white)) if (black + white) else None,
        }

    def to_state(self) -> dict[str, int]:
        return {str(t): int(c) for t, c in sorted(self.cursors.items())}

    @classmethod
    def from_state(cls, starts_dir: str | Path, state: dict[Any, Any] | None) -> "PoolManager":
        return cls(starts_dir, cursors=state or {})
