"""Quota replay sampler for RL v3 fine-tuning (docs/rl-v3-design.md §6.2).

Drop-in replacement for ``ReplayBuffer.sample_batch(size, rng=...)`` with
the same batch keys, plus source tags:

* ``source``: int8 per row — 0=rl, 1=sl-general, 2=sl-targeted. The trainer
  multiplies SL rows' value loss by ``train.sl_value_weight`` (§6.3).
* ``reserved`` / ``start_type``: per-row start type from the record's
  reserved field (SL rows report 0; they are separated by ``source``).

Batch composition is quota-exact (largest remainder): SL-general and
SL-targeted reservoir shares, then per-start-type RL shares. Inside each RL
type, rows split recent/older by shard-header generation (last
``recent_generations`` distinct generations of that type are "recent").
Deficits: an empty RL type redistributes its share proportionally over the
other non-empty RL types; an empty SL bucket with a positive quota is a
hard error (a campaign that silently trains without its anti-forgetting
reservoir is worse than no campaign). All sampling is with replacement —
no-replacement applies to start-position selection only (§5.2).

``total_positions`` counts RL rows only, matching the step-accounting
contract of ``training_steps_for_generation`` (§6.5); SL reservoir rows are
exposed separately via ``sl_positions`` and are never trimmed by the RL cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import REPLAY_MAX_START_TYPE
from .encoding import unpack_planes_batch_float32
from .replay import RECORD_DTYPE, ReplayFormatError, read_replay_shard

SOURCE_RL = "rl"
SOURCE_SL_GENERAL = "sl-general"
SOURCE_SL_TARGETED = "sl-targeted"
_SOURCE_CODES = {SOURCE_RL: 0, SOURCE_SL_GENERAL: 1, SOURCE_SL_TARGETED: 2}

# Default campaign quotas (§6.2): SL 20% policy-only, RL 80% split
# 30/20/15/10/10/10/5 across start types 0..6 (type 7 inactive in Phase A).
DEFAULT_SL_GENERAL_FRACTION = 0.14
DEFAULT_SL_TARGETED_FRACTION = 0.06
DEFAULT_RL_FRACTIONS: dict[int, float] = {
    0: 0.24,
    1: 0.16,
    2: 0.12,
    3: 0.08,
    4: 0.08,
    5: 0.08,
    6: 0.04,
    7: 0.0,
}


def largest_remainder_counts(total: int, fractions: dict[str, float]) -> dict[str, int]:
    """Allocate ``total`` indivisible units proportionally to ``fractions``.

    Exact largest-remainder apportionment: floor each share, then hand the
    remaining units to the largest fractional remainders (ties broken by
    key order for determinism). Keys with fraction 0 always receive 0.
    """
    if total < 0:
        raise ValueError("total must be >= 0")
    keys = list(fractions)
    weight_sum = float(sum(fractions.values()))
    if weight_sum <= 0:
        if total:
            raise ValueError("cannot allocate a positive total over zero fractions")
        return {key: 0 for key in keys}
    exact = {key: total * float(fractions[key]) / weight_sum for key in keys}
    counts = {key: int(math.floor(exact[key])) for key in keys}
    remainder = total - sum(counts.values())
    order = sorted(keys, key=lambda k: (-(exact[k] - counts[k]), keys.index(k)))
    for key in order:
        if remainder <= 0:
            break
        if fractions[key] <= 0:
            continue
        counts[key] += 1
        remainder -= 1
    return counts


@dataclass
class ShardRef:
    path: str
    source: str = SOURCE_RL
    pool_epoch: int = 0
    generation: int = 0
    records: int = 0
    # Dominant start type for RL shards (-1 for SL / mixed). Informational:
    # sampling always keys off the per-record reserved column.
    start_type: int = -1


@dataclass
class _IndexedShard:
    ref: ShardRef
    records: np.ndarray  # memmap, RECORD_DTYPE


class QuotaReplaySampler:
    """Source/type-quota batch sampler over source-tagged replay shards."""

    def __init__(
        self,
        *,
        sl_general_fraction: float = DEFAULT_SL_GENERAL_FRACTION,
        sl_targeted_fraction: float = DEFAULT_SL_TARGETED_FRACTION,
        rl_fractions: dict[int, float] | None = None,
        recent_fraction: float = 0.6,
        recent_generations: int = 4,
        phase_b_active: bool = False,
    ) -> None:
        if not 0.0 <= float(recent_fraction) <= 1.0:
            raise ValueError("recent_fraction must be in [0, 1]")
        if int(recent_generations) < 1:
            raise ValueError("recent_generations must be >= 1")
        self.rl_fractions = dict(DEFAULT_RL_FRACTIONS if rl_fractions is None else rl_fractions)
        self.phase_b_active = bool(phase_b_active)
        if self.phase_b_active:
            # §10.3 quota swap: type 7 exactly replaces type 0's share.
            self.rl_fractions[7] = self.rl_fractions.get(0, 0.0)
            self.rl_fractions[0] = 0.0
        self.sl_general_fraction = float(sl_general_fraction)
        self.sl_targeted_fraction = float(sl_targeted_fraction)
        total = self.sl_general_fraction + self.sl_targeted_fraction + sum(self.rl_fractions.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"quota fractions must sum to 1.0, got {total}")
        self.recent_fraction = float(recent_fraction)
        self.recent_generations = int(recent_generations)
        self._shards: list[_IndexedShard] = []
        self._paths: set[str] = set()
        self._index_dirty = True
        # (source, start_type) -> (shard_idx array, local_idx array)
        self._buckets: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        # (source, start_type) -> per-row shard-header generation (RL only)
        self._bucket_generations: dict[tuple[str, int], np.ndarray] = {}
        # start_type -> sorted distinct shard generations present
        self._rl_generations: dict[int, list[int]] = {}
        # start_type -> (recent_pool, older_pool) row indices, cached per
        # index epoch: sample_batch otherwise re-runs np.isin/flatnonzero
        # over every RL row on every training step.
        self._recent_pool_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.last_batch_stats: dict[str, Any] = {}

    # ------------------------------------------------------------------ shards
    def add_shard(
        self,
        path: str | Path,
        *,
        source: str = SOURCE_RL,
        pool_epoch: int = 0,
        generation: int | None = None,
        records: int | None = None,
        start_type: int | None = None,
    ) -> ShardRef:
        if source not in _SOURCE_CODES:
            raise ValueError(f"unknown shard source {source!r}")
        resolved = str(Path(path).resolve())
        if resolved in self._paths:
            existing = next(s.ref for s in self._shards if s.ref.path == resolved)
            return existing
        info, shard_records = read_replay_shard(resolved, verify_records=True, mmap=True)
        if source == SOURCE_RL and info.record_count:
            reserved_max = int(np.max(shard_records["reserved"]))
            if reserved_max > REPLAY_MAX_START_TYPE:
                raise ReplayFormatError(f"RL shard {resolved} has reserved (start type) > 7")
        ref = ShardRef(
            path=resolved,
            source=source,
            pool_epoch=int(pool_epoch),
            generation=int(info.generation if generation is None else generation),
            records=int(info.record_count if records is None else records),
            start_type=-1
            if start_type is None or source != SOURCE_RL
            else int(start_type),
        )
        self._shards.append(_IndexedShard(ref=ref, records=shard_records))
        self._paths.add(resolved)
        self._index_dirty = True
        return ref

    def add_shard_ref(self, ref: ShardRef) -> ShardRef:
        return self.add_shard(
            ref.path,
            source=ref.source,
            pool_epoch=ref.pool_epoch,
            generation=ref.generation,
            records=ref.records,
            start_type=ref.start_type if ref.start_type >= 0 else None,
        )

    @classmethod
    def from_refs(cls, refs: list[ShardRef], **kwargs: Any) -> "QuotaReplaySampler":
        sampler = cls(**kwargs)
        for ref in refs:
            sampler.add_shard_ref(ref)
        return sampler

    def remove_shard(self, path: str | Path) -> bool:
        resolved = str(Path(path).resolve())
        for index, shard in enumerate(self._shards):
            if shard.ref.path == resolved:
                del self._shards[index]
                self._paths.discard(resolved)
                self._index_dirty = True
                return True
        return False

    def trim_rl(self, max_positions: int | None) -> list[ShardRef]:
        """Drop oldest-generation RL shards above the RL cap (never SL)."""
        if max_positions is None or max_positions < 0:
            return []
        removed: list[ShardRef] = []
        while self.total_positions > max_positions:
            rl_shards = [s for s in self._shards if s.ref.source == SOURCE_RL]
            if len(rl_shards) <= 1:
                break
            oldest = min(rl_shards, key=lambda s: (s.ref.generation, s.ref.path))
            self.remove_shard(oldest.ref.path)
            removed.append(oldest.ref)
        return removed

    @property
    def shard_refs(self) -> list[ShardRef]:
        return [shard.ref for shard in self._shards]

    @property
    def total_positions(self) -> int:
        """RL positions only — the step-accounting base (§6.5)."""
        return sum(s.ref.records for s in self._shards if s.ref.source == SOURCE_RL)

    @property
    def sl_positions(self) -> int:
        return sum(s.ref.records for s in self._shards if s.ref.source != SOURCE_RL)

    def bucket_sizes(self) -> dict[str, int]:
        self._rebuild_index()
        sizes: dict[str, int] = {}
        for (source, start_type), (shard_idx, _) in self._buckets.items():
            key = source if source != SOURCE_RL else f"rl{start_type}"
            sizes[key] = int(shard_idx.size)
        return sizes

    # ------------------------------------------------------------------ index
    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        buckets: dict[tuple[str, int], tuple[list[int], list[int], list[int]]] = {}
        rl_generations: dict[int, set[int]] = {}
        for shard_idx, shard in enumerate(self._shards):
            count = shard.ref.records
            if count <= 0:
                continue
            if shard.ref.source == SOURCE_RL:
                reserved = np.asarray(shard.records["reserved"]).astype(np.int64)
                for start_type in np.unique(reserved):
                    start_type_int = int(start_type)
                    local = np.flatnonzero(reserved == start_type_int)
                    entry = buckets.setdefault((SOURCE_RL, start_type_int), ([], [], []))
                    entry[0].append(np.full(local.size, shard_idx, dtype=np.int64))
                    entry[1].append(local.astype(np.int64))
                    entry[2].append(np.full(local.size, shard.ref.generation, dtype=np.int64))
                    rl_generations.setdefault(start_type_int, set()).add(shard.ref.generation)
            else:
                entry = buckets.setdefault((shard.ref.source, -1), ([], [], []))
                entry[0].append(np.full(count, shard_idx, dtype=np.int64))
                entry[1].append(np.arange(count, dtype=np.int64))
                entry[2].append(np.full(count, shard.ref.generation, dtype=np.int64))
        self._buckets = {
            key: (np.concatenate(shards), np.concatenate(locals_))
            for key, (shards, locals_, _gens) in buckets.items()
        }
        self._bucket_generations = {
            key: np.concatenate(gens) for key, (_s, _l, gens) in buckets.items()
        }
        self._rl_generations = {key: sorted(gens) for key, gens in rl_generations.items()}
        self._recent_pool_cache = {}
        self._index_dirty = False

    def _recent_generations_for(self, start_type: int) -> set[int]:
        generations = self._rl_generations.get(start_type, [])
        # Type 7 recency is by Phase-B occurrence; generation numbers already
        # increase monotonically across Phase-B generations, so the generic
        # last-N-distinct rule is the occurrence rule (§10.3).
        return set(generations[-self.recent_generations:])

    # ------------------------------------------------------------------ sample
    def _quota_fractions(self) -> dict[str, float]:
        fractions: dict[str, float] = {
            SOURCE_SL_GENERAL: self.sl_general_fraction,
            SOURCE_SL_TARGETED: self.sl_targeted_fraction,
        }
        for start_type in sorted(self.rl_fractions):
            fractions[f"rl{start_type}"] = float(self.rl_fractions[start_type])
        return fractions

    def sample_batch(self, batch_size: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Sample one quota-exact batch (``ReplayBuffer.sample_batch`` shape)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if rng is None:
            rng = np.random.default_rng()
        self._rebuild_index()

        fractions = self._quota_fractions()
        desired = largest_remainder_counts(batch_size, fractions)
        achieved: dict[str, int] = {}
        deficit_by_bucket: dict[str, int] = {}
        picks: list[tuple[np.ndarray, np.ndarray, int]] = []  # (shard_idx, local_idx, source_code)
        recent_counts: dict[str, int] = {}
        older_counts: dict[str, int] = {}

        # SL buckets first: a quota with no reservoir behind it is a hard
        # failure by design (§6.2), never a silent renormalization.
        for source in (SOURCE_SL_GENERAL, SOURCE_SL_TARGETED):
            want = desired.get(source, 0)
            if want <= 0:
                continue
            bucket = self._buckets.get((source, -1))
            if bucket is None or bucket[0].size == 0:
                raise RuntimeError(
                    f"quota sampler: no {source} reservoir shards for quota {want} "
                    f"(seed the SL reservoir first, §6.1)"
                )
            shard_idx, local_idx = bucket
            chosen = rng.integers(0, shard_idx.size, size=want)
            picks.append((shard_idx[chosen], local_idx[chosen], _SOURCE_CODES[source]))
            achieved[source] = want

        # RL buckets: collect empty-type deficits for proportional refill.
        rl_deficit = 0
        rl_active: dict[str, float] = {}
        for start_type in sorted(self.rl_fractions):
            key = f"rl{start_type}"
            want = desired.get(key, 0)
            if want <= 0 and fractions.get(key, 0.0) <= 0:
                continue
            bucket = self._buckets.get((SOURCE_RL, start_type))
            if bucket is None or bucket[0].size == 0:
                rl_deficit += want
                deficit_by_bucket[key] = want
                continue
            rl_active[key] = fractions[key]
            shard_idx, local_idx = bucket
            cached = self._recent_pool_cache.get(start_type)
            if cached is not None and cached[0].size + cached[1].size == shard_idx.size:
                recent_pool, older_pool = cached
            else:
                recent_gens = self._recent_generations_for(start_type)
                if len(recent_gens) == len(self._rl_generations.get(start_type, [])):
                    is_recent = np.ones(shard_idx.size, dtype=bool)
                else:
                    row_gens = self._bucket_generations[(SOURCE_RL, start_type)]
                    is_recent = np.isin(row_gens, np.asarray(sorted(recent_gens), dtype=np.int64))
                recent_pool = np.flatnonzero(is_recent)
                older_pool = np.flatnonzero(~is_recent)
                self._recent_pool_cache[start_type] = (recent_pool, older_pool)
            split = largest_remainder_counts(
                want, {"recent": self.recent_fraction, "older": 1.0 - self.recent_fraction}
            )
            recent_want, older_want = split["recent"], split["older"]
            if older_pool.size == 0:
                recent_want, older_want = want, 0
            elif recent_pool.size == 0:
                recent_want, older_want = 0, want
            for pool, count_take, counter in (
                (recent_pool, recent_want, recent_counts),
                (older_pool, older_want, older_counts),
            ):
                if count_take <= 0:
                    continue
                chosen = pool[rng.integers(0, pool.size, size=count_take)]
                picks.append((shard_idx[chosen], local_idx[chosen], _SOURCE_CODES[SOURCE_RL]))
                counter[key] = counter.get(key, 0) + count_take
            achieved[key] = want

        if rl_deficit > 0:
            if not rl_active:
                raise RuntimeError("quota sampler: RL quota requested but no RL shards are indexed")
            refill = largest_remainder_counts(rl_deficit, rl_active)
            for key, extra in refill.items():
                if extra <= 0:
                    continue
                start_type = int(key[2:])
                shard_idx, local_idx = self._buckets[(SOURCE_RL, start_type)]
                chosen = rng.integers(0, shard_idx.size, size=extra)
                picks.append((shard_idx[chosen], local_idx[chosen], _SOURCE_CODES[SOURCE_RL]))
                achieved[key] = achieved.get(key, 0) + extra

        if not picks:
            raise RuntimeError("quota sampler: no shards indexed (empty sampler)")

        shard_indices = np.concatenate([p[0] for p in picks])
        local_indices = np.concatenate([p[1] for p in picks])
        source_codes = np.concatenate(
            [np.full(p[0].size, p[2], dtype=np.int64) for p in picks]
        )
        order = rng.permutation(shard_indices.size)
        shard_indices, local_indices, source_codes = shard_indices[order], local_indices[order], source_codes[order]

        batch = np.empty(shard_indices.size, dtype=RECORD_DTYPE)
        for shard_index in np.unique(shard_indices):
            mask = shard_indices == shard_index
            batch[mask] = self._shards[int(shard_index)].records[local_indices[mask]]

        start_types = batch["reserved"].astype(np.int64)
        start_types[source_codes != 0] = 0
        self.last_batch_stats = {
            "requested": dict(desired),
            "achieved": {k: achieved.get(k, 0) for k in fractions},
            "deficit": dict(deficit_by_bucket),
            "recent": dict(recent_counts),
            "older": dict(older_counts),
            "phase_b_active": self.phase_b_active,
        }
        probabilities = batch["policy_probability"].astype(np.float32) * np.float32(1.0 / 65535.0)
        return {
            "planes": unpack_planes_batch_float32(batch["planes"]),
            "policy_index": batch["policy_index"].astype(np.int64),
            "policy_probability": probabilities,
            "legal_move_count": batch["legal_move_count"].astype(np.int64),
            "legal_move_index": batch["legal_move_index"].astype(np.int64),
            "value": batch["value"].astype(np.int64),
            "flags": batch["flags"].astype(np.int64),
            "generation": batch["generation"].astype(np.int64),
            "game_id": batch["game_id"].astype(np.int64),
            "ply": batch["ply"].astype(np.int64),
            "source": source_codes.astype(np.int64),
            "reserved": start_types,
            "start_type": start_types,
        }
