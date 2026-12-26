"""Quota sampler (§6.2): exact quotas, recency, deficits, source tags."""

import numpy as np
import pytest

from chessgo.quota_sampler import QuotaReplaySampler, largest_remainder_counts
from chessgo.replay import make_synthetic_shard


def _shard(tmp_path, name, count, *, generation=0, reserved=0, seed=0):
    path = tmp_path / name
    make_synthetic_shard(path, count, seed=seed, generation=generation, reserved=reserved)
    return path


def _sampler(tmp_path, *, rl_fractions, sl_general=0.0, sl_targeted=0.0, **kwargs):
    return QuotaReplaySampler(
        sl_general_fraction=sl_general,
        sl_targeted_fraction=sl_targeted,
        rl_fractions=rl_fractions,
        **kwargs,
    )


def test_largest_remainder_exact_counts():
    assert largest_remainder_counts(7, {"a": 0.5, "b": 0.3, "c": 0.2}) == {"a": 4, "b": 2, "c": 1}
    assert largest_remainder_counts(0, {"a": 1.0}) == {"a": 0}
    assert largest_remainder_counts(10, {"a": 0.0, "b": 1.0}) == {"a": 0, "b": 10}
    counts = largest_remainder_counts(
        512,
        {
            "sl-general": 0.14,
            "sl-targeted": 0.06,
            **{f"rl{t}": f for t, f in enumerate([0.24, 0.16, 0.12, 0.08, 0.08, 0.08, 0.04, 0.0])},
        },
    )
    assert sum(counts.values()) == 512
    assert counts["rl7"] == 0


def test_exact_quota_counts_and_source_tags(tmp_path):
    rl0 = _shard(tmp_path, "rl0.cgr", 400, generation=1, reserved=0, seed=1)
    rl2 = _shard(tmp_path, "rl2.cgr", 400, generation=1, reserved=2, seed=2)
    slg = _shard(tmp_path, "slg.cgr", 400, generation=0, seed=3)
    slt = _shard(tmp_path, "slt.cgr", 400, generation=0, seed=4)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.35, 2: 0.35}, sl_general=0.2, sl_targeted=0.1)
    sampler.add_shard(rl0, source="rl")
    sampler.add_shard(rl2, source="rl")
    sampler.add_shard(slg, source="sl-general")
    sampler.add_shard(slt, source="sl-targeted")

    batch = sampler.sample_batch(100, rng=np.random.default_rng(0))
    assert batch["planes"].shape[0] == 100
    stats = sampler.last_batch_stats
    assert stats["achieved"]["sl-general"] == 20
    assert stats["achieved"]["sl-targeted"] == 10
    assert stats["achieved"]["rl0"] == 35
    assert stats["achieved"]["rl2"] == 35

    source = batch["source"]
    assert int(np.count_nonzero(source == 1)) == 20
    assert int(np.count_nonzero(source == 2)) == 10
    assert int(np.count_nonzero(source == 0)) == 70
    rl_rows = source == 0
    assert set(np.unique(batch["start_type"][rl_rows]).tolist()) == {0, 2}
    # SL rows carry reserved 0 but are separated by source, never by type.
    assert set(np.unique(batch["reserved"][~rl_rows]).tolist()) == {0}
    np.testing.assert_array_equal(batch["reserved"], batch["start_type"])

    assert sampler.total_positions == 800  # RL only
    assert sampler.sl_positions == 800


@pytest.mark.parametrize("size", [512, 100, 7])
def test_quota_counts_at_various_batch_sizes(tmp_path, size):
    rl0 = _shard(tmp_path, "rl0.cgr", 2000, generation=1, reserved=0, seed=1)
    slg = _shard(tmp_path, "slg.cgr", 2000, generation=0, seed=2)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.5}, sl_general=0.5)
    sampler.add_shard(rl0, source="rl")
    sampler.add_shard(slg, source="sl-general")
    batch = sampler.sample_batch(size, rng=np.random.default_rng(1))
    assert batch["planes"].shape[0] == size
    assert sampler.last_batch_stats["achieved"]["sl-general"] + sampler.last_batch_stats["achieved"]["rl0"] == size


def test_recent_older_split_uses_type_generations(tmp_path):
    old = _shard(tmp_path, "old.cgr", 500, generation=1, reserved=0, seed=1)
    new = _shard(tmp_path, "new.cgr", 500, generation=5, reserved=0, seed=2)
    sampler = _sampler(
        tmp_path, rl_fractions={0: 1.0}, recent_fraction=1.0, recent_generations=1
    )
    sampler.add_shard(old, source="rl")
    sampler.add_shard(new, source="rl")
    batch = sampler.sample_batch(64, rng=np.random.default_rng(0))
    assert set(np.unique(batch["generation"]).tolist()) == {5}
    assert sampler.last_batch_stats["recent"]["rl0"] == 64


def test_empty_older_bucket_falls_back_to_recent(tmp_path):
    only = _shard(tmp_path, "only.cgr", 500, generation=3, reserved=4, seed=1)
    sampler = _sampler(
        tmp_path, rl_fractions={4: 1.0}, recent_fraction=0.6, recent_generations=4
    )
    sampler.add_shard(only, source="rl")
    batch = sampler.sample_batch(50, rng=np.random.default_rng(0))
    assert batch["planes"].shape[0] == 50
    assert set(np.unique(batch["start_type"]).tolist()) == {4}


def test_empty_rl_type_deficit_redistributed(tmp_path):
    rl0 = _shard(tmp_path, "rl0.cgr", 500, generation=2, reserved=0, seed=1)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.5, 2: 0.5})
    sampler.add_shard(rl0, source="rl")
    batch = sampler.sample_batch(100, rng=np.random.default_rng(0))
    assert batch["planes"].shape[0] == 100
    assert sampler.last_batch_stats["deficit"]["rl2"] == 50
    assert sampler.last_batch_stats["achieved"]["rl0"] == 100
    assert set(np.unique(batch["start_type"]).tolist()) == {0}


def test_missing_sl_reservoir_is_hard_failure(tmp_path):
    rl0 = _shard(tmp_path, "rl0.cgr", 500, generation=2, reserved=0, seed=1)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.8}, sl_general=0.2)
    sampler.add_shard(rl0, source="rl")
    with pytest.raises(RuntimeError, match="sl-general"):
        sampler.sample_batch(100, rng=np.random.default_rng(0))


def test_trim_rl_never_drops_sl(tmp_path):
    old = _shard(tmp_path, "old.cgr", 100, generation=1, reserved=0, seed=1)
    new = _shard(tmp_path, "new.cgr", 100, generation=2, reserved=0, seed=2)
    slg = _shard(tmp_path, "slg.cgr", 100, generation=0, seed=3)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.5}, sl_general=0.5)
    sampler.add_shard(old, source="rl")
    sampler.add_shard(new, source="rl")
    sampler.add_shard(slg, source="sl-general")
    removed = sampler.trim_rl(150)
    assert len(removed) == 1
    assert removed[0].generation == 1
    assert sampler.total_positions == 100
    assert sampler.sl_positions == 100
    assert {ref.source for ref in sampler.shard_refs} == {"rl", "sl-general"}


def test_resume_rebuild_yields_identical_buckets(tmp_path):
    rl0 = _shard(tmp_path, "rl0.cgr", 300, generation=1, reserved=0, seed=1)
    rl5 = _shard(tmp_path, "rl5.cgr", 300, generation=2, reserved=5, seed=2)
    slg = _shard(tmp_path, "slg.cgr", 300, generation=0, seed=3)
    sampler = _sampler(tmp_path, rl_fractions={0: 0.4, 5: 0.4}, sl_general=0.2)
    sampler.add_shard(rl0, source="rl", pool_epoch=1)
    sampler.add_shard(rl5, source="rl", pool_epoch=1)
    sampler.add_shard(slg, source="sl-general", pool_epoch=1)
    rebuilt = type(sampler).from_refs(
        sampler.shard_refs,
        sl_general_fraction=0.2,
        sl_targeted_fraction=0.0,
        rl_fractions={0: 0.4, 5: 0.4},
    )
    assert rebuilt.bucket_sizes() == sampler.bucket_sizes()
    assert rebuilt.total_positions == sampler.total_positions


def test_phase_b_quota_swap():
    sampler = QuotaReplaySampler(
        sl_general_fraction=0.14,
        sl_targeted_fraction=0.06,
        rl_fractions={0: 0.24, 1: 0.16, 2: 0.12, 3: 0.08, 4: 0.08, 5: 0.08, 6: 0.04, 7: 0.0},
        phase_b_active=True,
    )
    fractions = sampler._quota_fractions()
    assert fractions["rl7"] == 0.24
    assert fractions["rl0"] == 0.0
