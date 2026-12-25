"""Gate statistics (§10.2): bootstrap gates, McNemar, Holm, Wilson, ECE."""

import pytest

from chessgo.gates import (
    anchor_gate,
    champion_gate,
    cluster_bootstrap_ratio,
    expected_calibration_error,
    holm_adjust,
    mcnemar_exact_p,
    paired_bootstrap,
    wilson_score_interval,
)


def test_paired_bootstrap_constant_scores():
    result = paired_bootstrap([0.6] * 200, seed=123, alpha=0.02)
    assert result["mean"] == pytest.approx(0.6)
    assert result["p1"] == pytest.approx(0.6)
    assert result["se"] == pytest.approx(0.0)


def test_champion_gate_pass_and_fail():
    assert champion_gate([0.6] * 200, look_idx=0)["pass"] is True
    # Mean below the 0.56 point threshold fails regardless of the bound.
    assert champion_gate([0.55] * 200, look_idx=0)["pass"] is False
    assert champion_gate([0.5] * 200, look_idx=1)["pass"] is False


def test_anchor_gate_threshold():
    assert anchor_gate([0.45] * 200, look_idx=2)["pass"] is True
    assert anchor_gate([0.42] * 200, look_idx=2)["pass"] is False


def test_bootstrap_is_seed_deterministic():
    scores = [0.0, 0.5, 1.0, 0.5] * 50
    first = paired_bootstrap(scores, seed=99, alpha=0.02)
    second = paired_bootstrap(scores, seed=99, alpha=0.02)
    assert first == second


def test_mcnemar_exact_known_values():
    assert mcnemar_exact_p(3, 0) == pytest.approx(0.125)
    assert mcnemar_exact_p(9, 1) == pytest.approx(11 / 1024)
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(0, 5) == 1.0


def test_holm_adjust_step_down():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []
    assert holm_adjust([0.5]) == pytest.approx([0.5])


def test_wilson_score_interval():
    swept = wilson_score_interval(20, 0, 0)
    assert swept["score"] == 1.0
    assert swept["hi"] == 1.0
    assert swept["lo"] > 0.7  # 99% Wilson bound for 20/20 is ~0.75
    swept_down = wilson_score_interval(0, 0, 20)
    assert swept_down["lo"] == pytest.approx(0.0, abs=1e-9)
    assert swept_down["score"] == 0.0
    empty = wilson_score_interval(0, 0, 0)
    assert empty["n"] == 0.0


def test_ece_perfect_and_worst():
    probs = [0.9] * 90 + [0.9] * 10 + [0.1] * 10 + [0.1] * 90
    labels = [1] * 90 + [0] * 10 + [1] * 10 + [0] * 90
    perfect = expected_calibration_error(probs, labels, min_count=100)
    assert perfect["ece"] == pytest.approx(0.0, abs=1e-9)

    flipped_labels = [0] * 100 + [1] * 100
    probs2 = [0.9] * 100 + [0.1] * 100
    worst = expected_calibration_error(probs2, flipped_labels, min_count=100)
    assert worst["ece"] == pytest.approx(0.9)


def test_ece_merge_rule_groups_small_bins():
    # Bins 2 and 3 hold only 10 samples each: ascending merge must fold them
    # forward into the bin-4 group (100 samples) instead of reporting them
    # as separate tiny bins.
    probs = [0.05] * 200 + [0.25] * 10 + [0.35] * 10 + [0.45] * 100
    labels = [0] * 200 + [0] * 10 + [1] * 10 + [0] * 100
    result = expected_calibration_error(probs, labels, min_count=100)
    assert sum(b["count"] for b in result["bins"]) == 320
    assert [b["count"] for b in result["bins"]] == [200.0, 120.0]


def test_cluster_bootstrap_ratio():
    per_game = [(5, 10)] * 40
    result = cluster_bootstrap_ratio(per_game, seed=7, n_resamples=200)
    assert result["ratio"] == pytest.approx(0.5)
    assert result["lo"] <= 0.5 <= result["hi"]
    again = cluster_bootstrap_ratio(per_game, seed=7, n_resamples=200)
    assert result == again
