"""Statistical gate primitives for the RL v3 campaign (docs/rl-v3-design.md §10.2).

Pure functions only — no engine/process interaction lives here. The gate
*harnesses* (matches, move-choice suites, ECE inference, Stockfish) call
these with their measured results; fixing the statistics in one tested
module keeps the frozen §10.2 table implementable without discretion:

* champion look: 200 colour-pairs, pass iff pair-mean >= 0.56 AND the
  two-sided 98% paired-bootstrap lower bound (1st percentile) > 0.50.
* anchor look: one-sided 99% bootstrap lower bound (1st percentile) >= 0.43.
* suites: exact one-sided McNemar on discordant pairs, Bonferroni families.
* ship: Holm step-down over the four named improvement tests.
* ECE: 10 equal-width bins on p=(v+1)/2, deterministically merged ascending
  until each holds >= 100 samples (the last bin absorbs the remainder).

Bootstrap seeds are ``20261219 + look_idx`` with 10,000 resamples (§10.2).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

BOOTSTRAP_SEED_BASE = 20261219
BOOTSTRAP_RESAMPLES = 10_000


def bootstrap_seed(look_idx: int) -> int:
    return BOOTSTRAP_SEED_BASE + int(look_idx)


def paired_bootstrap(
    pair_scores: Sequence[float],
    *,
    seed: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.02,
) -> dict[str, float]:
    """Percentile paired bootstrap over colour-pair mean scores in [0, 1]."""
    scores = np.asarray(pair_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("pair_scores must be non-empty")
    rng = np.random.default_rng(seed)
    n = scores.size
    indices = rng.integers(0, n, size=(n_resamples, n))
    means = scores[indices].mean(axis=1)
    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)
    return {
        "mean": float(scores.mean()),
        "se": float(means.std(ddof=1)) if n_resamples > 1 else 0.0,
        "lo": float(np.percentile(means, lo_pct)),
        "hi": float(np.percentile(means, hi_pct)),
        "p1": float(np.percentile(means, 1.0)),
        "p99": float(np.percentile(means, 99.0)),
        "n_pairs": float(n),
    }


def champion_gate(pair_scores: Sequence[float], look_idx: int) -> dict[str, Any]:
    """§10.2 champion gate at one look (family alpha 0.01/look)."""
    result = paired_bootstrap(pair_scores, seed=bootstrap_seed(look_idx), alpha=0.02)
    passed = result["mean"] >= 0.56 and result["p1"] > 0.50
    return {**result, "pass": bool(passed), "gate": "champion", "look_idx": int(look_idx)}


def anchor_gate(pair_scores: Sequence[float], look_idx: int) -> dict[str, Any]:
    """§10.2 anchor gate: one-sided 99% bootstrap LB (1st percentile) >= 0.43."""
    result = paired_bootstrap(pair_scores, seed=bootstrap_seed(look_idx), alpha=0.02)
    passed = result["p1"] >= 0.43
    return {**result, "pass": bool(passed), "gate": "anchor", "look_idx": int(look_idx)}


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact one-sided McNemar p-value for H1: b > c (discordant b vs c).

    ``b``/``c`` are the two discordant counts in the caller's orientation
    (e.g. b = baseline-only-correct, c = candidate-only-correct for a
    regression test). p = P(X >= b) for X ~ Binomial(b + c, 0.5).
    """
    b, c = int(b), int(c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(b, n + 1))
    return tail / float(2**n)


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    values = [float(p) for p in pvalues]
    m = len(values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: values[i])
    adjusted_sorted: list[float] = []
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running_max = max(running_max, candidate)
        adjusted_sorted.append(min(1.0, running_max))
    adjusted = [0.0] * m
    for rank, index in enumerate(order):
        adjusted[index] = adjusted_sorted[rank]
    return adjusted


def wilson_score_interval(
    wins: int, draws: int, losses: int, *, z: float = 2.576
) -> dict[str, float]:
    """Wilson interval for a W/D/L score (draws count one half).

    Used by the §10.3 Stockfish calibration/diagnostic rules, which are
    stated as Wilson lower/upper bounds on the dec23 score.
    """
    w, d, l = int(wins), int(draws), int(losses)
    n = w + d + l
    if n <= 0:
        return {"score": 0.0, "lo": 0.0, "hi": 1.0, "n": 0.0, "z": float(z)}
    p = (w + 0.5 * d) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z2 / (4.0 * n * n)))
    return {
        "score": float(p),
        "lo": float(max(0.0, centre - half)),
        "hi": float(min(1.0, centre + half)),
        "n": float(n),
        "z": float(z),
    }


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
    min_count: int = 100,
) -> dict[str, Any]:
    """ECE with deterministic ascending bin merge (§10.2).

    ``probs`` are predicted P(side-to-move eventually wins from the value
    head's perspective mapped to [0, 1] via (v+1)/2 by the caller; labels
    are 1/0 outcomes. Bins are equal-width; scanning ascending, bins are
    merged forward until a group holds >= ``min_count`` samples, and the
    final group absorbs whatever remains.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("probs and labels must be non-empty and aligned")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)

    groups: list[list[int]] = []
    current: list[int] = []
    for b in range(n_bins):
        current.append(b)
        count = int(np.count_nonzero(np.isin(bin_index, current)))
        if count >= min_count:
            groups.append(current)
            current = []
    if current:
        if groups:
            groups[-1].extend(current)
        else:
            groups.append(current)

    ece = 0.0
    bin_stats: list[dict[str, float]] = []
    for group in groups:
        mask = np.isin(bin_index, group)
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        mean_p = float(p[mask].mean())
        mean_y = float(y[mask].mean())
        ece += (count / p.size) * abs(mean_p - mean_y)
        bin_stats.append(
            {
                "lo": float(edges[group[0]]),
                "hi": float(edges[group[-1] + 1]),
                "count": float(count),
                "mean_prob": mean_p,
                "mean_label": mean_y,
            }
        )
    return {"ece": float(ece), "bins": bin_stats, "n": int(p.size)}


def cluster_bootstrap_ratio(
    per_cluster: Sequence[tuple[float, float]],
    *,
    seed: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for sum(decisive)/sum(total) resampling clusters (games).

    Used by the §10.1 probe decisive-row fraction, whose rows are clustered
    by game.
    """
    pairs = np.asarray(per_cluster, dtype=np.float64)
    if pairs.ndim != 2 or pairs.shape[0] == 0 or pairs.shape[1] != 2:
        raise ValueError("per_cluster must be a non-empty list of (numerator, denominator)")
    total_num, total_den = float(pairs[:, 0].sum()), float(pairs[:, 1].sum())
    if total_den <= 0:
        raise ValueError("cluster denominators must sum to a positive total")
    rng = np.random.default_rng(seed)
    n = pairs.shape[0]
    indices = rng.integers(0, n, size=(n_resamples, n))
    sampled = pairs[indices].sum(axis=1)  # (n_resamples, 2) over clusters
    ratios = sampled[:, 0] / np.maximum(sampled[:, 1], 1e-12)
    return {
        "ratio": total_num / total_den,
        "lo": float(np.percentile(ratios, 100.0 * alpha / 2.0)),
        "hi": float(np.percentile(ratios, 100.0 * (1.0 - alpha / 2.0))),
        "n_clusters": float(n),
    }
