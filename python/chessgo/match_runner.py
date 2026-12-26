"""Run ``chessgo-match`` evaluation matches and summarise results.

Evaluation is strictly separate from training: match results only feed reports
and the promotion gate, never replay targets. ``uniform`` and ``material`` MCTS
opponents are development baselines only.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import featureset_for_planes, planes_for_featureset

VALID_KINDS = ("random", "uniform", "material", "neural")


@dataclass
class MatchSide:
    kind: str = "random"
    visits: int | None = None
    host: str = "127.0.0.1"
    port: int = 0
    model_id: int = 0
    timeout_ms: int = 30000
    # Input featureset of this side's model: 20 (nohistory20, current) or
    # 56 (history56, legacy). Neural sides must set it so chessgo-match
    # encodes positions in the format this side's weights expect — the two
    # sides of an old-vs-new match legitimately differ here. ``None`` sends
    # no flag and the C++ side defaults to nohistory20.
    featureset: int | str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"invalid match opponent kind {self.kind!r}; expected one of {VALID_KINDS}")
        if self.featureset is not None:
            self.featureset = planes_for_featureset(self.featureset)


@dataclass
class MatchSettings:
    games: int = 20
    visits: int = 32
    batch_size: int = 4
    c_puct: float = 1.5
    fpu_reduction: float = 0.15
    fpu_value: float = 0.0
    mate_discount: float = 1.0
    max_plies: int = 512
    opening_plies: int = 4
    seed: int = 1
    swap_colors: bool = True
    details_out: Path | None = None
    timeout_seconds: float | None = 1800.0
    # Optional JSONL starts file (§9.2); colour-swapped pairs share a start.
    starts_file: str = ""


def build_match_command(
    binary: str, candidate: MatchSide, opponent: MatchSide, settings: MatchSettings
) -> list[str]:
    command = [
        str(binary),
        "--games",
        str(int(settings.games)),
        "--visits",
        str(int(settings.visits)),
        "--batch",
        str(int(settings.batch_size)),
        "--c-puct",
        repr(float(settings.c_puct)),
        "--fpu-reduction",
        repr(float(settings.fpu_reduction)),
        "--fpu-value",
        repr(float(settings.fpu_value)),
        "--mate-discount",
        repr(float(settings.mate_discount)),
        "--max-plies",
        str(int(settings.max_plies)),
        "--opening-plies",
        str(int(settings.opening_plies)),
        "--seed",
        str(int(settings.seed)),
        "--candidate",
        candidate.kind,
        "--opponent",
        opponent.kind,
    ]
    if candidate.visits is not None:
        command.extend(["--candidate-visits", str(int(candidate.visits))])
    if opponent.visits is not None:
        command.extend(["--opponent-visits", str(int(opponent.visits))])
    for prefix, side in (("candidate", candidate), ("opponent", opponent)):
        if side.kind == "neural":
            command.extend(
                [
                    f"--{prefix}-host",
                    str(side.host),
                    f"--{prefix}-port",
                    str(int(side.port)),
                    f"--{prefix}-model-id",
                    str(int(side.model_id)),
                    f"--{prefix}-timeout-ms",
                    str(int(side.timeout_ms)),
                ]
            )
            if side.featureset is not None:
                command.extend([f"--{prefix}-featureset", featureset_for_planes(int(side.featureset))])
    if settings.details_out is not None:
        settings.details_out.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--details-out", str(settings.details_out)])
    if not settings.swap_colors:
        command.append("--no-swap-colors")
    if settings.starts_file:
        command.extend(["--starts-file", str(settings.starts_file)])
    return command


def score_interval(wins: int, losses: int, draws: int) -> dict[str, Any]:
    """Score, approximate 95% CI and logistic Elo difference for W/D/L counts."""
    n = wins + losses + draws
    if n <= 0:
        return {"score": 0.0, "score_ci95": [0.0, 0.0], "elo_diff": None}
    score = (wins + 0.5 * draws) / n
    if n > 1:
        variance = (
            wins * (1.0 - score) ** 2
            + losses * (0.0 - score) ** 2
            + draws * (0.5 - score) ** 2
        ) / (n - 1)
        standard_error = math.sqrt(variance / n)
    else:
        standard_error = 0.0
    ci_low = max(0.0, score - 1.96 * standard_error)
    ci_high = min(1.0, score + 1.96 * standard_error)
    elo_diff: float | None
    if 0.0 < score < 1.0:
        elo_diff = -400.0 * math.log10(1.0 / score - 1.0)
    else:
        elo_diff = None
    return {"score": score, "score_ci95": [ci_low, ci_high], "elo_diff": elo_diff}


def paired_candidate_scores(details: list[dict[str, Any]] | None) -> list[float] | None:
    """Per-pair candidate score (0..2 over a colour-swapped pair).

    Match details carry ``game`` and ``candidateResult`` (+1/0/-1); pairs are
    consecutive games (0,1), (2,3), ... sharing a random opening. Returns
    ``None`` when details are missing/incomplete or not paired.
    """
    if not details:
        return None
    by_game: dict[int, float] = {}
    for entry in details:
        if not isinstance(entry, dict) or "game" not in entry or "candidateResult" not in entry:
            return None
        result = int(entry["candidateResult"])
        by_game[int(entry["game"])] = 1.0 if result > 0 else 0.5 if result == 0 else 0.0
    if len(by_game) < 2 or len(by_game) % 2 != 0:
        return None
    if sorted(by_game) != list(range(len(by_game))):
        return None
    return [by_game[i] + by_game[i + 1] for i in range(0, len(by_game), 2)]


def _paired_ci95(pair_scores: list[float]) -> list[float]:
    """95% CI for the mean per-game score from colour-swapped pair sums."""
    n_pairs = len(pair_scores)
    if n_pairs == 0:
        return [0.0, 1.0]
    per_game = [score / 2.0 for score in pair_scores]
    mean = sum(per_game) / n_pairs
    if n_pairs == 1:
        return [0.0, 1.0]
    variance = sum((value - mean) ** 2 for value in per_game) / (n_pairs - 1)
    standard_error = math.sqrt(variance / n_pairs)
    return [max(0.0, mean - 1.96 * standard_error), min(1.0, mean + 1.96 * standard_error)]


def promotion_decision(
    wins: int,
    draws: int,
    losses: int,
    *,
    method: str = "sprt",
    promote_score: float = 0.55,
    promote_min_games: int = 16,
    promote_alpha: float = 0.05,
    promote_beta: float = 0.05,
    paired_scores: list[float] | None = None,
) -> dict[str, Any]:
    """Statistically credible promotion decision for a vs-champion block.

    ``method="sprt"``: Wald sequential probability ratio test on the
    trinomial W/D/L outcome. H0 is score ``p0=0.5`` vs H1 score
    ``p1=promote_score``, holding the draw probability fixed at its
    observed rate (clipped into range), so a win contributes
    ``log((p1 - d/2) / (p0 - d/2))``, a loss contributes the analogous
    loss-probability ratio, and a draw contributes 0. Promotion requires
    the log-likelihood ratio to reach ``log((1-beta)/alpha)`` *and* at
    least ``promote_min_games`` games; crossing the lower boundary
    ``log(beta/(1-alpha))`` rejects. Anything in between is
    ``"continue"`` (not promoted -- the block simply ends inconclusive).
    Distinguishing 55% from 50% at alpha=beta=0.05 needs on the order of
    hundreds of games, which is exactly why the old point-estimate gate
    (score >= 0.55 over >=16 games) could not promote credibly.

    ``method="ci"``: promotion requires ``promote_min_games``, a point
    score >= ``promote_score``, and a 95% CI clearing 0.5 -- using the
    paired colour-swapped CI when pair scores are available, otherwise
    the aggregate score CI.
    """
    wins, draws, losses = int(wins), int(draws), int(losses)
    games = wins + draws + losses
    score = (wins + 0.5 * draws) / games if games else 0.0
    aggregate_ci = score_interval(wins, losses, draws)["score_ci95"]
    paired_ci = _paired_ci95(paired_scores) if paired_scores else None
    result: dict[str, Any] = {
        "method": method,
        "promoted": False,
        "decision": "continue",
        "score": score,
        "games": games,
        "promoteScore": float(promote_score),
        "promoteMinGames": int(promote_min_games),
        "scoreCi95": aggregate_ci,
        "pairedCi95": paired_ci,
        "pairedGames": len(paired_scores) * 2 if paired_scores else 0,
    }
    if method == "ci":
        ci = paired_ci if paired_ci is not None else aggregate_ci
        result["ci95Used"] = ci
        result["lowerCi95"] = ci[0]
        if games < int(promote_min_games):
            result["decision"] = "insufficient_games"
        elif score >= float(promote_score) and ci[0] > 0.5:
            result["promoted"] = True
            result["decision"] = "promote"
        elif ci[1] < 0.5 or score < 0.5:
            result["decision"] = "reject"
        else:
            result["decision"] = "continue"
        return result
    if method != "sprt":
        raise ValueError(f"unknown promotion method {method!r}; expected 'sprt' or 'ci'")
    p0, p1 = 0.5, float(promote_score)
    if not 0.5 < p1 < 1.0:
        raise ValueError("promote_score must be in (0.5, 1) for SPRT promotion")
    if not (0 < promote_alpha < 1 and 0 < promote_beta < 1):
        raise ValueError("promote_alpha/promote_beta must be in (0, 1)")
    # Fixed draw rate under both hypotheses (observed, clipped so the win
    # and loss probabilities stay positive under both p0 and p1).
    draw_rate = draws / games if games else 0.0
    # Win prob under p is p - d/2 > 0 and loss prob 1-p-d/2 > 0 for both
    # hypotheses; d must be < 2*min(p0, p1, 1-p0, 1-p1) = 2*(1-p1) here.
    max_draw = min(0.95, 2.0 * (1.0 - p1) - 1e-9)
    draw_rate = max(0.0, min(float(draw_rate), float(max_draw)))
    win0, win1 = p0 - draw_rate / 2.0, p1 - draw_rate / 2.0
    loss0, loss1 = 1.0 - p0 - draw_rate / 2.0, 1.0 - p1 - draw_rate / 2.0
    llr = 0.0
    if wins:
        llr += wins * math.log(win1 / win0)
    if losses:
        llr += losses * math.log(loss1 / loss0)
    upper = math.log((1.0 - float(promote_beta)) / float(promote_alpha))
    lower = math.log(float(promote_beta) / (1.0 - float(promote_alpha)))
    result.update(
        {
            "llr": llr,
            "sprtUpper": upper,
            "sprtLower": lower,
            "drawRateUsed": draw_rate,
            "alpha": float(promote_alpha),
            "beta": float(promote_beta),
        }
    )
    if games < int(promote_min_games):
        result["decision"] = "insufficient_games"
    elif llr >= upper:
        result["promoted"] = True
        result["decision"] = "promote"
    elif llr <= lower:
        result["decision"] = "reject"
    else:
        result["decision"] = "continue"
    return result


def run_match(
    binary: str,
    candidate: MatchSide,
    opponent: MatchSide,
    settings: MatchSettings,
) -> dict[str, Any]:
    if settings.games <= 0:
        raise ValueError("match games must be positive")
    command = build_match_command(binary, candidate, opponent, settings)
    if settings.details_out is not None:
        try:
            settings.details_out.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=settings.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"match timed out after {settings.timeout_seconds}s") from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"chessgo-match failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    summary: dict[str, Any] | None = None
    for line in reversed(completed.stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            summary = parsed
            break
    if summary is None:
        raise RuntimeError(f"chessgo-match produced no JSON summary; stdout={completed.stdout!r}")

    details: list[dict[str, Any]] = []
    if settings.details_out is not None and settings.details_out.is_file():
        for line in settings.details_out.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                details.append(json.loads(stripped))
    summary = dict(summary)
    summary["score"] = float(summary.get("score", 0.0))
    summary.update(score_interval(int(summary["wins"]), int(summary["losses"]), int(summary["draws"])))
    summary["details"] = details
    summary["candidate"] = {
        "kind": candidate.kind,
        "modelId": candidate.model_id,
        "visits": candidate.visits,
        "featureset": featureset_for_planes(int(candidate.featureset)) if candidate.featureset is not None else None,
    }
    summary["opponent"] = {
        "kind": opponent.kind,
        "modelId": opponent.model_id,
        "visits": opponent.visits,
        "featureset": featureset_for_planes(int(opponent.featureset)) if opponent.featureset is not None else None,
    }
    summary["seed"] = int(settings.seed)
    summary["gamesPerSecond"] = (
        float(summary["games"]) * 1000.0 / float(summary["elapsedMs"])
        if float(summary.get("elapsedMs", 0)) > 0
        else 0.0
    )
    return summary
