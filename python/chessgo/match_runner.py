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

VALID_KINDS = ("random", "uniform", "material", "neural")


@dataclass
class MatchSide:
    kind: str = "random"
    visits: int | None = None
    host: str = "127.0.0.1"
    port: int = 0
    model_id: int = 0
    timeout_ms: int = 30000

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"invalid match opponent kind {self.kind!r}; expected one of {VALID_KINDS}")


@dataclass
class MatchSettings:
    games: int = 20
    visits: int = 32
    batch_size: int = 8
    c_puct: float = 1.5
    max_plies: int = 512
    opening_plies: int = 4
    seed: int = 1
    swap_colors: bool = True
    details_out: Path | None = None
    timeout_seconds: float | None = 1800.0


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
    if settings.details_out is not None:
        settings.details_out.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--details-out", str(settings.details_out)])
    if not settings.swap_colors:
        command.append("--no-swap-colors")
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
    summary["candidate"] = {"kind": candidate.kind, "modelId": candidate.model_id, "visits": candidate.visits}
    summary["opponent"] = {"kind": opponent.kind, "modelId": opponent.model_id, "visits": opponent.visits}
    summary["seed"] = int(settings.seed)
    summary["gamesPerSecond"] = (
        float(summary["games"]) * 1000.0 / float(summary["elapsedMs"])
        if float(summary.get("elapsedMs", 0)) > 0
        else 0.0
    )
    return summary
