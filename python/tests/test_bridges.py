from __future__ import annotations

import pytest

from chessgo.match_runner import MatchSettings, MatchSide, build_match_command, score_interval


def test_match_command_builder_and_score_interval(tmp_path) -> None:
    candidate = MatchSide(
        kind="neural", host="127.0.0.1", port=6000, model_id=0, timeout_ms=12000, visits=12, featureset=56
    )
    opponent = MatchSide(
        kind="neural", host="127.0.0.1", port=6000, model_id=2, timeout_ms=15000, visits=14, featureset="nohistory20"
    )
    settings = MatchSettings(
        games=10,
        visits=16,
        batch_size=4,
        mate_discount=1.0,
        opening_plies=2,
        seed=42,
        swap_colors=False,
        details_out=tmp_path / "details.jsonl",
    )
    command = build_match_command("chessgo-match", candidate, opponent, settings)
    pairs = {command[i]: command[i + 1] for i in range(1, len(command) - 1, 2)}
    assert pairs["--games"] == "10"
    assert pairs["--visits"] == "16"
    assert pairs["--batch"] == "4"
    assert pairs["--mate-discount"] == "1.0"
    assert pairs["--opening-plies"] == "2"
    assert pairs["--seed"] == "42"
    assert pairs["--candidate"] == "neural"
    assert pairs["--opponent"] == "neural"
    assert pairs["--candidate-port"] == "6000"
    assert pairs["--candidate-model-id"] == "0"
    assert pairs["--candidate-timeout-ms"] == "12000"
    assert pairs["--opponent-model-id"] == "2"
    assert pairs["--opponent-timeout-ms"] == "15000"
    assert pairs["--candidate-featureset"] == "history56"
    assert pairs["--opponent-featureset"] == "nohistory20"
    assert pairs["--details-out"] == str(tmp_path / "details.jsonl")
    assert "--no-swap-colors" in command
    assert pairs["--candidate-visits"] == "12" and pairs["--opponent-visits"] == "14"

    with pytest.raises(ValueError):
        MatchSide(kind="stockfish")

    symmetric = score_interval(5, 5, 0)
    assert symmetric["score"] == pytest.approx(0.5)
    assert symmetric["elo_diff"] == pytest.approx(0.0)
    assert symmetric["score_ci95"][0] < 0.5 < symmetric["score_ci95"][1]
    perfect = score_interval(10, 0, 0)
    assert perfect["score"] == 1.0
    assert perfect["elo_diff"] is None
    assert score_interval(0, 0, 0)["elo_diff"] is None
    # Score formula counts draws as half a point.
    assert score_interval(2, 1, 3)["score"] == pytest.approx((2 + 1.5) / 6)
