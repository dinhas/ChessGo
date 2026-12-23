from __future__ import annotations

import json

import pytest

from chessgo.match_runner import MatchSettings, MatchSide, build_match_command, score_interval
from chessgo.selfplay_bridge import (
    SelfPlayWorkerSpec,
    _parse_last_json_line,
    build_selfplay_command,
    make_worker_specs,
)


def test_selfplay_command_and_worker_specs(tmp_path) -> None:
    spec = SelfPlayWorkerSpec(
        binary="/bin/chessgo-selfplay",
        output_dir=tmp_path,
        host="127.0.0.1",
        port=5123,
        model_id=7,
        worker_id=2,
        generation=4,
        seed=99,
        games=3,
        visits=32,
        batch_size=8,
        temperature_plies=10,
        temperature=0.8,
        c_puct=1.4,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        mate_discount=0.97,
        max_plies=120,
    )
    command = build_selfplay_command(spec)
    assert command[0] == "/bin/chessgo-selfplay"
    pairs = {command[i]: command[i + 1] for i in range(1, len(command) - 1, 2)}
    assert pairs["--evaluator"] == "neural"
    assert pairs["--games"] == "3"
    assert pairs["--visits"] == "32"
    assert pairs["--batch"] == "8"
    assert pairs["--temperature"] == "0.8"
    assert pairs["--c-puct"] == "1.4"
    assert pairs["--mate-discount"] == "0.97"
    assert pairs["--worker-id"] == "2"
    assert pairs["--generation"] == "4"
    assert pairs["--port"] == "5123"
    assert pairs["--model-id"] == "7"
    assert pairs["--output-dir"] == str(tmp_path)
    assert pairs["--seed"] == "99"

    specs_a = make_worker_specs(
        binary="sp",
        output_dir=tmp_path,
        host="127.0.0.1",
        port=5000,
        model_id=0,
        generation=1,
        base_seed=1234,
        workers=3,
        games_per_worker=2,
        visits=64,
        batch_size=8,
        temperature_plies=12,
        temperature=1.0,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        max_plies=512,
        timeout_seconds=60.0,
        session_salt=1,
    )
    specs_b = make_worker_specs(
        binary="sp",
        output_dir=tmp_path,
        host="127.0.0.1",
        port=5000,
        model_id=0,
        generation=1,
        base_seed=1234,
        workers=3,
        games_per_worker=2,
        visits=64,
        batch_size=8,
        temperature_plies=12,
        temperature=1.0,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        max_plies=512,
        timeout_seconds=60.0,
        session_salt=1,
    )
    assert [s.seed for s in specs_a] == [s.seed for s in specs_b]
    assert len({s.seed for s in specs_a}) == 3
    assert len({s.seed for s in specs_a}) == 3
    assert all(0 <= s.seed < 2**64 for s in specs_a)
    assert [s.worker_id for s in specs_a] == [0, 1, 2]

    summary = _parse_last_json_line('log line\n{"games": 1, "positions": 20}\n')
    assert summary == {"games": 1, "positions": 20}
    with pytest.raises(RuntimeError):
        _parse_last_json_line("no json here\n")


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
        mate_discount=0.98,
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
    assert pairs["--mate-discount"] == "0.98"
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
