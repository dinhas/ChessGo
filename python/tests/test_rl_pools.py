"""Pool manager (§5.2), replay reserved writer (§5.1), config §11 fields, probe aggregation (§10.1)."""

import json

import numpy as np
import pytest

from chessgo.config import load_config
from chessgo.replay import make_synthetic_shard, read_replay_shard
from chessgo.rl_pools import PoolManager, entry_is_black_to_move


def _write_pool(tmp_path, entries, name="starts_type_2.jsonl"):
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    return path


def _entries(count=6):
    return [
        {
            "start_fen": None,
            "prefix_moves": ["e2e4", "e7e5"][: i % 3],
            "expected_fen": None,
            "type": 2,
            "source": f"src:{i}",
        }
        for i in range(count)
    ]


def test_pool_draw_is_sequential_without_replacement(tmp_path):
    _write_pool(tmp_path, _entries(6))
    manager = PoolManager(tmp_path)
    rng = np.random.default_rng(0)
    first = manager.draw(2, 2, rng, explore_fraction=0.0)
    second = manager.draw(2, 2, rng, explore_fraction=0.0)
    assert [e["pool_index"] for e in first] == [0, 1]
    assert [e["pool_index"] for e in second] == [2, 3]
    assert manager.cursors[2] == 4
    assert manager.to_state() == {"2": 4}


def test_pool_draw_wraps_at_end(tmp_path):
    _write_pool(tmp_path, _entries(3))
    manager = PoolManager(tmp_path, cursors={"2": 2})
    drawn = manager.draw(2, 3, np.random.default_rng(0), explore_fraction=0.0)
    assert [e["pool_index"] for e in drawn] == [2, 0, 1]


def test_pool_explore_flags_synthesized_for_types_2_to_6(tmp_path):
    _write_pool(tmp_path, _entries(10))
    manager = PoolManager(tmp_path)
    drawn = manager.draw(2, 10, np.random.default_rng(3), explore_fraction=0.2)
    assert sum(1 for e in drawn if e["explore"]) == 2


def test_pool_materialize_writes_worker_file(tmp_path):
    _write_pool(tmp_path, _entries(4))
    manager = PoolManager(tmp_path)
    out = manager.materialize(2, 3, tmp_path / "worker" / "starts.jsonl", np.random.default_rng(0))
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert all(line["type"] == 2 for line in lines)
    assert manager.materialize(0, 3, tmp_path / "x.jsonl", np.random.default_rng(0)) is None


def test_entry_side_to_move_parity():
    assert entry_is_black_to_move({"expected_fen": "8/8/8/8/8/8/8/8 b - - 0 1"}) is True
    assert entry_is_black_to_move({"start_fen": "8/8/8/8/8/8/8/8 b - - 0 1", "prefix_moves": ["a1a2"]}) is False
    assert entry_is_black_to_move({"start_fen": None, "prefix_moves": ["e2e4"]}) is True
    assert entry_is_black_to_move({"start_fen": None, "prefix_moves": ["e2e4", "e7e5"]}) is False


def test_replay_reserved_writer_roundtrip(tmp_path):
    path = tmp_path / "typed.cgr"
    make_synthetic_shard(path, 4, seed=1, reserved=3)
    _, records = read_replay_shard(path)
    assert set(np.unique(records["reserved"]).tolist()) == {3}
    with pytest.raises(ValueError, match="reserved"):
        make_synthetic_shard(tmp_path / "bad.cgr", 2, seed=1, reserved=8)


def test_config_v3_defaults_preserve_legacy():
    config = load_config("configs/mini_smoke.yaml")
    assert config.target_global_steps == 0
    assert config.eval.gates_mode == "legacy"
    assert config.state.pool_epoch == 0
    assert config.selfplay.games_by_type == {}
    assert config.selfplay.starts_dir == ""


def test_config_v3_validation_rejects_bad_fields():
    with pytest.raises(ValueError, match="games_by_type"):
        load_config(
            "configs/mini_smoke.yaml",
            {"selfplay.games_by_type": {"bogus": 1}},
        )
    with pytest.raises(ValueError, match="look_steps"):
        load_config(
            "configs/mini_smoke.yaml",
            {"eval.look_steps": [10, 10]},
        )
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(
            "configs/mini_smoke.yaml",
            {"train.quota_sl_general": 0.5},
        )
    with pytest.raises(ValueError, match="anchor_checkpoint"):
        load_config("configs/rl_v3_kaggle.yaml")


def test_probe_aggregation_and_gates():
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "rl_probe", Path(__file__).resolve().parents[1] / "scripts" / "rl_probe.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["rl_probe"] = module
    spec.loader.exec_module(module)

    def entry(reason, result, adjudicated, plies, records):
        return {"reason": reason, "result": result, "adjudicated": adjudicated, "plies": plies, "records": records}

    entries = (
        [entry("checkmate", 1, False, 40, 100)] * 6
        + [entry("threefold_repetition", 0, False, 20, 50)] * 2
        + [entry("adjudication_cap", 0, True, 512, 512)] * 2
    )
    stats = module.aggregate_type(entries)
    assert stats["games"] == 10
    assert stats["matePct"] == pytest.approx(0.6)
    assert stats["decidedPct"] == pytest.approx(0.6)
    assert stats["capPct"] == pytest.approx(0.2)
    assert stats["repetitionBefore30Pct"] == pytest.approx(0.2)
    assert stats["medianMatingPlies"] == 40

    # main() argument wiring regression: a missing config must surface as a
    # file error from load_config, not AttributeError on argparse dest.
    with pytest.raises(FileNotFoundError):
        module.main(["--config", "/nonexistent/rl_v3.yaml"])

    per_type = {str(t): module.aggregate_type(entries) for t in range(7)}
    gates = module.evaluate_probe_gates(per_type, {"ratio": 0.5, "lo": 0.4, "hi": 0.6})
    names = {g["name"]: g["pass"] for g in gates["gates"]}
    assert names["mate_conversion"] is True
    assert names["repetition30_type4"] is False
    assert gates["pass"] is False
