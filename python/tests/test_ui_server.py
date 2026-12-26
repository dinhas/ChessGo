"""UI backend tests against the stdlib fake UCI engine (no C++ binary needed).

These exercise the full plumbing — REST endpoints, authoritative
legalmoves/fen/status sync, human move + bot reply, undo, resign,
bot-vs-bot loop, terminal FENs, and batch-match error reporting — without
proving anything about the real binary (that is test_uci_smoke's job).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from chessgo.ui_server import (  # noqa: E402
    GameConfig,
    GameSession,
    IllegalMoveError,
    ModelRegistry,
    UciClient,
    build_engine_command,
    create_app,
)

FAKE_UCI = Path(__file__).with_name("fake_uci.py")
MATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


def make_client(match_binary: str = "/nonexistent/chessgo-match") -> TestClient:
    app = create_app(uci_binary=str(FAKE_UCI), match_binary=match_binary)
    return TestClient(app)


def wait_for_state(client: TestClient, predicate, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    state: dict = {}
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if predicate(state):
            return state
        time.sleep(0.05)
    raise AssertionError(f"state never satisfied predicate; last state: {state}")


def test_health_and_models() -> None:
    with make_client() as client:
        health = client.get("/api/health").json()
        assert health["ok"] is True
        assert health["engine"]["found"] is True
        assert health["match"]["found"] is False  # deliberately missing path
        models = client.get("/api/models").json()
        assert "checkpoints" in models and "registered" in models
        state = client.get("/api/state").json()
        assert state["started"] is False


def test_human_white_move_bot_replies_and_undo() -> None:
    with make_client() as client:
        resp = client.post(
            "/api/new-game",
            json={"mode": "human", "human_color": "white", "black_model": "material", "visits_black": 16},
        )
        assert resp.status_code == 200, resp.text
        state = resp.json()
        assert state["started"] is True
        assert state["fen"].startswith("rnbqkbnr/pppppppp/")
        assert len(state["legals"]) == 20
        assert "e2e4" in state["legals"]
        assert state["can_human_move"] is True

        # Illegal move rejected by the authoritative C++-sourced legal list.
        bad = client.post("/api/move", json={"uci": "e2e5"})
        assert bad.status_code == 400
        assert "illegal" in bad.json()["detail"].lower()

        resp = client.post("/api/move", json={"uci": "e2e4"})
        assert resp.status_code == 200, resp.text

        state = wait_for_state(client, lambda s: s["history_uci"] == ["e2e4", "e7e5"])
        assert state["side_to_move"] == "white"
        assert state["can_human_move"] is True
        # Fake engine reports cp 42 for the side to move (black) -> white eval -42.
        assert state["eval_cp_white"] == -42
        assert state["eval_history"] == [{"ply": 2, "cp": -42}]

        state = client.post("/api/undo", json={}).json()
        assert state["history_uci"] == []
        assert len(state["legals"]) == 20
        assert state["can_human_move"] is True


def test_bot_white_human_black_and_resign() -> None:
    with make_client() as client:
        resp = client.post(
            "/api/new-game",
            json={"mode": "human", "human_color": "black", "white_model": "material", "visits_white": 16},
        )
        assert resp.status_code == 200, resp.text
        # Bot (white) moves first.
        state = wait_for_state(client, lambda s: s["history_uci"] == ["e2e4"])
        assert state["can_human_move"] is True
        assert state["eval_cp_white"] == 42

        resp = client.post("/api/move", json={"uci": "e7e5"})
        assert resp.status_code == 200, resp.text
        state = client.post("/api/resign").json()
        assert state["result"] == {"winner": "white", "reason": "resignation", "title": "white wins — black resigned"}


def test_terminal_fen_loads_as_checkmate() -> None:
    with make_client() as client:
        resp = client.post(
            "/api/new-game",
            json={
                "mode": "human",
                "human_color": "white",
                "black_model": "material",
                "start_fen": MATE_FEN,
            },
        )
        assert resp.status_code == 200, resp.text
        state = resp.json()
        assert state["status"] == "checkmate"
        assert state["legals"] == []
        assert state["result"]["winner"] == "black"
        assert state["result"]["reason"] == "checkmate"
        assert state["can_human_move"] is False


def test_bot_vs_bot_loop_plays_and_stops() -> None:
    with make_client() as client:
        resp = client.post(
            "/api/new-game",
            json={
                "mode": "bot-vs-bot",
                "white_model": "material",
                "black_model": "material",
                "visits_white": 16,
                "visits_black": 16,
                "speed_ms": 0,
            },
        )
        assert resp.status_code == 200, resp.text
        state = wait_for_state(client, lambda s: len(s["history_uci"]) >= 4, timeout=20.0)
        assert state["history_uci"][:2] == ["e2e4", "e7e5"]
        resp = client.post("/api/bot-control", json={"action": "stop"})
        assert resp.status_code == 200
        stopped = resp.json()
        history_len = len(stopped["history_uci"])
        time.sleep(0.3)
        later = client.get("/api/state").json()
        assert len(later["history_uci"]) == history_len  # loop really stopped


def test_match_missing_binary_reports_error() -> None:
    with make_client() as client:
        resp = client.post("/api/match", json={"games": 2, "candidate_visits": 8, "opponent_visits": 8})
        assert resp.status_code == 202, resp.text
        deadline = time.monotonic() + 15.0
        job: dict = {}
        while time.monotonic() < deadline:
            job = client.get("/api/match").json()
            if not job["running"]:
                break
            time.sleep(0.05)
        assert job["running"] is False
        assert job["error"] and "chessgo-match binary not found" in job["error"]


def test_websocket_connects_and_resyncs() -> None:
    # Regression: the /ws handler's `ws: WebSocket` annotation must resolve
    # from module globals (future-annotations + function-local import made
    # FastAPI close every connection pre-accept -> uvicorn 403).
    with make_client() as client:
        with client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "state"
            assert first["state"]["started"] is False
            second = ws.receive_json()
            assert second["type"] == "match"
            ws.send_text("resync")
            third = ws.receive_json()
            assert third["type"] == "state"


def test_new_game_during_bot_search_discards_stale_move(monkeypatch) -> None:
    # Regression: starting a new game while the bot is mid-search used to
    # (a) block ~10s joining the bot thread under the session lock and
    # (b) let the stale thread apply its move to the new game, syncing
    # against engines the new game had already closed ("engine not running").
    events: list[dict] = []
    session = GameSession(
        registry=ModelRegistry(None),
        uci_binary=str(FAKE_UCI),
        emit=events.append,
    )
    original_engine_for = GameSession._engine_for

    def slow_engine_for(self, color):
        client = original_engine_for(self, color)
        original_go = client.go

        def slow_go(*args, **kwargs):
            time.sleep(2.0)
            return original_go(*args, **kwargs)

        client.go = slow_go  # instance attribute shadows the method
        return client

    monkeypatch.setattr(GameSession, "_engine_for", slow_engine_for)
    try:
        # Human plays black: the bot (white) moves first and is mid-search.
        session.new_game(
            GameConfig(mode="human", human_color="black", white_model="material", visits_white=16)
        )
        time.sleep(0.3)  # let the bot thread enter its slow search
        started = time.monotonic()
        session.new_game(
            GameConfig(mode="human", human_color="white", black_model="material", visits_black=16)
        )
        elapsed = time.monotonic() - started
        time.sleep(2.5)  # let any stale thread wake up and (not) act
        errors = [event for event in events if event.get("type") == "error"]
        assert errors == [], errors
        assert elapsed < 8.0, f"new_game blocked {elapsed:.1f}s on the old bot thread"
        snapshot = session.snapshot()
        assert snapshot["history_uci"] == []
        assert snapshot["can_human_move"] is True
    finally:
        session.close()


def test_build_engine_command_passes_featureset() -> None:
    legacy = build_engine_command("eng", model_id=3, port=5000, featureset=56)
    assert legacy[legacy.index("--featureset") + 1] == "history56"
    assert legacy[legacy.index("--mate-discount") + 1] == "1.0"
    current = build_engine_command("eng", model_id=4, port=5000, featureset="nohistory20")
    assert current[current.index("--featureset") + 1] == "nohistory20"
    # No featureset known -> no flag (C++ defaults to nohistory20).
    assert "--featureset" not in build_engine_command("eng", model_id=5, port=5000)
    # Material placeholder never gets neural flags.
    assert build_engine_command("eng", model_id=None) == ["eng"]


def test_registry_reads_featureset_from_checkpoint(tmp_path) -> None:
    from chessgo.model import ModelConfig
    from chessgo.trainer import TrainConfig, Trainer

    registry = ModelRegistry(None)
    tiny = dict(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    for planes in (20, 56):
        trainer = Trainer(ModelConfig(input_planes=planes, **tiny), TrainConfig(), device="cpu", seed=1)
        path = tmp_path / f"ckpt{planes}.pt"
        trainer.save_checkpoint(path, generation=1)
        assert registry.featureset_for_path(str(path)) == planes
    assert registry.featureset_for_path("material") is None
    assert registry.featureset_for_path(None) is None


def test_registry_masks_unseen_planes_only_for_finalstockfish(tmp_path) -> None:
    # finalstockfish.pt was trained with FEN counters "0 1" and no history, so
    # planes 17-19 were always zero; the UI must mask them for that checkpoint
    # only (other checkpoints in the same head-to-head match stay untouched).
    class FakeModel:
        def __init__(self, planes: int) -> None:
            self.input_planes = planes

    class FakeServer:
        def __init__(self, planes: int = 20) -> None:
            self.planes = planes
            self.masks: dict[int, tuple[int, ...]] = {}

        def register_checkpoint(self, model_id, path):
            return FakeModel(self.planes)

        def set_zero_planes(self, model_id, planes) -> None:
            self.masks[int(model_id)] = tuple(planes)

        def model_input_planes(self, model_id) -> int:
            return self.planes

    server = FakeServer()
    registry = ModelRegistry(server)
    ids = {}
    for name in ("finalstockfish.pt", "other.pt"):
        path = tmp_path / name
        path.write_bytes(b"stub")
        ids[name] = registry.register(str(path))
    assert server.masks == {ids["finalstockfish.pt"]: (17, 18, 19)}
    entries = {entry["label"]: entry for entry in registry.registered()}
    assert entries["finalstockfish.pt"]["zero_planes"] == [17, 18, 19]
    assert entries["other.pt"]["zero_planes"] == []

    # Startup path (--model-a/--model-b via note_model) applies the same mask.
    server2 = FakeServer()
    registry2 = ModelRegistry(server2)
    registry2.note_model(7, str(tmp_path / "finalstockfish.pt"), FakeModel(20))
    assert server2.masks == {7: (17, 18, 19)}

    # A 56-plane file that happens to share the name is never masked.
    server3 = FakeServer(planes=56)
    registry3 = ModelRegistry(server3)
    registry3.note_model(9, str(tmp_path / "finalstockfish.pt"), FakeModel(56))
    assert server3.masks == {}


def test_registry_masks_stockfish_eval_checkpoints_by_source(tmp_path, monkeypatch) -> None:
    # Retrains of the same Stockfish-eval pool downloaded under a new name
    # (e.g. dec23.pt) carry the pool in extra.source and need the same mask.
    from chessgo.ui_server import zero_planes_for_checkpoint

    source = "dddddfdssaer/chess-stockfish (from Lichess/chess-position-evaluations)"
    assert zero_planes_for_checkpoint("models/dec23.pt", 20, source) == (17, 18, 19)
    assert zero_planes_for_checkpoint("models/dec23.pt", 20, "some/human-games") is None
    assert zero_planes_for_checkpoint("models/dec23.pt", 56, source) is None
    assert zero_planes_for_checkpoint("models/finalstockfish.pt", 20, "") == (17, 18, 19)
    # RL session checkpoints (gen_<n>_step_<n>.pt) trained with history planes
    # active are exempt from the legacy SL mask.
    assert (
        zero_planes_for_checkpoint(
            "state/checkpoints/gen_000012_step_034000.pt", 20, source
        )
        is None
    )

    class FakeModel:
        input_planes = 20

    class FakeServer:
        def __init__(self) -> None:
            self.masks: dict[int, tuple[int, ...]] = {}

        def register_checkpoint(self, model_id, path):
            return FakeModel()

        def set_zero_planes(self, model_id, planes) -> None:
            self.masks[int(model_id)] = tuple(planes)

        def model_input_planes(self, model_id) -> int:
            return 20

    monkeypatch.setattr(
        "chessgo.ui_server._checkpoint_source",
        lambda path: "dddddfdssaer/chess-stockfish (from Lichess/chess-position-evaluations)",
    )
    server = FakeServer()
    registry = ModelRegistry(server)
    path = tmp_path / "dec23.pt"
    path.write_bytes(b"stub")
    model_id = registry.register(str(path))
    assert server.masks == {model_id: (17, 18, 19)}


def test_uci_client_rejects_illegal_position_line() -> None:
    client_engine = UciClient([sys.executable, str(FAKE_UCI)], name="fake-test")
    try:
        client_engine.handshake()
        fen, legals, status = client_engine.sync_position(None, ["e2e4"])
        assert fen.startswith("rnbqkbnr/")
        assert "e7e5" in legals
        assert status == "playing"
        with pytest.raises(IllegalMoveError):
            client_engine.sync_position(None, ["e2e5"])
    finally:
        client_engine.close()
