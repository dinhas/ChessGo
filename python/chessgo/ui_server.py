"""Local web UI backend: FastAPI front-end over the real chessgo-uci engine.

One active game at a time (this is a local single-user tool). The browser
never decides chess rules: every position is sent to a ``chessgo-uci``
subprocess (backed by the in-process CGN1 ``InferenceServer``) and legal
moves / FEN / game status come back from C++ via the ``legalmoves`` /
``fen`` / ``status`` extension queries. C++ stays authoritative for encoding,
legality and terminal classification, exactly as everywhere else in Chessgo.

Modes:
- ``human``: you play one colour, the bot (a registered checkpoint or
  MCTS-only material evaluation) plays the other.
- ``bot-vs-bot``: two engines (optionally two different checkpoints through
  one inference server, or an ``"mcts_only"`` side with no neural net) play
  a live, watchable game.
- Batch matches run headless through ``chessgo-match`` (see match_runner)
  and report the aggregate score/CI/Elo summary.

See docs/ui.md for run instructions.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
TERMINAL_STATUSES = {
    "checkmate",
    "stalemate",
    "insufficient_material",
    "fifty_move_rule",
    "threefold_repetition",
}

LOGGER = logging.getLogger("chessgo.ui_server")

# Per-side model selectors that mean "no neural net": chessgo-uci runs its
# built-in MaterialEvaluator under plain MCTS — the Play UI's "MCTS only"
# mode. "material" is the legacy spelling; None (JSON null) means the same,
# and batch matches map it to a `material` MatchSide (chessgo-match).
MCTS_ONLY = "mcts_only"
_NO_MODEL_VALUES = frozenset({"", "material", MCTS_ONLY})


def _is_no_model(path: str | None) -> bool:
    return path is None or str(path).strip().lower() in _NO_MODEL_VALUES

try:  # pydantic ships with fastapi; models must live at module level for FastAPI
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - ui_server is unusable without the web stack anyway
    BaseModel = object  # type: ignore[assignment,misc]

try:  # likewise: with `from __future__ import annotations`, FastAPI resolves the
    # websocket handler's `ws: WebSocket` annotation from MODULE globals — a
    # function-local import makes get_type_hints fail and the route silently
    # closes every connection (403 in uvicorn) without entering the handler.
    from fastapi import WebSocket
except ImportError:  # pragma: no cover
    WebSocket = Any  # type: ignore[assignment,misc]


class NewGameRequest(BaseModel):
    mode: str = "human"
    human_color: str = "white"
    white_model: str | None = None
    black_model: str | None = None
    visits_white: int = 200
    visits_black: int = 200
    start_fen: str | None = None
    speed_ms: int = 800


class MoveRequest(BaseModel):
    uci: str


class UndoRequest(BaseModel):
    plies: int | None = None


class BotControlRequest(BaseModel):
    action: str  # pause | resume | stop
    paused: bool | None = None


class MatchRequest(BaseModel):
    candidate_model: str | None = None
    opponent_model: str | None = None
    candidate_visits: int = 32
    opponent_visits: int = 32
    games: int = 20
    seed: int = 1
    swap_colors: bool = True


class UciError(RuntimeError):
    """The engine subprocess died, timed out, or answered gibberish."""


class IllegalMoveError(UciError):
    """C++ rejected a move/FEN (``info string error: ...``)."""


def _default_binary(env_var: str, name: str) -> str | None:
    env_value = os.environ.get(env_var)
    if env_value:
        return env_value
    executable = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        REPO_ROOT / "build" / executable,
        REPO_ROOT / "build" / "Release" / executable,
        REPO_ROOT / "build" / "Debug" / executable,
        REPO_ROOT / "build" / "bin" / executable,
        REPO_ROOT / executable,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def default_uci_binary() -> str | None:
    return _default_binary("CHESSGO_UCI", "chessgo-uci")


def default_match_binary() -> str | None:
    return _default_binary("CHESSGO_MATCH", "chessgo-match")


def _argv0(binary: str) -> list[str]:
    # Test/demo fake engines are stdlib Python scripts; real binaries run directly.
    if Path(str(binary)).suffix == ".py":
        return [sys.executable, str(binary)]
    return [str(binary)]


_INFO_SCORE_RE = re.compile(r"\bscore cp (-?\d+)")
_INFO_NODES_RE = re.compile(r"\bnodes (\d+)")


class UciClient:
    """One chessgo-uci subprocess with a reader thread and request lock."""

    def __init__(self, command: list[str], name: str = "engine", timeout: float = 30.0):
        self.name = name
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: list[str] = []
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as error:
            raise UciError(f"could not launch engine {command!r}: {error}") from error
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._reader = threading.Thread(target=self._read_stdout, name=f"uci-{name}", daemon=True)
        self._reader.start()
        if self._proc.stderr is not None:
            threading.Thread(target=self._read_stderr, name=f"uci-{name}-stderr", daemon=True).start()

    # -- plumbing ---------------------------------------------------------
    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._lines.put(line.rstrip("\r\n"))
        finally:
            self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                stripped = line.rstrip("\r\n")
                if stripped:
                    LOGGER.warning("[%s] %s", self.name, stripped)
                self._stderr_tail.append(stripped)
                del self._stderr_tail[:-20]
        except (OSError, ValueError):
            pass

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def _send(self, line: str) -> None:
        if not self.alive:
            raise UciError(f"engine '{self.name}' is not running (stderr: {self._stderr_tail[-3:]})")
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise UciError(f"engine '{self.name}' closed its stdin: {error}") from error

    def _next_line(self, deadline: float, description: str) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise UciError(f"timed out waiting for {description} from engine '{self.name}'")
        try:
            line = self._lines.get(timeout=remaining)
        except queue.Empty:
            raise UciError(f"timed out waiting for {description} from engine '{self.name}'") from None
        if line is None:
            raise UciError(
                f"engine '{self.name}' exited (code {self._proc.poll()}) while waiting for "
                f"{description}; stderr tail: {self._stderr_tail[-3:]}"
            )
        return line

    def _wait_for(self, predicate: Callable[[str], bool], description: str, error_lines: list[str] | None = None) -> str:
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._next_line(deadline, description)
            if line.startswith("info string error") and error_lines is not None:
                error_lines.append(line)
                continue
            if predicate(line):
                return line

    # -- UCI + Chessgo extension queries ----------------------------------
    def handshake(self) -> None:
        with self._lock:
            self._send("uci")
            self._wait_for(lambda l: l == "uciok", "uciok")
            self._send("isready")
            self._wait_for(lambda l: l == "readyok", "readyok")

    def sync_position(self, start_fen: str | None, moves: list[str]) -> tuple[str, list[str], str]:
        """Set the position and return (fen, legal_uci_moves, status) from C++.

        Raises IllegalMoveError when C++ rejects the position line. A binary
        without the extension commands simply never replies to ``legalmoves``
        and this raises UciError on timeout with a rebuild hint.
        """
        with self._lock:
            if start_fen:
                command = f"position fen {start_fen}"
            else:
                command = "position startpos"
            if moves:
                command += " moves " + " ".join(moves)
            self._send(command)
            self._send("legalmoves")
            errors: list[str] = []
            try:
                legals_line = self._wait_for(
                    lambda l: l.startswith("legalmoves:"), "legalmoves reply", errors
                )
            except UciError as error:
                if errors:
                    raise IllegalMoveError(errors[0].removeprefix("info string error: ").strip()) from error
                raise UciError(
                    f"{error} — is this a current chessgo-uci build with the "
                    "legalmoves/fen/status extension commands? Rebuild from current source."
                ) from error
            if errors:
                # Error arrived but a (stale-position) legals reply followed.
                raise IllegalMoveError(errors[0].removeprefix("info string error: ").strip())
            legals = legals_line.split(":", 1)[1].split()
            self._send("fen")
            fen_line = self._wait_for(lambda l: l.startswith("fen:"), "fen reply")
            fen = fen_line.split(":", 1)[1].strip()
            self._send("status")
            status_line = self._wait_for(lambda l: l.startswith("status:"), "status reply")
            status = status_line.split(":", 1)[1].strip()
            return fen, legals, status

    def go(self, nodes: int | None = None, movetime_ms: int | None = None) -> dict[str, Any]:
        """Run one search; return bestmove plus parsed info (cp is side-to-move relative)."""
        with self._lock:
            if nodes:
                self._send(f"go nodes {int(nodes)}")
            elif movetime_ms:
                self._send(f"go movetime {int(movetime_ms)}")
            else:
                self._send("go")
            deadline = time.monotonic() + max(self.timeout, 60.0)
            cp: int | None = None
            searched_nodes: int | None = None
            while True:
                line = self._next_line(deadline, "bestmove")
                if line.startswith("info ") and "score cp" in line:
                    match = _INFO_SCORE_RE.search(line)
                    if match:
                        cp = int(match.group(1))
                    match = _INFO_NODES_RE.search(line)
                    if match:
                        searched_nodes = int(match.group(1))
                elif line.startswith("bestmove "):
                    return {
                        "bestmove": line.split()[1],
                        "cp_side_to_move": cp,
                        "nodes": searched_nodes,
                    }

    def stop_search(self) -> None:
        try:
            self._send("stop")
        except UciError:
            pass

    def close(self) -> None:
        if not self.alive:
            return
        try:
            self._send("quit")
        except UciError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def build_engine_command(
    binary: str,
    *,
    model_id: int | None,
    host: str = "127.0.0.1",
    port: int = 0,
    # Default 4 leaves per neural RPC. Mirrors play_uci.py's --batch default.
    batch_size: int = 4,
    featureset: int | str | None = None,
    mate_discount: float = 1.0,
) -> list[str]:
    """Material placeholder when model_id is None, else neural via CGN1 (mirrors play_uci.py).

    ``featureset`` (20/nohistory20 or 56/history56) selects the C++ encoder
    for this side's model; the two sides of an old-vs-new game differ here.
    """
    if model_id is None:
        return _argv0(binary)
    # Keep flag spelling in sync with python/scripts/play_uci.py:build_uci_command.
    command = _argv0(binary) + [
        "--evaluator", "neural",
        "--host", host,
        "--port", str(int(port)),
        "--model-id", str(int(model_id)),
        "--timeout-ms", "30000",
        "--batch", str(int(batch_size)),
        "--c-puct", "1.5",
        "--fpu-reduction", "0.15",
        "--fpu-value", "0.0",
        "--mate-discount", repr(float(mate_discount)),
    ]
    if featureset is not None:
        from .constants import featureset_for_planes, planes_for_featureset

        command += ["--featureset", featureset_for_planes(planes_for_featureset(featureset))]
    return command


# Train/play feature alignment for one specific checkpoint: finalstockfish.pt
# was trained on Lichess-evaluation FENs exported with counters "0 1" and no
# move history, so planes 17 (halfmove>=50), 18 (twofold) and 19 (halfmove
# thermometer + threefold bit) were always zero in training. In real games
# those planes activate — inputs the network never saw. When this exact
# checkpoint is served through the UI, force those planes back to zero so
# play-time inputs match training-time inputs. Filename-scoped on purpose:
# no other checkpoint (and no training/self-play path) is affected.
FINALSTOCKFISH_FILENAME = "finalstockfish.pt"
FINALSTOCKFISH_ZERO_PLANES: tuple[int, ...] = (17, 18, 19)


def zero_planes_for_checkpoint(
    path: str, planes: int | None, source: str = ""
) -> tuple[int, ...] | None:
    """Planes to mask for ``path`` in the UI, or None for ordinary serving.

    Metadata-first (RL v3 §4.3, shared ``checkpoint_mask`` helper): when the
    checkpoint file is readable and carries ``inference_zero_planes`` (even
    ``[]``), that declared mask wins — e.g. an RL-fine-tuned ``best.pt`` is
    never masked. Otherwise the legacy rule applies: 20-plane checkpoints
    trained on the Lichess Stockfish-eval pool (FEN counters fixed at
    ``0 1``), identified by filename (``finalstockfish.pt``) or by checkpoint
    provenance (``extra.source`` naming
    ``Lichess/chess-position-evaluations`` — e.g. retrains downloaded as
    ``dec23.pt`` from the same imported shards).
    """
    from .checkpoint_mask import declared_mask, is_rl_session_checkpoint, legacy_mask

    try:
        from .trainer import read_checkpoint_metadata

        metadata = read_checkpoint_metadata(path)
    except Exception:  # noqa: BLE001 - unreadable/stub paths use caller params
        metadata = None
    # Declared metadata wins; without a declaration the caller-supplied
    # (planes, source) legacy rule governs (preserves this helper's pure
    # parameter semantics for existing callers/tests). RL session
    # checkpoints (gen_<n>_step_<n>.pt) are exempt from the legacy rule:
    # they were fine-tuned with history planes active (history_unmask).
    declared = declared_mask(metadata)
    if declared is not None:
        return declared or None
    if is_rl_session_checkpoint(path):
        return None
    legacy = legacy_mask(path, planes, source)
    return legacy or None


def _checkpoint_source(path: str) -> str:
    """``extra.source`` from checkpoint metadata, or "" when unreadable."""
    try:
        from .trainer import read_checkpoint_metadata

        metadata = read_checkpoint_metadata(path)
    except Exception:  # noqa: BLE001 - mask decision falls back to filename only
        return ""
    extra = metadata.get("extra") or {}
    return str(extra.get("source") or "") if isinstance(extra, dict) else ""


class ModelRegistry:
    """Checkpoint path -> inference model_id, backed by one InferenceServer.

    Each registered model also records its input featureset width (20 or 56
    planes), read back from the loaded network, so the engine process for a
    side can be launched with the matching C++ encoder — this is what lets a
    legacy 56-plane checkpoint play a current 20-plane checkpoint.
    """

    def __init__(self, server: Any | None):
        self.server = server
        self._by_path: dict[str, int] = {}
        self._labels: dict[int, str] = {}
        self._featuresets: dict[int, int] = {}
        self._zero_planes: dict[int, tuple[int, ...]] = {}
        self._next_id = 0
        self._lock = threading.Lock()

    def _server_planes(self, model_id: int, model: Any | None = None) -> int | None:
        planes = getattr(model, "input_planes", None)
        if planes is None and model is not None:
            planes = getattr(getattr(model, "config", None), "input_planes", None)
        if planes is None and self.server is not None:
            probe = getattr(self.server, "model_input_planes", None)
            if callable(probe):
                try:
                    planes = probe(model_id)
                except Exception:  # noqa: BLE001 - a fake/minimal server may not know
                    planes = None
        return int(planes) if planes is not None else None

    def _apply_checkpoint_mask(self, model_id: int, path: str, planes: int | None) -> None:
        """Apply the Stockfish-pool train/play plane alignment, if any."""
        source = (
            ""
            if Path(str(path)).name.lower() == FINALSTOCKFISH_FILENAME
            else _checkpoint_source(path)
        )
        mask = zero_planes_for_checkpoint(path, planes, source)
        if mask is None:
            return
        self._zero_planes[int(model_id)] = mask
        setter = getattr(self.server, "set_zero_planes", None) if self.server is not None else None
        if callable(setter):
            setter(int(model_id), mask)

    def note_model(self, model_id: int, path: str, model: Any | None = None) -> None:
        """Record an already-registered model (startup --model-a/--model-b)."""
        resolved = str(Path(str(path)).expanduser())
        with self._lock:
            self._by_path[resolved] = int(model_id)
            self._labels[int(model_id)] = Path(resolved).name
            planes = self._server_planes(int(model_id), model)
            if planes is not None:
                self._featuresets[int(model_id)] = planes
            self._apply_checkpoint_mask(int(model_id), resolved, planes)
            self._next_id = max(self._next_id, int(model_id) + 1)

    def featureset_for_id(self, model_id: int | None) -> int | None:
        if model_id is None:
            return None
        with self._lock:
            return self._featuresets.get(int(model_id))

    def featureset_for_path(self, path: str | None) -> int | None:
        """Registered planes for a path, else read from the checkpoint file."""
        if _is_no_model(path):
            return None
        resolved = str(Path(str(path)).expanduser())
        with self._lock:
            model_id = self._by_path.get(resolved)
            if model_id is not None and model_id in self._featuresets:
                return self._featuresets[model_id]
        if not Path(resolved).is_file():
            for candidate in (REPO_ROOT / resolved, Path.cwd() / resolved):
                if candidate.is_file():
                    resolved = str(candidate)
                    break
        try:
            from .trainer import read_checkpoint_metadata

            metadata = read_checkpoint_metadata(resolved)
        except Exception:  # noqa: BLE001 - unreadable checkpoint: caller falls back to default
            return None
        planes = metadata.get("input_planes")
        return int(planes) if planes is not None else None

    def register(self, path: str | None) -> int | None:
        """Return the model_id for a checkpoint path (None = MCTS only, no net)."""
        if _is_no_model(path):
            return None
        resolved = str(Path(str(path)).expanduser())
        with self._lock:
            if resolved in self._by_path:
                return self._by_path[resolved]
            if self.server is None:
                raise UciError(
                    "no inference server is running, so neural checkpoints cannot be served; "
                    "launch via play_ui.py --model-a/--model-b or pick the material placeholder"
                )
            if not Path(resolved).is_file():
                # UI may send repo-relative paths; resolve against repo root/cwd.
                for candidate in (REPO_ROOT / resolved, Path.cwd() / resolved):
                    if candidate.is_file():
                        resolved = str(candidate)
                        break
            model_id = self._next_id
            model = self.server.register_checkpoint(model_id, resolved)
            self._next_id += 1
            self._by_path[resolved] = model_id
            self._labels[model_id] = Path(resolved).name
            planes = self._server_planes(model_id, model)
            if planes is not None:
                self._featuresets[model_id] = planes
            self._apply_checkpoint_mask(model_id, resolved, planes)
            return model_id

    def label(self, path: str | None) -> str:
        if _is_no_model(path):
            return "MCTS only (material evaluator)"
        return Path(str(path)).name

    def registered(self) -> list[dict[str, Any]]:
        with self._lock:
            entries: list[dict[str, Any]] = []
            for mid, label in sorted(self._labels.items()):
                planes = self._featuresets.get(mid)
                featureset = None
                if planes is not None:
                    try:
                        from .constants import featureset_for_planes

                        featureset = featureset_for_planes(planes)
                    except ValueError:
                        featureset = None
                entries.append(
                    {
                        "model_id": mid,
                        "label": label,
                        "input_planes": planes,
                        "featureset": featureset,
                        "zero_planes": list(self._zero_planes.get(mid, ())),
                    }
                )
            return entries


def scan_checkpoints(limit: int = 100) -> list[dict[str, Any]]:
    found: list[Path] = []
    # "outputs" holds downloaded/prepared checkpoints such as the Stockfish
    # SL model alongside the historical runs/models locations.
    for root_name in ("runs", "state", "checkpoints", "models", "outputs"):
        root = REPO_ROOT / root_name
        if root.is_dir():
            found.extend(root.rglob("*.pt"))
    def sort_key(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    entries: list[dict[str, Any]] = []
    for path in sorted(found, key=sort_key, reverse=True)[:limit]:
        try:
            stat = path.stat()
            modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            size_mb = round(stat.st_size / (1024 * 1024), 2)
        except OSError:
            modified, size_mb = None, None
        try:
            rel = path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel = str(path)
        # Featureset (20-plane current vs 56-plane legacy) so the UI can show
        # which generation each checkpoint belongs to. Guarded: a corrupt or
        # non-checkpoint .pt still lists, just without featureset info.
        input_planes: int | None = None
        featureset: str | None = None
        code_version: str | None = None
        source = ""
        try:
            from .trainer import read_checkpoint_metadata

            metadata = read_checkpoint_metadata(path)
            raw_planes = metadata.get("input_planes")
            input_planes = int(raw_planes) if raw_planes is not None else None
            raw_featureset = metadata.get("featureset")
            featureset = str(raw_featureset) if raw_featureset else None
            raw_version = metadata.get("code_version")
            code_version = str(raw_version) if raw_version else None
            extra = metadata.get("extra") or {}
            if isinstance(extra, dict):
                source = str(extra.get("source") or "")
        except Exception:  # noqa: BLE001 - listing must not fail on one bad file
            pass
        entries.append(
            {
                "path": rel,
                "label": f"{path.parent.name}/{path.name}" if path.parent.name else path.name,
                "size_mb": size_mb,
                "modified": modified,
                "input_planes": input_planes,
                "featureset": featureset,
                "code_version": code_version,
                "zero_planes": list(zero_planes_for_checkpoint(str(path), input_planes, source) or ()),
            }
        )
    return entries


@dataclass
class GameConfig:
    mode: str = "human"  # human | bot-vs-bot
    human_color: str = "white"
    white_model: str | None = None  # checkpoint path | "mcts_only"/"material" | None
    black_model: str | None = None
    visits_white: int = 200
    visits_black: int = 200
    start_fen: str | None = None
    speed_ms: int = 800

    def visits_for(self, color: str) -> int:
        return self.visits_white if color == "white" else self.visits_black

    def model_for(self, color: str) -> str | None:
        return self.white_model if color == "white" else self.black_model


class GameSession:
    """Single active game: engine subprocesses, authoritative state, bot threads."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        uci_binary: str | None,
        inference_host: str = "127.0.0.1",
        inference_port: int = 0,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.registry = registry
        self.uci_binary = uci_binary
        self.inference_host = inference_host
        self.inference_port = inference_port
        self.emit: Callable[[dict[str, Any]], None] = emit or (lambda _event: None)
        self._lock = threading.RLock()
        self._engines: dict[str, UciClient] = {}  # colour -> engine borrowed for that side
        self._query_engine: UciClient | None = None
        self._config = GameConfig()
        self._started = False
        self._fen = START_FEN
        self._legals: list[str] = []
        self._status = "playing"
        self._history: list[str] = []
        self._eval_history: list[dict[str, Any]] = []
        self._last_cp_white: int | None = None
        self._result: dict[str, Any] | None = None
        self._thinking_color: str | None = None
        self._bot_stop = threading.Event()
        self._bot_paused = threading.Event()
        self._bot_thread: threading.Thread | None = None
        self._loop_thread: threading.Thread | None = None
        # Bumped whenever the game is replaced/reset (new game, undo, resign,
        # close). A bot move captures it before searching; if it changed while
        # the search ran, the move belongs to a dead game and is discarded
        # instead of being applied to (and synced against) the new one.
        self._generation = 0

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _other(color: str) -> str:
        return "black" if color == "white" else "white"

    def _side_to_move(self) -> str:
        parts = self._fen.split()
        return "white" if len(parts) < 2 or parts[1] != "b" else "black"

    def _is_bot_turn(self, color: str) -> bool:
        if self._config.mode == "bot-vs-bot":
            return True
        return color != self._config.human_color

    def _visits_clamped(self, color: str) -> int:
        return max(1, min(100_000, int(self._config.visits_for(color))))

    def _engine_for(self, color: str) -> UciClient:
        existing = self._engines.get(color)
        if existing is not None and existing.alive:
            return existing
        if not self.uci_binary:
            raise UciError(
                "chessgo-uci binary not found; build it (see docs/ui.md) or pass --uci-bin / set CHESSGO_UCI"
            )
        model_id = self.registry.register(self._config.model_for(color))
        command = build_engine_command(
            self.uci_binary,
            model_id=model_id,
            host=self.inference_host,
            port=self.inference_port,
            featureset=self.registry.featureset_for_id(model_id),
        )
        client = UciClient(command, name=f"{color}-engine")
        try:
            client.handshake()
        except BaseException:
            client.close()
            raise
        self._engines[color] = client
        if self._query_engine is None:
            self._query_engine = client
        return client

    def _apply_sync_locked(self, fen: str, legals: list[str], status: str) -> None:
        self._fen, self._legals, self._status = fen, legals, status
        if status in TERMINAL_STATUSES and self._result is None:
            if status == "checkmate":
                winner = self._other(self._side_to_move())
                self._result = {"winner": winner, "reason": "checkmate", "title": f"{winner} wins by checkmate"}
            else:
                titles = {
                    "stalemate": "Draw by stalemate",
                    "insufficient_material": "Draw — insufficient material",
                    "fifty_move_rule": "Draw by the fifty-move rule",
                    "threefold_repetition": "Draw by threefold repetition",
                }
                self._result = {"winner": "draw", "reason": status, "title": titles.get(status, "Draw")}
        elif status not in TERMINAL_STATUSES:
            self._result = None

    def _sync(self, engine: UciClient | None = None) -> None:
        engine = engine or self._query_engine or self._engine_for(self._side_to_move())
        fen, legals, status = engine.sync_position(self._config.start_fen, list(self._history))
        self._apply_sync_locked(fen, legals, status)

    def _close_engines_locked(self) -> None:
        for client in self._engines.values():
            client.close()
        self._engines.clear()
        self._query_engine = None

    def _stop_bot_threads(self) -> None:
        """Signal bot threads to stop and join them WITHOUT holding the lock.

        Joining under the lock deadlocks until the join timeout: after its
        search returns, the bot thread needs the lock to notice it should
        abort. Callers bump _generation afterwards (under the lock) so any
        thread that somehow outlives the join discards its stale move.
        """
        with self._lock:
            self._bot_stop.set()
            self._bot_paused.clear()
            # Interrupt any in-flight search so the joins below return promptly.
            for client in list(self._engines.values()):
                client.stop_search()
            threads = [t for t in (self._bot_thread, self._loop_thread) if t is not None]
        for thread in threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=10.0)
        with self._lock:
            if self._bot_thread in threads and not (self._bot_thread and self._bot_thread.is_alive()):
                self._bot_thread = None
            if self._loop_thread in threads and not (self._loop_thread and self._loop_thread.is_alive()):
                self._loop_thread = None

    # -- lifecycle ------------------------------------------------------------
    def new_game(self, config: GameConfig) -> dict[str, Any]:
        self._stop_bot_threads()
        with self._lock:
            self._generation += 1
            self._close_engines_locked()
            self._config = config
            self._started = True
            self._history = []
            self._eval_history = []
            self._last_cp_white = None
            self._result = None
            self._thinking_color = None
            self._bot_stop.clear()
            self._bot_paused.clear()
            # The bot-turn colour's engine doubles as the position/query engine
            # in human mode; in bot-vs-bot each side queries through its own.
            if config.mode == "bot-vs-bot":
                query_color = "white"
            else:
                query_color = self._other(config.human_color)
            self._query_engine = self._engine_for(query_color)
            self._sync(self._query_engine)
            snapshot = self.snapshot()
        self.emit({"type": "state", "state": snapshot})
        if self._is_bot_turn(self._side_to_move()) and self._result is None:
            self._kick_bot_locked()
        return snapshot

    def kick_bot_if_needed(self) -> None:
        with self._lock:
            if self._started and self._result is None and self._is_bot_turn(self._side_to_move()):
                self._kick_bot_locked()

    def _kick_bot_locked(self) -> None:
        if self._config.mode == "bot-vs-bot":
            if self._loop_thread is None or not self._loop_thread.is_alive():
                self._bot_stop.clear()
                self._loop_thread = threading.Thread(target=self._bot_loop, name="ui-bot-loop", daemon=True)
                self._loop_thread.start()
        elif self._bot_thread is None or not self._bot_thread.is_alive():
            self._bot_thread = threading.Thread(target=self._bot_once_worker, name="ui-bot-once", daemon=True)
            self._bot_thread.start()

    # -- moves ----------------------------------------------------------------
    def apply_move(self, uci: str) -> dict[str, Any]:
        uci = str(uci).strip().lower()
        with self._lock:
            if not self._started:
                raise ValueError("no game in progress; start a new game first")
            if self._thinking_color is not None:
                raise ValueError("bot is thinking; wait for its move or stop the search")
            if self._result is not None:
                raise ValueError("game is already over")
            if self._config.mode != "human":
                raise ValueError("moves are not accepted in bot-vs-bot mode")
            if self._is_bot_turn(self._side_to_move()):
                raise ValueError("it is not your turn")
            if uci not in self._legals:
                raise IllegalMoveError(f"illegal move {uci!r} in this position (C++ legal-move list)")
            self._history.append(uci)
            try:
                self._sync()
            except BaseException:
                self._history.pop()
                self._sync()
                raise
            snapshot = self.snapshot()
        self.emit({"type": "state", "state": snapshot})
        self.kick_bot_if_needed()
        return snapshot

    def undo(self, plies: int | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._started:
                raise ValueError("no game in progress")
        self._stop_bot_threads()
        with self._lock:
            self._generation += 1
            if self._config.mode == "bot-vs-bot":
                count = 1 if plies is None else int(plies)
            else:
                count = 2 if plies is None else int(plies)  # take back full round vs bot
            count = max(1, min(count, len(self._history)))
            self._bot_stop.clear()
            del self._history[len(self._history) - count:]
            while self._eval_history and int(self._eval_history[-1]["ply"]) > len(self._history):
                self._eval_history.pop()
            self._last_cp_white = self._eval_history[-1]["cp"] if self._eval_history else None
            self._result = None
            self._thinking_color = None
            if self._query_engine is not None and self._query_engine.alive:
                self._sync()
            snapshot = self.snapshot()
        self.emit({"type": "state", "state": snapshot})
        self.kick_bot_if_needed()
        return snapshot

    def resign(self, color: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._started:
                raise ValueError("no game in progress")
        self._stop_bot_threads()
        with self._lock:
            self._generation += 1
            loser = color or (self._config.human_color if self._config.mode == "human" else self._side_to_move())
            winner = self._other(loser)
            self._result = {"winner": winner, "reason": "resignation", "title": f"{winner} wins — {loser} resigned"}
            self._thinking_color = None
            snapshot = self.snapshot()
        self.emit({"type": "state", "state": snapshot})
        return snapshot

    # -- bot workers ------------------------------------------------------------
    def _bot_once_worker(self) -> None:
        self._play_one_bot_move()

    def _bot_loop(self) -> None:
        while not self._bot_stop.is_set():
            with self._lock:
                if not self._started or self._result is not None:
                    return
                paused = self._bot_paused.is_set()
            if paused:
                self._bot_stop.wait(0.1)
                continue
            if not self._play_one_bot_move():
                return
            speed = max(0, int(self._config.speed_ms)) / 1000.0
            if speed > 0:
                self._bot_stop.wait(speed)

    def _play_one_bot_move(self) -> bool:
        """Play a single bot move. Returns False when the loop should stop."""
        generation = -1
        try:
            with self._lock:
                if not self._started or self._result is not None:
                    return False
                generation = self._generation
                color = self._side_to_move()
                if not self._is_bot_turn(color):
                    return False
                engine = self._engine_for(color)
                self._thinking_color = color
                history_before = list(self._history)
                start_fen_before = self._config.start_fen
            # Sync THIS engine to the current position before searching: in
            # bot-vs-bot the other engine made the last move, and a fresh
            # engine process sits at startpos until told otherwise.
            fen, legals, status = engine.sync_position(start_fen_before, history_before)
            with self._lock:
                if self._history == history_before and self._started:
                    self._apply_sync_locked(fen, legals, status)
            thinking = self.snapshot()
            self.emit({"type": "thinking", "state": thinking})
            info = engine.go(nodes=self._visits_clamped(color))
            bestmove = str(info["bestmove"])
            cp_stm = info.get("cp_side_to_move")
            with self._lock:
                if generation != self._generation or self._bot_stop.is_set() or not self._started:
                    # Game was replaced/reset while searching (new game, undo,
                    # resign): this move is stale. Don't touch the new game's
                    # thinking flag, history or engines.
                    return False
                self._thinking_color = None
                if cp_stm is not None:
                    cp_white = int(cp_stm) if color == "white" else -int(cp_stm)
                    self._last_cp_white = cp_white
                if bestmove == "0000":
                    # Either terminal (sync refreshes result) or a stopped search.
                    self._sync(engine)
                    snapshot = self.snapshot()
                    self.emit({"type": "state", "state": snapshot})
                    return self._result is None
                if bestmove not in self._legals:
                    raise UciError(f"engine returned illegal bestmove {bestmove!r}")
                self._history.append(bestmove)
                if cp_stm is not None:
                    self._eval_history.append({"ply": len(self._history), "cp": int(self._last_cp_white or 0)})
                self._sync(engine)
                # The other bot engine resyncs lazily at its own turn.
                snapshot = self.snapshot()
            self.emit({"type": "state", "state": snapshot})
            return True
        except BaseException as error:  # keep the loop thread from dying silently
            with self._lock:
                if generation != self._generation or self._bot_stop.is_set():
                    # The engine/search belonged to a replaced game (e.g. it
                    # was closed by a new game mid-search): abandon quietly.
                    LOGGER.debug("bot move abandoned (stale generation): %s", error)
                    return False
                self._thinking_color = None
                snapshot = self.snapshot()
            LOGGER.exception("bot move failed")
            self.emit({"type": "error", "message": f"{type(error).__name__}: {error}", "state": snapshot})
            return False

    def set_bot_paused(self, paused: bool) -> dict[str, Any]:
        with self._lock:
            if paused:
                self._bot_paused.set()
            else:
                self._bot_paused.clear()
                if self._started and self._result is None:
                    self._bot_stop.clear()
                    self._kick_bot_locked()
            return self.snapshot()

    def stop_bot_loop(self) -> dict[str, Any]:
        with self._lock:
            self._bot_stop.set()
            self._thinking_color = None
            return self.snapshot()

    def stop_search(self) -> None:
        with self._lock:
            engines = list(self._engines.values())
        for engine in engines:
            engine.stop_search()

    def close(self) -> None:
        self._stop_bot_threads()
        with self._lock:
            self._generation += 1
            self._close_engines_locked()
            self._started = False

    # -- state ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            side = self._side_to_move()
            bot_thinking = self._thinking_color is not None
            return {
                "started": self._started,
                "mode": self._config.mode,
                "human_color": self._config.human_color,
                "fen": self._fen,
                "status": self._status,
                "side_to_move": side,
                "legals": list(self._legals),
                "history_uci": list(self._history),
                "start_fen": self._config.start_fen,
                "thinking_color": self._thinking_color,
                "can_human_move": bool(
                    self._started
                    and self._result is None
                    and not bot_thinking
                    and self._config.mode == "human"
                    and not self._is_bot_turn(side)
                ),
                "eval_cp_white": self._last_cp_white,
                "eval_history": list(self._eval_history),
                "result": self._result,
                "models": {
                    "white": (
                        "human"
                        if self._config.mode == "human" and self._config.human_color == "white"
                        else self.registry.label(self._config.white_model)
                    ),
                    "black": (
                        "human"
                        if self._config.mode == "human" and self._config.human_color == "black"
                        else self.registry.label(self._config.black_model)
                    ),
                },
                "visits": {"white": self._config.visits_white, "black": self._config.visits_black},
                "bot_paused": self._bot_paused.is_set(),
                "bot_loop_running": bool(self._loop_thread and self._loop_thread.is_alive()),
            }


@dataclass
class MatchJob:
    running: bool = False
    result: dict[str, Any] | None = None
    error: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    elapsed_seconds: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "result": self.result,
            "error": self.error,
            "params": self.params,
            "startedAt": self.started_at,
            "elapsedSeconds": self.elapsed_seconds,
        }


class MatchManager:
    def __init__(self, *, registry: ModelRegistry, match_binary: str | None, inference_host: str, inference_port: int):
        self.registry = registry
        self.match_binary = match_binary
        self.inference_host = inference_host
        self.inference_port = inference_port
        self.job = MatchJob()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started_monotonic = 0.0

    def start(self, params: dict[str, Any]) -> MatchJob:
        with self._lock:
            if self.job.running:
                raise ValueError("a batch match is already running")
            self._started_monotonic = time.monotonic()
            self.job = MatchJob(
                running=True,
                params=dict(params),
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._thread = threading.Thread(target=self._run, args=(dict(params),), name="ui-match", daemon=True)
            self._thread.start()
            return self.job

    def _run(self, params: dict[str, Any]) -> None:
        started = time.monotonic()
        try:
            if (
                not self.match_binary
                or Path(self.match_binary).suffix == ".py"
                or not Path(self.match_binary).is_file()
            ):
                raise UciError(
                    "chessgo-match binary not found; build it (see docs/ui.md) or pass --match-bin / set CHESSGO_MATCH"
                )
            from .match_runner import MatchSettings, MatchSide, run_match

            candidate_id = self.registry.register(params.get("candidate_model"))
            opponent_id = self.registry.register(params.get("opponent_model"))

            def side(model_id: int | None, visits: int) -> MatchSide:
                if model_id is None:
                    return MatchSide(kind="material", visits=int(visits))
                return MatchSide(
                    kind="neural",
                    visits=int(visits),
                    host=self.inference_host,
                    port=self.inference_port,
                    model_id=int(model_id),
                    featureset=self.registry.featureset_for_id(model_id),
                )

            candidate = side(candidate_id, params.get("candidate_visits", 32))
            opponent = side(opponent_id, params.get("opponent_visits", 32))
            details_out = REPO_ROOT / "runs" / "ui-match-details.jsonl"
            settings = MatchSettings(
                games=max(1, int(params.get("games", 20))),
                visits=int(params.get("candidate_visits", 32)),
                seed=int(params.get("seed", 1)),
                swap_colors=bool(params.get("swap_colors", True)),
                details_out=details_out,
                timeout_seconds=float(params.get("timeout_seconds", 1800)),
            )
            summary = run_match(self.match_binary, candidate, opponent, settings)
            summary.pop("details", None)  # details file has no move lists; keep payload lean
            with self._lock:
                self.job.result = summary
                self.job.error = None
        except BaseException as error:  # surface any failure in the UI instead of hanging
            LOGGER.exception("batch match failed")
            with self._lock:
                self.job.error = f"{type(error).__name__}: {error}"
        finally:
            with self._lock:
                self.job.running = False
                self.job.elapsed_seconds = round(time.monotonic() - started, 2)

    def status(self) -> MatchJob:
        with self._lock:
            if self.job.running and self._started_monotonic:
                self.job.elapsed_seconds = round(time.monotonic() - self._started_monotonic, 2)
            return self.job


def create_app(
    *,
    uci_binary: str | None = None,
    match_binary: str | None = None,
    inference_server: Any | None = None,
    initial_models: dict[int, str] | None = None,
):
    """Build the FastAPI app. Imported lazily so unit tests can skip the web stack."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, HTTPException, WebSocketDisconnect
    from fastapi.staticfiles import StaticFiles

    registry = ModelRegistry(inference_server)
    inference_port = int(getattr(inference_server, "port", 0) or 0)
    if inference_server is not None and initial_models:
        for model_id, path in sorted(initial_models.items()):
            model = inference_server.register_checkpoint(int(model_id), str(path))
            registry.note_model(int(model_id), str(path), model)

    clients: set[WebSocket] = set()
    loop_holder: dict[str, Any] = {"loop": None, "session": None}

    @asynccontextmanager
    async def lifespan(_app: Any):
        loop_holder["loop"] = asyncio.get_running_loop()
        yield
        session_obj = loop_holder.get("session")
        if session_obj is not None:
            session_obj.close()

    app = FastAPI(title="Chessgo UI", version="0.1.0", lifespan=lifespan)

    def broadcast(payload: dict[str, Any]) -> None:
        loop = loop_holder["loop"]
        if loop is None or not clients:
            return
        for ws in list(clients):
            async def _send(ws: WebSocket = ws) -> None:
                try:
                    await ws.send_json(payload)
                except Exception:  # noqa: BLE001 - dead socket, cleaned up on disconnect
                    clients.discard(ws)

            try:
                asyncio.run_coroutine_threadsafe(_send(), loop)
            except RuntimeError:
                pass

    session = GameSession(
        registry=registry,
        uci_binary=uci_binary or default_uci_binary(),
        inference_host="127.0.0.1",
        inference_port=inference_port,
        emit=broadcast,
    )
    matches = MatchManager(
        registry=registry,
        match_binary=match_binary or default_match_binary(),
        inference_host="127.0.0.1",
        inference_port=inference_port,
    )
    app.state.session = session
    app.state.matches = matches
    app.state.registry = registry
    loop_holder["session"] = session

    def _http_error(error: BaseException) -> HTTPException:
        if isinstance(error, IllegalMoveError):
            return HTTPException(status_code=400, detail=str(error))
        if isinstance(error, UciError):
            return HTTPException(status_code=503, detail=str(error))
        if isinstance(error, ValueError):
            return HTTPException(status_code=400, detail=str(error))
        return HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        uci = session.uci_binary
        match_bin = matches.match_binary
        return {
            "ok": True,
            "engine": {"found": bool(uci and (Path(uci).is_file() or shutil.which(uci))), "path": uci},
            "match": {"found": bool(match_bin and (Path(match_bin).is_file() or shutil.which(match_bin))), "path": match_bin},
            "inference": inference_server.stats() if inference_server is not None else None,
            "registered_models": registry.registered(),
            "game_started": session.snapshot()["started"],
        }

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return {"checkpoints": scan_checkpoints(), "registered": registry.registered()}

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return session.snapshot()

    @app.post("/api/new-game")
    def new_game(req: NewGameRequest) -> dict[str, Any]:
        if req.mode not in ("human", "bot-vs-bot"):
            raise HTTPException(status_code=400, detail="mode must be 'human' or 'bot-vs-bot'")
        if req.human_color not in ("white", "black"):
            raise HTTPException(status_code=400, detail="human_color must be 'white' or 'black'")
        config = GameConfig(
            mode=req.mode,
            human_color=req.human_color,
            white_model=req.white_model,
            black_model=req.black_model,
            visits_white=max(1, min(100_000, int(req.visits_white))),
            visits_black=max(1, min(100_000, int(req.visits_black))),
            start_fen=req.start_fen.strip() or None if req.start_fen else None,
            speed_ms=max(0, int(req.speed_ms)),
        )
        try:
            return session.new_game(config)
        except BaseException as error:
            raise _http_error(error) from error

    @app.post("/api/move")
    def move(req: MoveRequest) -> dict[str, Any]:
        try:
            return session.apply_move(req.uci)
        except BaseException as error:
            raise _http_error(error) from error

    @app.post("/api/undo")
    def undo(req: UndoRequest) -> dict[str, Any]:
        try:
            return session.undo(req.plies)
        except BaseException as error:
            raise _http_error(error) from error

    @app.post("/api/resign")
    def resign() -> dict[str, Any]:
        try:
            return session.resign()
        except BaseException as error:
            raise _http_error(error) from error

    @app.post("/api/stop-search")
    def stop_search() -> dict[str, Any]:
        session.stop_search()
        return session.snapshot()

    @app.post("/api/bot-control")
    def bot_control(req: BotControlRequest) -> dict[str, Any]:
        action = str(req.action).lower()
        if action == "pause":
            return session.set_bot_paused(True)
        if action == "resume":
            return session.set_bot_paused(False)
        if action == "stop":
            return session.stop_bot_loop()
        raise HTTPException(status_code=400, detail="action must be pause, resume or stop")

    @app.post("/api/match", status_code=202)
    def start_match(req: MatchRequest) -> dict[str, Any]:
        try:
            job = matches.start(req.model_dump())
        except BaseException as error:
            raise _http_error(error) from error
        broadcast({"type": "match", "match": job.as_dict()})
        return job.as_dict()

    @app.get("/api/match")
    def match_status() -> dict[str, Any]:
        return matches.status().as_dict()

    @app.websocket("/ws")
    async def events(ws: WebSocket) -> None:
        loop_holder["loop"] = asyncio.get_running_loop()
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_json({"type": "state", "state": session.snapshot()})
            await ws.send_json({"type": "match", "match": matches.status().as_dict()})
            while True:
                await ws.receive_text()  # client pings / "resync" -> resend snapshot
                await ws.send_json({"type": "state", "state": session.snapshot()})
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001 - abrupt client close; log so it's debuggable
            LOGGER.exception("websocket handler failed")
        finally:
            clients.discard(ws)

    # Serve the built frontend (ui/frontend/dist) from this same process when present.
    dist = Path(os.environ.get("CHESSGO_UI_DIST", str(REPO_ROOT / "ui" / "frontend" / "dist")))
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return app


__all__ = [
    "GameConfig",
    "GameSession",
    "IllegalMoveError",
    "MatchManager",
    "ModelRegistry",
    "UciClient",
    "UciError",
    "build_engine_command",
    "create_app",
    "default_match_binary",
    "default_uci_binary",
    "scan_checkpoints",
]
