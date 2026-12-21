#!/usr/bin/env python3
"""End-to-end UCI smoke test for the Chessgo engine binary.

This intentionally uses only the Python standard library (no python-chess).
It checks the protocol handshake, position setup, search, terminal positions,
error recovery, promotion search, stop handling and clean exit.

Usage:
    python python/tests/test_uci_smoke.py path/to/chessgo-uci
    CHESSGO_UCI=build/chessgo-uci python python/tests/test_uci_smoke.py
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

BESTMOVE_RE = re.compile(r"^bestmove\s+([a-h][1-8][a-h][1-8][qrbn]?|0000)\s*$")
PROMOTION_RE = re.compile(r"^bestmove\s+a7a8[qrbn]\s*$")


class Engine:
    def __init__(self, binary: Path) -> None:
        self.binary = binary
        self.transcript: list[str] = []
        self.received: list[str] = []  # raw engine output lines (no transcript prefix)
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.reader = threading.Thread(target=self._read_stdout, name="uci-reader", daemon=True)
        self.reader.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self.lines.put(line.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def send(self, command: str) -> None:
        if self.proc.poll() is not None:
            raise AssertionError(f"engine exited before command {command!r}\n{self.tail()}")
        assert self.proc.stdin is not None
        self.transcript.append(f">> {command}")
        try:
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise AssertionError(f"engine closed stdin on {command!r}: {exc}\n{self.tail()}") from exc

    def wait_for(self, predicate, description: str, timeout: float = 60.0) -> str:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"timed out waiting for {description}\n{self.tail()}")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise AssertionError(f"engine exited while waiting for {description}\n{self.tail()}")
            self.transcript.append(f"<< {line}")
            self.received.append(line)
            if predicate(line):
                return line

    def wait_bestmove(self, timeout: float = 60.0) -> str:
        line = self.wait_for(lambda text: text.startswith("bestmove "), "bestmove", timeout)
        match = BESTMOVE_RE.match(line)
        if not match:
            raise AssertionError(f"malformed bestmove line: {line!r}\n{self.tail()}")
        return match.group(1)

    def tail(self, count: int = 25) -> str:
        return "\n".join(self.transcript[-count:])

    def close(self, timeout: float = 10.0) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
            except AssertionError:
                pass
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
            raise AssertionError(f"engine did not exit after quit\n{self.tail()}")
        self.reader.join(timeout=2.0)
        if code != 0:
            raise AssertionError(f"engine exited with code {code}\n{self.tail()}")


def expect(condition: bool, message: str, engine: Engine) -> None:
    if not condition:
        raise AssertionError(f"{message}\n{engine.tail()}")


def default_binary() -> Path:
    root = Path(__file__).resolve().parents[2]
    name = "chessgo-uci.exe" if os.name == "nt" else "chessgo-uci"
    return Path(os.environ.get("CHESSGO_UCI", root / "build" / name))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", type=Path, default=default_binary())
    args = parser.parse_args(argv)

    binary: Path = args.binary
    if not binary.is_file():
        print(f"error: UCI binary not found: {binary}", file=sys.stderr)
        return 2

    engine = Engine(binary)
    try:
        engine.send("uci")
        engine.wait_for(lambda line: line == "uciok", "uciok")
        expect(any(line.startswith("id name Chessgo") for line in engine.received), "missing id name", engine)
        expect(any(line.startswith("id author ") for line in engine.received), "missing id author", engine)
        expect(
            any(line.startswith("option name Move Overhead ") for line in engine.received),
            "missing Move Overhead option advertisement",
            engine,
        )
        # python-chess (lichess-bot) setoptions only advertised options; ours must be accepted.
        engine.send("setoption name Move Overhead value 100")
        engine.send("setoption name Threads value 4")
        print("[ok] uci handshake")

        engine.send("isready")
        engine.wait_for(lambda line: line == "readyok", "readyok")
        print("[ok] isready")

        engine.send("ucinewgame")
        engine.send("position startpos moves e2e4 e7e5")
        engine.send("go nodes 400")
        move = engine.wait_bestmove()
        expect(move != "0000", "non-terminal start position returned 0000", engine)
        print(f"[ok] search returned legal-format move {move}")

        # Mate in one: the UCI shell should find Ra8# with a modest node budget.
        engine.send("position fen 6k1/5ppp/8/8/8/8/8/R6K w - - 0 1")
        engine.send("go nodes 1000")
        move = engine.wait_bestmove()
        expect(move == "a1a8", f"expected mate-in-one a1a8, got {move}", engine)
        print("[ok] mate-in-one")

        # Stalemate root: no move is possible.
        engine.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        engine.send("go nodes 50")
        move = engine.wait_bestmove()
        expect(move == "0000", f"expected 0000 at stalemate root, got {move}", engine)
        print("[ok] terminal root returns bestmove 0000")

        # Promotion position: search should choose a queen/rook/bishop/knight promotion.
        engine.send("position fen 4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        engine.send("go nodes 600")
        move = engine.wait_bestmove()
        expect(bool(PROMOTION_RE.match(f"bestmove {move}")), f"expected a7a8 promotion, got {move}", engine)
        print(f"[ok] promotion search returned {move}")

        # Bad moves are rejected without corrupting the engine; it stays responsive.
        engine.send("position startpos moves e2e5")
        engine.wait_for(lambda line: line.startswith("info string error"), "position error")
        engine.send("isready")
        engine.wait_for(lambda line: line == "readyok", "readyok after error")
        engine.send("position startpos")
        engine.send("go nodes 100")
        move = engine.wait_bestmove()
        expect(move != "0000", "engine did not recover after illegal move", engine)
        print("[ok] illegal move recovery")

        # GUI extension queries: legals/fen/status describe the current position.
        engine.send("position startpos moves e2e4")
        engine.send("legalmoves")
        legals_line = engine.wait_for(lambda text: text.startswith("legalmoves:"), "legalmoves reply")
        legal_moves = legals_line.split(":", 1)[1].split()
        expect(len(legal_moves) == 20, f"expected 20 legal moves after e2e4, got {len(legal_moves)}", engine)
        expect("e7e5" in legal_moves, "e7e5 missing from legal moves after e2e4", engine)
        engine.send("fen")
        fen_line = engine.wait_for(lambda text: text.startswith("fen:"), "fen reply")
        expect(
            fen_line.startswith("fen: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq"),
            f"unexpected fen after e2e4: {fen_line}",
            engine,
        )
        engine.send("status")
        status_line = engine.wait_for(lambda text: text.startswith("status:"), "status reply")
        expect(status_line == "status: playing", f"expected playing status, got {status_line}", engine)
        engine.send("position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        engine.send("status")
        mate_line = engine.wait_for(lambda text: text.startswith("status:"), "mate status reply")
        expect(mate_line == "status: checkmate", f"expected checkmate status, got {mate_line}", engine)
        engine.send("legalmoves")
        mate_legals = engine.wait_for(lambda text: text.startswith("legalmoves:"), "mate legals reply")
        expect(mate_legals == "legalmoves:", f"expected no legal moves when mated, got {mate_legals}", engine)
        print("[ok] legalmoves/fen/status extension queries")

        # stop must terminate an unbounded search and still emit bestmove.
        engine.send("position startpos")
        engine.send("go infinite")
        time.sleep(0.2)
        engine.send("stop")
        move = engine.wait_bestmove()
        expect(move != "0000", "go infinite + stop returned 0000", engine)
        print("[ok] go infinite + stop")

        engine.send("quit")
        code = engine.proc.wait(timeout=10)
        expect(code == 0, f"engine quit with exit code {code}", engine)
        print("[ok] clean quit")
    finally:
        if engine.proc.poll() is None:
            engine.proc.kill()
            engine.proc.wait(timeout=5)
        engine.reader.join(timeout=2.0)

    # A separate process checks EOF handling: a bounded search started by piped
    # input must finish and emit bestmove even if stdin closes without "quit".
    eof_engine = Engine(binary)
    try:
        eof_engine.send("position startpos")
        eof_engine.send("go nodes 250")
        assert eof_engine.proc.stdin is not None
        eof_engine.proc.stdin.close()
        move = eof_engine.wait_bestmove(timeout=30)
        expect(move != "0000", "EOF search returned 0000", eof_engine)
        code = eof_engine.proc.wait(timeout=10)
        expect(code == 0, f"EOF exit code {code}", eof_engine)
        print("[ok] bounded search finishes on stdin EOF")
    finally:
        if eof_engine.proc.poll() is None:
            eof_engine.proc.kill()
            eof_engine.proc.wait(timeout=5)
        eof_engine.reader.join(timeout=2.0)

    print("UCI smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
