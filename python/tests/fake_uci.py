#!/usr/bin/env python3
"""Stdlib fake chessgo-uci for UI backend tests (no C++ binary needed).

Implements just enough UCI + the legalmoves/fen/status extensions with a
scripted toy position graph:

- startpos with no moves -> the 20 usual opening moves, start FEN
- startpos after e2e4 -> 20 black replies including e7e5
- a FEN containing ``6Pq`` (Fool's-mate final) -> checkmate, no legal moves
- a FEN containing ``7k/5Q2`` -> stalemate, no legal moves
- anything else -> a couple of generic moves so bot loops can keep playing

``go`` answers with a scripted bestmove (e2e4 from start, e7e5 after e2e4,
otherwise the first legal move) and a fixed ``info`` line.
"""

from __future__ import annotations

import sys

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4_FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
AFTER_E4_E5_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"

WHITE_OPENING = [
    "a2a3", "a2a4", "b1a3", "b1c3", "b2b3", "b2b4", "c2c3", "c2c4", "d2d3", "d2d4",
    "e2e3", "e2e4", "f2f3", "f2f4", "g1f3", "g1h3", "g2g3", "g2g4", "h2h3", "h2h4",
]
BLACK_OPENING = [
    "a7a6", "a7a5", "b8a6", "b8c6", "b7b6", "b7b5", "c7c6", "c7c5", "d7d6", "d7d5",
    "e7e6", "e7e5", "f7f6", "f7f5", "g8f6", "g8h6", "g7g6", "g7g5", "h7h6", "h7h5",
]
GENERIC_WHITE = ["b1c3", "g1f3", "e2e4"]
GENERIC_BLACK = ["b8c6", "g8f6", "e7e5"]


class FakeEngine:
    def __init__(self) -> None:
        self.start_fen: str | None = None  # None means startpos
        self.moves: list[str] = []

    def fen(self) -> str:
        if self.start_fen is not None:
            if "6Pq" in self.start_fen or "7k/5Q2" in self.start_fen:
                return self.start_fen
            # Toggle side to move with parity, keep the board part untouched.
            parts = self.start_fen.split()
            if len(parts) >= 2:
                parts[1] = "b" if (parts[1] == "w") != (len(self.moves) % 2 == 1) else "w"
                return " ".join(parts)
            return self.start_fen
        if self.moves == ["e2e4"]:
            return AFTER_E4_FEN
        if self.moves == ["e2e4", "e7e5"]:
            return AFTER_E4_E5_FEN
        parts = START_FEN.split()
        parts[1] = "b" if len(self.moves) % 2 else "w"
        return " ".join(parts)

    def legals(self) -> list[str]:
        fen = self.fen()
        if "6Pq" in fen or "7k/5Q2" in fen:
            return []
        if self.start_fen is None and self.moves == []:
            return list(WHITE_OPENING)
        if self.start_fen is None and self.moves == ["e2e4"]:
            return list(BLACK_OPENING)
        side = fen.split()[1] if len(fen.split()) > 1 else "w"
        return list(GENERIC_WHITE if side == "w" else GENERIC_BLACK)

    def status(self) -> str:
        fen = self.fen()
        if not self.legals():
            return "status: checkmate" if "6Pq" in fen else "status: stalemate"
        return "status: playing"

    def set_position(self, tokens: list[str]) -> bool:
        start_fen: str | None = None
        moves: list[str] = []
        index = 1
        if index < len(tokens) and tokens[index] == "startpos":
            index += 1
        elif index < len(tokens) and tokens[index] == "fen":
            index += 1
            fen_parts: list[str] = []
            while index < len(tokens) and tokens[index] != "moves":
                fen_parts.append(tokens[index])
                index += 1
            start_fen = " ".join(fen_parts)
            if start_fen.count("/") != 7 or "K" not in start_fen or "k" not in start_fen:
                print("info string error: invalid FEN: " + start_fen, flush=True)
                return False
        if index < len(tokens) and tokens[index] == "moves":
            moves = tokens[index + 1:]
        # Validate cumulatively against the scripted legal graph.
        saved_fen, saved_moves = self.start_fen, self.moves
        self.start_fen, self.moves = start_fen, []
        for move in moves:
            if move not in self.legals():
                self.start_fen, self.moves = saved_fen, saved_moves
                print(f"info string error: illegal or malformed move '{move}'", flush=True)
                return False
            self.moves.append(move)
        return True

    def bestmove(self) -> str:
        legals = self.legals()
        if not legals:
            return "0000"
        if self.start_fen is None and self.moves == []:
            return "e2e4"
        if self.start_fen is None and self.moves == ["e2e4"]:
            return "e7e5"
        return legals[0]


def main() -> int:
    engine = FakeEngine()
    for raw_line in sys.stdin:
        tokens = raw_line.split()
        if not tokens:
            continue
        command = tokens[0]
        if command == "quit":
            return 0
        if command == "uci":
            print("id name ChessgoFake 0.0-test")
            print("id author Chessgo tests")
            print("uciok", flush=True)
        elif command == "isready":
            print("readyok", flush=True)
        elif command == "ucinewgame":
            engine.start_fen = None
            engine.moves = []
        elif command == "position":
            engine.set_position(tokens)
        elif command == "legalmoves":
            legals = engine.legals()
            print("legalmoves:" + (" " + " ".join(legals) if legals else ""), flush=True)
        elif command == "fen":
            print("fen: " + engine.fen(), flush=True)
        elif command == "status":
            print(engine.status(), flush=True)
        elif command == "go":
            best = engine.bestmove()
            print(f"info depth 1 nodes 100 time 5 score cp 42 pv {best}")
            print(f"bestmove {best}", flush=True)
        elif command == "stop":
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
