#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <chess.hpp>

#include "chessgo/types.hpp"

namespace chessgo {

enum class TerminalReason : std::uint8_t {
    None,
    Checkmate,
    Stalemate,
    InsufficientMaterial,
    FiftyMoveRule,
    ThreefoldRepetition,
};

// Outcome view of a position, always from the side-to-move's perspective.
struct TerminalStatus {
    bool isTerminal = false;
    TerminalReason reason = TerminalReason::None;
    // +1 = side to move wins, 0 = draw, -1 = side to move loses (only for terminal positions).
    int resultForSideToMove = 0;
};

const char* toString(TerminalReason reason);

// Parses and sanity-checks a FEN. Throws std::invalid_argument on malformed or
// clearly illegal positions (missing/duplicate kings, adjacent kings, pawns on a
// back rank, the side that just moved being in check, impossible piece counts).
Board boardFromFen(std::string_view fen);

// Legal moves in the given position.
std::vector<Move> legalMoves(const Board& board);

// FIDE-style terminal classification using an already generated legal move list.
// Checkmate is checked first (so a mate delivered on the 100th half-move is a
// win, not a fifty-move draw), then fifty-move, insufficient material and
// threefold repetition (chess-library's exact piece-placement verified check).
TerminalStatus terminalStatus(const Board& board, const std::vector<Move>& legal);
TerminalStatus terminalStatus(const Board& board);

// Small wrapper around chess::Board that owns the played move history, validates
// every move before applying it, and uses chess-library's EXACT en-passant rule
// (en-passant square / Zobrist key set only when an en-passant capture is
// actually legal) so FEN, hashing and repetition detection match FIDE rules.
class Game {
   public:
    // Throws std::invalid_argument if the FEN fails boardFromFen validation.
    explicit Game(std::string_view fen = kStartFen);

    const Board& board() const noexcept { return board_; }
    std::string fen() const { return board_.getFen(); }
    Color sideToMove() const noexcept { return board_.sideToMove(); }
    std::size_t ply() const noexcept { return history_.size(); }

    std::vector<Move> legalMoves() const { return chessgo::legalMoves(board_); }
    bool isLegal(Move move) const;
    TerminalStatus terminalStatus() const { return chessgo::terminalStatus(board_); }

    // Applies a legal move. Returns false (leaving the position untouched) if the
    // move is not in the legal move list.
    bool play(Move move);
    // Parses a UCI coordinate move ("e2e4", "e7e8q", ...) and plays it if legal.
    bool playUci(std::string_view uci);
    // Undoes the last successfully played move. Returns false at the initial position.
    bool unmake();

    // UCI coordinate formatting for any chess::Move (including castling and promotions).
    static std::string moveToUci(Move move);
    // Strict UCI move parsing. Returns Move::NO_MOVE for malformed text or moves
    // that are not legal in the given position.
    static Move uciToMove(const Board& board, std::string_view uci);

   private:
    Board board_;
    std::vector<Move> history_;
};

}  // namespace chessgo
