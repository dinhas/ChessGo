#include "chessgo/game.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace chessgo {

const char* toString(TerminalReason reason) {
    switch (reason) {
        case TerminalReason::None:
            return "none";
        case TerminalReason::Checkmate:
            return "checkmate";
        case TerminalReason::Stalemate:
            return "stalemate";
        case TerminalReason::InsufficientMaterial:
            return "insufficient_material";
        case TerminalReason::FiftyMoveRule:
            return "fifty_move_rule";
        case TerminalReason::ThreefoldRepetition:
            return "threefold_repetition";
    }
    return "unknown";
}

Board boardFromFen(std::string_view fen) {
    Board board;
    if (fen.empty() || !board.setFen(fen)) {
        throw std::invalid_argument("invalid FEN: " + std::string(fen));
    }

    const auto fail = [&](const char* why) {
        throw std::invalid_argument(std::string("invalid FEN (") + why + "): " + std::string(fen));
    };

    const int whiteKings = board.pieces(chess::PieceType::KING, Color::WHITE).count();
    const int blackKings = board.pieces(chess::PieceType::KING, Color::BLACK).count();
    if (whiteKings != 1 || blackKings != 1) {
        fail("each side must have exactly one king");
    }

    // Pawns can never occupy the first or eighth rank.
    constexpr std::uint64_t kBackRanks = 0xFFULL | (0xFFULL << 56);
    if (static_cast<bool>(board.pieces(chess::PieceType::PAWN) & kBackRanks)) {
        fail("pawns on the first or eighth rank");
    }

    if (chess::Square::distance(board.kingSq(Color::WHITE), board.kingSq(Color::BLACK)) <= 1) {
        fail("kings are adjacent");
    }

    // The side that just moved must not have left its own king in check.
    const Color stm = board.sideToMove();
    if (board.isAttacked(board.kingSq(~stm), stm)) {
        fail("side not to move is in check");
    }

    // Basic material sanity: at most 8 pawns and 16 pieces per side.
    for (const Color color : {Color::WHITE, Color::BLACK}) {
        if (board.pieces(chess::PieceType::PAWN, color).count() > 8) {
            fail("more than eight pawns for one side");
        }
        int pieces = 0;
        for (const auto pt : {chess::PieceType::PAWN, chess::PieceType::KNIGHT, chess::PieceType::BISHOP,
                              chess::PieceType::ROOK, chess::PieceType::QUEEN, chess::PieceType::KING}) {
            pieces += board.pieces(pt, color).count();
        }
        if (pieces > 16) {
            fail("more than sixteen pieces for one side");
        }
    }

    return board;
}

std::vector<Move> legalMoves(const Board& board) {
    chess::Movelist movelist;
    chess::movegen::legalmoves(movelist, board);
    return std::vector<Move>(movelist.begin(), movelist.end());
}

TerminalStatus terminalStatus(const Board& board, const std::vector<Move>& legal) {
    if (legal.empty()) {
        if (board.inCheck()) {
            return {true, TerminalReason::Checkmate, -1};
        }
        return {true, TerminalReason::Stalemate, 0};
    }
    if (board.isHalfMoveDraw()) {
        return {true, TerminalReason::FiftyMoveRule, 0};
    }
    if (board.isInsufficientMaterial()) {
        return {true, TerminalReason::InsufficientMaterial, 0};
    }
    if (board.isRepetition()) {
        return {true, TerminalReason::ThreefoldRepetition, 0};
    }
    return {};
}

TerminalStatus terminalStatus(const Board& board) {
    return terminalStatus(board, legalMoves(board));
}

Game::Game(std::string_view fen) : board_(boardFromFen(fen)) {}

bool Game::isLegal(Move move) const {
    const std::vector<Move> moves = chessgo::legalMoves(board_);
    return std::find(moves.begin(), moves.end(), move) != moves.end();
}

bool Game::play(Move move) {
    if (!isLegal(move)) {
        return false;
    }
    // EXACT=true keeps the en-passant square (and therefore the Zobrist key and
    // repetition detection) exact: it is recorded only if an en-passant capture
    // is actually legal for the opponent.
    board_.makeMove<true>(move);
    history_.push_back(move);
    return true;
}

bool Game::playUci(std::string_view uci) {
    const Move move = uciToMove(board_, uci);
    if (move == Move(Move::NO_MOVE)) {
        return false;
    }
    return play(move);
}

bool Game::unmake() {
    if (history_.empty()) {
        return false;
    }
    board_.unmakeMove(history_.back());
    history_.pop_back();
    return true;
}

std::string Game::moveToUci(Move move) {
    return chess::uci::moveToUci(move, false);
}

Move Game::uciToMove(const Board& board, std::string_view uci) {
    // Strict syntactic pre-check so malformed text can never trip library assertions.
    if (uci.size() != 4 && uci.size() != 5) {
        return Move(Move::NO_MOVE);
    }
    const auto fileOk = [](char c) { return c >= 'a' && c <= 'h'; };
    const auto rankOk = [](char c) { return c >= '1' && c <= '8'; };
    if (!fileOk(uci[0]) || !rankOk(uci[1]) || !fileOk(uci[2]) || !rankOk(uci[3])) {
        return Move(Move::NO_MOVE);
    }
    if (uci.size() == 5) {
        const char promo = uci[4];
        if (promo != 'q' && promo != 'r' && promo != 'b' && promo != 'n') {
            return Move(Move::NO_MOVE);
        }
    }

    Move move(Move::NO_MOVE);
    try {
        move = chess::uci::uciToMove(board, uci);
    } catch (...) {
        return Move(Move::NO_MOVE);
    }
    if (move == Move(Move::NO_MOVE)) {
        return Move(Move::NO_MOVE);
    }

    // The parser is syntactic only; confirm the move is legal in this position.
    const std::vector<Move> moves = chessgo::legalMoves(board);
    if (std::find(moves.begin(), moves.end(), move) == moves.end()) {
        return Move(Move::NO_MOVE);
    }
    return move;
}

}  // namespace chessgo
