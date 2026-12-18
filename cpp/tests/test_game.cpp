#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "chessgo/game.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace {

bool hasLegalUci(const Board& board, std::string_view text) {
    return Game::uciToMove(board, text) != Move(Move::NO_MOVE);
}

void expectInvalidFen(std::string_view fen) {
    CHECK_THROWS_AS(Game(std::string(fen)), std::invalid_argument);
}

}  // namespace

TEST(game_startpos_basics) {
    Game game;
    CHECK_EQ(game.fen(), std::string(kStartFen));
    CHECK(game.sideToMove() == Color::WHITE);
    CHECK_EQ(game.ply(), static_cast<std::size_t>(0));
    CHECK_EQ(game.legalMoves().size(), static_cast<std::size_t>(20));
    CHECK(!game.terminalStatus().isTerminal);
    CHECK(!game.unmake());

    const Board& board = game.board();
    CHECK(board.pieces(PieceType::PAWN, Color::WHITE) == 0xFF00ULL);
    CHECK(board.pieces(PieceType::PAWN, Color::BLACK) == (0xFFULL << 48));
    CHECK(board.at(chess::Square("e1")) == chess::Piece(PieceType::KING, Color::WHITE));
    CHECK(board.at(chess::Square("d8")) == chess::Piece(PieceType::QUEEN, Color::BLACK));
    CHECK(board.at(chess::Square("e4")) == chess::Piece::NONE);

    CHECK(hasLegalUci(board, "e2e4"));
    CHECK(hasLegalUci(board, "g1f3"));
    CHECK(!hasLegalUci(board, "e2e5"));
    CHECK(!hasLegalUci(board, "e7e5"));
}

TEST(game_uci_move_parsing_and_formatting) {
    const Board start = boardFromFen(kStartFen);
    CHECK(!hasLegalUci(start, ""));
    CHECK(!hasLegalUci(start, "e2e"));
    CHECK(!hasLegalUci(start, "e2e4x"));
    CHECK(!hasLegalUci(start, "e2e4 "));
    CHECK(!hasLegalUci(start, "E2E4"));
    CHECK(!hasLegalUci(start, "e2e9"));
    CHECK(!hasLegalUci(start, "i2i4"));
    CHECK(!hasLegalUci(start, "e2 e4"));
    CHECK(!hasLegalUci(start, "e2e4q"));
    CHECK(!hasLegalUci(start, "0000"));
    CHECK(!hasLegalUci(start, "e7e5"));  // opponent's piece

    const Move e4 = Game::uciToMove(start, "e2e4");
    CHECK(e4 != Move(Move::NO_MOVE));
    CHECK_EQ(Game::moveToUci(e4), std::string("e2e4"));
    CHECK(e4.typeOf() == Move::NORMAL);
    CHECK(e4.from() == chess::Square("e2"));
    CHECK(e4.to() == chess::Square("e4"));

    // A syntactically valid promotion coordinate is rejected when no promotion exists.
    CHECK(!hasLegalUci(start, "e2e4q"));

    // Ensure every legal start move round-trips through text, and all are unique.
    std::vector<std::string> texts;
    for (const Move move : legalMoves(start)) {
        const std::string text = Game::moveToUci(move);
        CHECK_EQ(text.size(), static_cast<std::size_t>(4));
        CHECK_EQ(Game::uciToMove(start, text), move);
        texts.push_back(text);
    }
    std::sort(texts.begin(), texts.end());
    CHECK(std::adjacent_find(texts.begin(), texts.end()) == texts.end());
}

TEST(game_play_and_unmake_basic) {
    Game game;
    CHECK(game.playUci("e2e4"));
    CHECK_EQ(game.ply(), static_cast<std::size_t>(1));
    CHECK(game.sideToMove() == Color::BLACK);
    // Exact en-passant convention: no black pawn can legally capture on e3, so the
    // FEN carries "-" rather than a nominal "e3" target square.
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));

    CHECK(!game.playUci("e2e4"));  // white pawn no longer on e2
    CHECK(!game.play(Move(Move::NO_MOVE)));
    CHECK(!game.playUci("e7e4"));  // illegal pawn jump
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));

    CHECK(game.playUci("e7e5"));
    CHECK_EQ(game.ply(), static_cast<std::size_t>(2));
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"));

    CHECK(game.unmake());
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));
    CHECK(game.unmake());
    CHECK_EQ(game.fen(), std::string(kStartFen));
    CHECK(!game.unmake());
}

TEST(game_exact_en_passant_square_and_capture) {
    Game game;
    REQUIRE(game.playUci("e2e4"));
    REQUIRE(game.playUci("a7a6"));  // keep the black d-pawn at home for now
    REQUIRE(game.playUci("e4e5"));
    REQUIRE(game.playUci("d7d5"));
    // White's e5 pawn can legally capture d6 en passant, so the target is recorded.
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"));
    const Move ep = Game::uciToMove(game.board(), "e5d6");
    REQUIRE(ep != Move(Move::NO_MOVE));
    CHECK(ep.typeOf() == Move::ENPASSANT);
    CHECK_EQ(Game::moveToUci(ep), std::string("e5d6"));
    REQUIRE(game.play(ep));
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/1pp1pppp/p2P4/8/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3"));
    CHECK(game.board().pieces(PieceType::PAWN, Color::BLACK).count() == 7);
    CHECK(game.board().at(chess::Square("d5")) == chess::Piece::NONE);
    CHECK(game.board().at(chess::Square("d6")) == chess::Piece(PieceType::PAWN, Color::WHITE));
    REQUIRE(game.unmake());
    CHECK_EQ(game.fen(), std::string("rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"));
}

TEST(game_pinned_en_passant_is_illegal) {
    // Black pawn d4 is pinned to the king on a4 by the white rook on h4 along the
    // fourth rank. Capturing e3 en passant would remove both blockers, exposing check.
    const Game game("8/8/8/8/k2pP2R/8/8/4K3 b - e3 0 1");
    const std::vector<Move> moves = game.legalMoves();
    CHECK(!moves.empty());
    CHECK(!hasLegalUci(game.board(), "d4e3"));
    for (const Move move : moves) {
        CHECK(move.typeOf() != Move::ENPASSANT);
    }
}

TEST(game_castling_both_sides_and_unmake) {
    const std::string fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";

    {
        Game game(fen);
        const Move kingSide = Game::uciToMove(game.board(), "e1g1");
        REQUIRE(kingSide != Move(Move::NO_MOVE));
        CHECK(kingSide.typeOf() == Move::CASTLING);
        CHECK_EQ(Game::moveToUci(kingSide), std::string("e1g1"));
        REQUIRE(game.play(kingSide));
        CHECK_EQ(game.fen(), std::string("r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1"));
        CHECK(game.board().at(chess::Square("g1")) == chess::Piece(PieceType::KING, Color::WHITE));
        CHECK(game.board().at(chess::Square("f1")) == chess::Piece(PieceType::ROOK, Color::WHITE));
        CHECK(game.board().at(chess::Square("e1")) == chess::Piece::NONE);
        CHECK(game.board().at(chess::Square("h1")) == chess::Piece::NONE);
        REQUIRE(game.unmake());
        CHECK_EQ(game.fen(), fen);
    }

    {
        Game game(fen);
        const Move queenSide = Game::uciToMove(game.board(), "e1c1");
        REQUIRE(queenSide != Move(Move::NO_MOVE));
        CHECK(queenSide.typeOf() == Move::CASTLING);
        CHECK_EQ(Game::moveToUci(queenSide), std::string("e1c1"));
        REQUIRE(game.play(queenSide));
        CHECK_EQ(game.fen(), std::string("r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1"));
        CHECK(game.board().at(chess::Square("c1")) == chess::Piece(PieceType::KING, Color::WHITE));
        CHECK(game.board().at(chess::Square("d1")) == chess::Piece(PieceType::ROOK, Color::WHITE));
        CHECK(game.board().at(chess::Square("a1")) == chess::Piece::NONE);
        REQUIRE(game.unmake());
        CHECK_EQ(game.fen(), fen);
    }

    // Castling through check is illegal: the bishop on b5 attacks f1, so kingside
    // castling is forbidden while queenside castling remains legal.
    const Game blocked("r3k2r/8/8/1b6/8/8/8/R3K2R w KQkq - 0 1");
    CHECK(!blocked.board().inCheck());
    CHECK(!hasLegalUci(blocked.board(), "e1g1"));
    CHECK(hasLegalUci(blocked.board(), "e1c1"));
}

TEST(game_promotions_all_four_pieces) {
    const std::string fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
    const Board board = boardFromFen(fen);
    for (const char* text : {"a7a8q", "a7a8r", "a7a8b", "a7a8n"}) {
        const Move move = Game::uciToMove(board, text);
        REQUIRE(move != Move(Move::NO_MOVE));
        CHECK(move.typeOf() == Move::PROMOTION);
        CHECK_EQ(Game::moveToUci(move), std::string(text));
    }
    CHECK(!hasLegalUci(board, "a7a8"));
    CHECK(!hasLegalUci(board, "a7a8k"));
    CHECK(!hasLegalUci(board, "a7a8p"));
    CHECK(!hasLegalUci(board, "a7a8Q"));

    Game game(fen);
    REQUIRE(game.playUci("a7a8n"));
    CHECK_EQ(game.fen(), std::string("N3k3/8/8/8/8/8/8/4K3 b - - 0 1"));
    CHECK(game.board().at(chess::Square("a8")) == chess::Piece(PieceType::KNIGHT, Color::WHITE));
    CHECK(game.board().at(chess::Square("a7")) == chess::Piece::NONE);
    CHECK(game.terminalStatus().reason == TerminalReason::InsufficientMaterial);
    REQUIRE(game.unmake());
    CHECK_EQ(game.fen(), fen);
}

TEST(game_capture_promotion_with_check) {
    // White pawn b7 captures the rook on a8 and promotes with check along the 8th rank.
    Game game("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1");
    const Move move = Game::uciToMove(game.board(), "b7a8q");
    REQUIRE(move != Move(Move::NO_MOVE));
    CHECK(move.typeOf() == Move::PROMOTION);
    CHECK(game.board().isCapture(move));
    REQUIRE(game.play(move));
    CHECK(game.board().at(chess::Square("a8")) == chess::Piece(PieceType::QUEEN, Color::WHITE));
    CHECK(game.board().at(chess::Square("b7")) == chess::Piece::NONE);
    REQUIRE(game.unmake());
    CHECK_EQ(game.fen(), std::string("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1"));
}

TEST(game_fools_mate) {
    Game game;
    REQUIRE(game.playUci("f2f3"));
    REQUIRE(game.playUci("e7e5"));
    REQUIRE(game.playUci("g2g4"));
    REQUIRE(game.playUci("d8h4"));
    CHECK(game.board().inCheck());
    const TerminalStatus status = game.terminalStatus();
    CHECK(status.isTerminal);
    CHECK(status.reason == TerminalReason::Checkmate);
    CHECK_EQ(status.resultForSideToMove, -1);
    CHECK(game.legalMoves().empty());
    CHECK_EQ(game.ply(), static_cast<std::size_t>(4));
}

TEST(game_stalemate) {
    const Game game("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(!game.board().inCheck());
    CHECK(game.legalMoves().empty());
    const TerminalStatus status = game.terminalStatus();
    CHECK(status.isTerminal);
    CHECK(status.reason == TerminalReason::Stalemate);
    CHECK_EQ(status.resultForSideToMove, 0);
}

TEST(game_checkmate_on_100th_halfmove_takes_priority) {
    // Checkmate is checked before the fifty-move rule, as FIDE rules require.
    const Game game("7k/6Q1/5K2/8/8/8/8/8 b - - 100 60");
    const TerminalStatus status = game.terminalStatus();
    CHECK(status.isTerminal);
    CHECK(status.reason == TerminalReason::Checkmate);
    CHECK_EQ(status.resultForSideToMove, -1);
}

TEST(game_fifty_move_rule) {
    const std::string base = "8/8/8/4k3/8/8/8/R3K3 w Q - ";
    {
        const Game draw(base + "100 60");
        const TerminalStatus status = draw.terminalStatus();
        CHECK(status.isTerminal);
        CHECK(status.reason == TerminalReason::FiftyMoveRule);
        CHECK_EQ(status.resultForSideToMove, 0);
    }
    {
        const Game notDraw(base + "99 60");
        CHECK(!notDraw.terminalStatus().isTerminal);
    }
}

TEST(game_insufficient_material) {
    for (const char* fen : {
             "8/8/8/4k3/8/8/8/4K3 w - - 0 1",
             "8/8/8/4k3/8/8/8/4KB2 w - - 0 1",
             "8/8/8/4k3/8/8/8/4KN2 w - - 0 1",
         }) {
        const Game game(fen);
        const TerminalStatus status = game.terminalStatus();
        CHECK(status.isTerminal);
        CHECK(status.reason == TerminalReason::InsufficientMaterial);
        CHECK_EQ(status.resultForSideToMove, 0);
    }
    // King and rook vs king is sufficient mating material.
    const Game rookEnding("8/8/8/4k3/8/8/8/R3K3 w Q - 0 1");
    CHECK(!rookEnding.terminalStatus().isTerminal);
}

TEST(game_threefold_repetition) {
    Game game;
    const char* shuffle[] = {"g1f3", "g8f6", "f3g1", "f6g8"};
    for (int cycle = 0; cycle < 2; ++cycle) {
        for (const char* text : shuffle) {
            REQUIRE(game.playUci(text));
        }
        if (cycle == 0) {
            // Initial position has now appeared twice: not yet a draw.
            CHECK(!game.terminalStatus().isTerminal);
        }
    }
    // Initial position has now appeared three times (plies 0, 4 and 8).
    const TerminalStatus status = game.terminalStatus();
    CHECK(status.isTerminal);
    CHECK(status.reason == TerminalReason::ThreefoldRepetition);
    CHECK_EQ(status.resultForSideToMove, 0);
    REQUIRE(game.unmake());
    CHECK(!game.terminalStatus().isTerminal);
}

TEST(game_repetition_resets_with_irreversible_move) {
    Game game;
    REQUIRE(game.playUci("g1f3"));
    REQUIRE(game.playUci("g8f6"));
    REQUIRE(game.playUci("f3g1"));
    REQUIRE(game.playUci("f6g8"));
    REQUIRE(game.playUci("g1f3"));
    REQUIRE(game.playUci("g8f6"));
    REQUIRE(game.playUci("f3g1"));
    // Black plays a pawn move instead of repeating; the old positions are gone.
    REQUIRE(game.playUci("e7e5"));
    CHECK(!game.terminalStatus().isTerminal);
    // The initial position cannot recur now that a black pawn has moved.
    REQUIRE(game.playUci("g1f3"));
    REQUIRE(game.playUci("b8c6"));
    REQUIRE(game.playUci("f3g1"));
    REQUIRE(game.playUci("c6b8"));
    CHECK(!game.terminalStatus().isTerminal);
}

TEST(game_fen_validation_rejects_illegal_positions) {
    expectInvalidFen("");
    expectInvalidFen("not a fen at all");
    expectInvalidFen("8/8/8/8/8/8/8/4K3 w - - 0 1");                        // missing black king
    expectInvalidFen("4k3/8/8/8/8/8/8/8 w - - 0 1");                        // missing white king
    expectInvalidFen("4k3/8/8/8/8/8/8/3KK3 w - - 0 1");                     // two white kings
    expectInvalidFen("8/8/8/8/8/8/4k3/4K3 w - - 0 1");                      // adjacent kings
    expectInvalidFen("4k3/8/8/8/8/8/8/P3K3 w - - 0 1");                     // pawn on rank 1
    expectInvalidFen("4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1");              // nine white pawns
    expectInvalidFen("4k3/4R3/8/8/8/8/8/4K3 w - - 0 1");                    // side not to move is in check
    expectInvalidFen("4k3/8/8/8/8/8/8/4K3 x - - 0 1");                      // bad side to move
}

TEST(game_fen_validation_accepts_legal_edge_cases) {
    // Side to move is in check: legal and accepted.
    CHECK_NOTHROW(Game("4k3/4R3/8/8/8/8/8/4K3 b - - 0 1"));
    // Non-canonical but legal FEN with an EP square that cannot be used is accepted by
    // the parser; the game's own exact play never creates such squares.
    CHECK_NOTHROW(boardFromFen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"));
    // Black pawn on the 7th rank (not a back rank) is fine.
    CHECK_NOTHROW(Game("4k3/p7/8/8/8/8/8/4K3 w - - 0 1"));
}

}  // namespace chessgo::test
