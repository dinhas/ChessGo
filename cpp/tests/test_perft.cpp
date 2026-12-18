#include <cstdint>
#include <string>
#include <string_view>

#include "chessgo/game.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace {

std::uint64_t perft(Board& board, int depth) {
    if (depth <= 0) {
        return 1;
    }
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);
    if (depth == 1) {
        return static_cast<std::uint64_t>(moves.size());
    }
    std::uint64_t nodes = 0;
    for (const Move move : moves) {
        board.makeMove(move);
        nodes += perft(board, depth - 1);
        board.unmakeMove(move);
    }
    return nodes;
}

void checkPerft(std::string_view fen, int depth, std::uint64_t expected) {
    Board board = boardFromFen(fen);
    const std::string fenBefore = board.getFen();
    const std::uint64_t hashBefore = board.hash();
    const std::uint64_t nodes = perft(board, depth);
    if (nodes != expected) {
        reportFailure(__FILE__, __LINE__, "perft mismatch for FEN \"" + std::string(fen) + "\" depth " +
                                              std::to_string(depth) + ": expected " + std::to_string(expected) +
                                              ", got " + std::to_string(nodes));
    }
    if (board.getFen() != fenBefore || board.hash() != hashBefore) {
        reportFailure(__FILE__, __LINE__, "perft left the board modified for FEN \"" + std::string(fen) + "\"");
    }
}

}  // namespace

// Standard perft positions from the Chess Programming Wiki.
// Expected values are public reference data, not engine-derived.

TEST(perft_startpos) {
    constexpr std::string_view fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    checkPerft(fen, 1, 20);
    checkPerft(fen, 2, 400);
    checkPerft(fen, 3, 8902);
    checkPerft(fen, 4, 197281);
    checkPerft(fen, 5, 4865609);
}

TEST(heavy_perft_startpos_d6) { checkPerft("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324ULL); }

TEST(perft_kiwipete) {
    constexpr std::string_view fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    checkPerft(fen, 1, 48);
    checkPerft(fen, 2, 2039);
    checkPerft(fen, 3, 97862);
    checkPerft(fen, 4, 4085603);
}

TEST(heavy_perft_kiwipete_d5) {
    checkPerft("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690ULL);
}

TEST(perft_position3) {
    constexpr std::string_view fen = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    checkPerft(fen, 1, 14);
    checkPerft(fen, 2, 191);
    checkPerft(fen, 3, 2812);
    checkPerft(fen, 4, 43238);
    checkPerft(fen, 5, 674624);
}

TEST(heavy_perft_position3_d6) { checkPerft("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083ULL); }

TEST(perft_position4) {
    constexpr std::string_view fen = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    checkPerft(fen, 1, 6);
    checkPerft(fen, 2, 264);
    checkPerft(fen, 3, 9467);
    checkPerft(fen, 4, 422333);
}

TEST(heavy_perft_position4_d5) {
    checkPerft("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292ULL);
}

TEST(perft_position4_mirrored) {
    constexpr std::string_view fen = "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1";
    checkPerft(fen, 1, 6);
    checkPerft(fen, 2, 264);
    checkPerft(fen, 3, 9467);
    checkPerft(fen, 4, 422333);
}

TEST(perft_position5) {
    constexpr std::string_view fen = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    checkPerft(fen, 1, 44);
    checkPerft(fen, 2, 1486);
    checkPerft(fen, 3, 62379);
    checkPerft(fen, 4, 2103487);
}

TEST(heavy_perft_position5_d5) {
    checkPerft("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194ULL);
}

TEST(perft_position6) {
    constexpr std::string_view fen = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
    checkPerft(fen, 1, 46);
    checkPerft(fen, 2, 2079);
    checkPerft(fen, 3, 89890);
    checkPerft(fen, 4, 3894594);
}

TEST(heavy_perft_position6_d5) {
    checkPerft("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551ULL);
}

// Edge-case suite (TalkChess / Chess Programming Wiki "Perft Results" edge cases):
// illegal en passant, castling through/out of/into check, castling rights, checks,
// promotions (including underpromotion), stalemate and checkmate leaves.
TEST(perft_edge_cases) {
    struct Case {
        const char* fen;
        int depth;
        std::uint64_t nodes;
    };
    static constexpr Case kCases[] = {
        // Illegal en-passant captures (pinned pawn).
        {"3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888ULL},
        {"8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133ULL},
        // En-passant capture gives check.
        {"8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467ULL},
        // Short castling gives check.
        {"5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072ULL},
        // Long castling gives check.
        {"3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711ULL},
        // Castling rights lost after rook capture / rook move.
        {"r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206ULL},
        // Castling prevented by attacked squares.
        {"r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476ULL},
        // Promotion out of check.
        {"2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001ULL},
        // Discovered check.
        {"8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658ULL},
        // Promotion to give check.
        {"4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342ULL},
        // Underpromotion to give check.
        {"8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683ULL},
        // Self-stalemate.
        {"K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217ULL},
        // Stalemate and checkmate leaves.
        {"8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584ULL},
        {"8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527ULL},
    };
    for (const Case& testCase : kCases) {
        checkPerft(testCase.fen, testCase.depth, testCase.nodes);
    }
}

}  // namespace chessgo::test
