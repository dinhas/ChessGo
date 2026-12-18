#include <cstdint>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "chessgo/game.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace invariants_detail {

struct Snapshot {
    std::string fen;
    std::uint64_t hash;
};

void checkStateConsistent(const Game& game, const std::string& context) {
    const std::string fen = game.fen();
    Board rebuilt;
    try {
        rebuilt = boardFromFen(fen);
    } catch (const std::exception& error) {
        reportFailure(__FILE__, __LINE__, context + ": FEN failed validation (" + error.what() + "): " + fen);
        return;
    }
    if (rebuilt.hash() != game.board().hash()) {
        reportFailure(__FILE__, __LINE__, context + ": hash differs after FEN round-trip for " + fen);
    }
    if (rebuilt.getFen() != fen) {
        reportFailure(__FILE__, __LINE__, context + ": FEN changed on round-trip: " + fen + " -> " + rebuilt.getFen());
    }
    if (game.board().inCheck() && game.legalMoves().empty()) {
        if (game.terminalStatus().reason != TerminalReason::Checkmate) {
            reportFailure(__FILE__, __LINE__, context + ": checkmate not classified as checkmate: " + fen);
        }
    }
}

void runPlayoutWithUnmake(std::string_view startFen, std::uint64_t seed, int maxPlies, bool checkAllMoveText) {
    Game game(startFen);
    std::mt19937_64 rng(seed);
    std::vector<Snapshot> snapshots;
    const std::string initialFen = game.fen();
    const std::uint64_t initialHash = game.board().hash();

    for (int ply = 0; ply < maxPlies; ++ply) {
        const TerminalStatus status = game.terminalStatus();
        if (status.isTerminal) {
            break;
        }

        const std::vector<Move> moves = game.legalMoves();
        REQUIRE(!moves.empty());

        if (checkAllMoveText) {
            for (const Move move : moves) {
                const std::string text = Game::moveToUci(move);
                if (Game::uciToMove(game.board(), text) != move) {
                    reportFailure(__FILE__, __LINE__, "UCI text failed to round-trip: " + text + " in " + game.fen());
                }
            }
        }

        // An illegal move must leave the game completely untouched.
        const std::string beforeFen = game.fen();
        const std::uint64_t beforeHash = game.board().hash();
        if (game.play(Move(Move::NO_MOVE)) || game.play(Move(Move::NULL_MOVE))) {
            reportFailure(__FILE__, __LINE__, "illegal move was accepted in " + beforeFen);
        }
        if (game.fen() != beforeFen || game.board().hash() != beforeHash) {
            reportFailure(__FILE__, __LINE__, "illegal move modified the position " + beforeFen);
        }

        snapshots.push_back(Snapshot{beforeFen, beforeHash});
        const Color sideBefore = game.sideToMove();
        const std::size_t plyBefore = game.ply();
        const Move chosen = moves[std::uniform_int_distribution<std::size_t>(0, moves.size() - 1)(rng)];
        REQUIRE(game.play(chosen));
        if (game.sideToMove() == sideBefore) {
            reportFailure(__FILE__, __LINE__, "side to move did not flip after " + Game::moveToUci(chosen));
        }
        if (game.ply() != plyBefore + 1) {
            reportFailure(__FILE__, __LINE__, "ply counter did not increase after " + Game::moveToUci(chosen));
        }
        checkStateConsistent(game, "after " + Game::moveToUci(chosen));
    }

    // Unmake everything one move at a time and verify exact restoration.
    while (!snapshots.empty()) {
        const Snapshot expected = snapshots.back();
        snapshots.pop_back();
        REQUIRE(game.unmake());
        if (game.fen() != expected.fen) {
            reportFailure(__FILE__, __LINE__, "FEN after unmake mismatch: expected " + expected.fen + ", got " + game.fen());
        }
        if (game.board().hash() != expected.hash) {
            reportFailure(__FILE__, __LINE__, "hash after unmake mismatch for " + expected.fen);
        }
    }
    CHECK_EQ(game.fen(), initialFen);
    CHECK_EQ(game.board().hash(), initialHash);
    CHECK_EQ(game.ply(), static_cast<std::size_t>(0));
    CHECK(!game.unmake());
}

}  // namespace invariants_detail

TEST(invariants_play_unmake_startpos) {
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        invariants_detail::runPlayoutWithUnmake(kStartFen, seed, 120, true);
    }
}

TEST(invariants_play_unmake_special_positions) {
    struct Case {
        const char* fen;
        int maxPlies;
    };
    static constexpr Case kCases[] = {
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 100},
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 100},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", 60},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 100},
        {"8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 60},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 80},
        {"4k3/4R3/8/8/8/8/8/4K3 b - - 0 1", 60},
    };
    std::uint64_t seed = 100;
    for (const Case& testCase : kCases) {
        for (int rep = 0; rep < 3; ++rep) {
            invariants_detail::runPlayoutWithUnmake(testCase.fen, seed++, testCase.maxPlies, rep == 0);
        }
    }
}

TEST(invariants_board_copy_independence) {
    Game game("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    const Board original = game.board();
    REQUIRE(game.playUci("e1g1"));
    CHECK_EQ(original.getFen(), std::string("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"));
    CHECK_EQ(original.hash(), boardFromFen(original.getFen()).hash());
    CHECK_NE(game.board().hash(), original.hash());
    CHECK_NE(game.fen(), original.getFen());
}

}  // namespace chessgo::test
