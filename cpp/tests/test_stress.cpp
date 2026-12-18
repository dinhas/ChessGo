#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "chessgo/game.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace stress_detail {

struct Counts {
    int games = 0;
    int checkmate = 0;
    int stalemate = 0;
    int insufficient = 0;
    int fiftyMove = 0;
    int threefold = 0;
    int adjudicatedCap = 0;
    long long totalPlies = 0;
    int maxPlies = 0;
    int minPlies = 1000000;
};

void runRandomGame(std::uint64_t seed, Counts& counts) {
    std::mt19937_64 rng(seed);
    Game game;
    int plies = 0;

    while (plies < kAdjudicationPlyCap) {
        const TerminalStatus status = game.terminalStatus();
        if (status.isTerminal) {
            break;
        }
        const std::vector<Move> moves = game.legalMoves();
        REQUIRE(!moves.empty());
        const Move move = moves[std::uniform_int_distribution<std::size_t>(0, moves.size() - 1)(rng)];
        REQUIRE(game.play(move));
        ++plies;

        if (plies % 32 == 0) {
            Board rebuilt = boardFromFen(game.fen());
            if (rebuilt.hash() != game.board().hash() || rebuilt.getFen() != game.fen()) {
                reportFailure(__FILE__, __LINE__, "state/FEN/hash divergence during random game (seed " +
                                                      std::to_string(seed) + "): " + game.fen());
                return;
            }
        }
    }

    // Validate final state regardless of how the game ended.
    Board rebuilt = boardFromFen(game.fen());
    CHECK_EQ(rebuilt.hash(), game.board().hash());
    CHECK_EQ(rebuilt.getFen(), game.fen());
    CHECK_EQ(rebuilt.pieces(PieceType::KING, Color::WHITE).count(), 1);
    CHECK_EQ(rebuilt.pieces(PieceType::KING, Color::BLACK).count(), 1);
    CHECK(!rebuilt.isAttacked(rebuilt.kingSq(~rebuilt.sideToMove()), rebuilt.sideToMove()));

    const TerminalStatus status = game.terminalStatus();
    if (status.isTerminal) {
        ++counts.games;
        counts.totalPlies += plies;
        counts.maxPlies = plies > counts.maxPlies ? plies : counts.maxPlies;
        counts.minPlies = plies < counts.minPlies ? plies : counts.minPlies;
        if (plies <= 0) {
            reportFailure(__FILE__, __LINE__, "random game ended before any move");
        }
        switch (status.reason) {
            case TerminalReason::Checkmate:
                ++counts.checkmate;
                CHECK_EQ(status.resultForSideToMove, -1);
                CHECK(game.board().inCheck());
                CHECK(game.legalMoves().empty());
                break;
            case TerminalReason::Stalemate:
                ++counts.stalemate;
                CHECK_EQ(status.resultForSideToMove, 0);
                CHECK(!game.board().inCheck());
                CHECK(game.legalMoves().empty());
                break;
            case TerminalReason::InsufficientMaterial:
                ++counts.insufficient;
                CHECK_EQ(status.resultForSideToMove, 0);
                break;
            case TerminalReason::FiftyMoveRule:
                ++counts.fiftyMove;
                CHECK_EQ(status.resultForSideToMove, 0);
                CHECK(game.board().isHalfMoveDraw());
                break;
            case TerminalReason::ThreefoldRepetition:
                ++counts.threefold;
                CHECK_EQ(status.resultForSideToMove, 0);
                CHECK(game.board().isRepetition());
                break;
            case TerminalReason::None:
                reportFailure(__FILE__, __LINE__, "isTerminal=true but reason=None");
                break;
        }
    } else {
        // Cap-adjudicated draw for stress testing only; changed state still must be valid.
        CHECK_EQ(plies, kAdjudicationPlyCap);
        CHECK(!game.legalMoves().empty());
        ++counts.games;
        ++counts.adjudicatedCap;
        counts.totalPlies += plies;
        counts.maxPlies = plies > counts.maxPlies ? plies : counts.maxPlies;
        counts.minPlies = plies < counts.minPlies ? plies : counts.minPlies;
    }
}

void runRandomGames(int expectedGames, std::uint64_t seedBase) {
    Counts counts;
    for (int gameIndex = 0; gameIndex < expectedGames; ++gameIndex) {
        runRandomGame(seedBase + static_cast<std::uint64_t>(gameIndex), counts);
        if (currentFailures() != 0) {
            std::printf("    stopping stress run after failure in game %d\n", gameIndex);
            return;
        }
    }
    CHECK_EQ(counts.games, expectedGames);
    CHECK(counts.totalPlies > 0);
    if (counts.minPlies == 1000000) {
        counts.minPlies = 0;
    }
    std::printf(
        "    random games: %d | mate %d, stalemate %d, insufficient %d, 50-move %d, threefold %d, cap-draw %d | "
        "plies avg %.1f min %d max %d\n",
        counts.games, counts.checkmate, counts.stalemate, counts.insufficient, counts.fiftyMove, counts.threefold,
        counts.adjudicatedCap, counts.games > 0 ? static_cast<double>(counts.totalPlies) / counts.games : 0.0,
        counts.minPlies, counts.maxPlies);
    CHECK(counts.adjudicatedCap < counts.games);  // real rules must end the vast majority of games
}

}  // namespace stress_detail

TEST(stress_random_games_500) { stress_detail::runRandomGames(500, 0xC0FFEE1234ULL); }

TEST(heavy_stress_random_games_10000) { stress_detail::runRandomGames(10000, 0xBADC0FFEE0DDF00DULL); }

}  // namespace chessgo::test
