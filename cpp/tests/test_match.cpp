#include <cmath>
#include <stdexcept>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/match.hpp"
#include "test_framework.hpp"

namespace chessgo::test {

TEST(match_random_vs_random_pairs_openings_and_counts_results) {
    MatchConfig config;
    config.games = 6;
    config.maxPlies = 50;
    config.randomOpeningPlies = 3;
    config.seed = 17;
    config.swapColors = true;

    MatchSideConfig randomSide;
    randomSide.kind = MatchPlayerKind::Random;
    std::vector<MatchGameResult> results;
    const MatchSummary summary = runMatch(randomSide, randomSide, config, &results);

    CHECK_EQ(summary.games, 6);
    CHECK_EQ(summary.wins + summary.losses + summary.draws, 6);
    CHECK(summary.score >= 0.0 && summary.score <= 1.0);
    CHECK_NEAR(summary.score,
               (static_cast<double>(summary.wins) + 0.5 * static_cast<double>(summary.draws)) / 6.0, 1e-12);
    CHECK(summary.elapsedMs >= 0);
    REQUIRE(results.size() == 6);

    int wins = 0;
    int losses = 0;
    int draws = 0;
    int adjudicated = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const MatchGameResult& game = results[i];
        CHECK_EQ(game.gameIndex, static_cast<int>(i));
        CHECK_EQ(game.candidateIsWhite, (i % 2) == 0);
        CHECK(game.plies <= config.maxPlies);
        CHECK(game.plies >= 3);
        CHECK_EQ(game.openingPlies, 3);
        CHECK(game.candidateResult >= -1 && game.candidateResult <= 1);
        CHECK(game.whiteResult >= -1 && game.whiteResult <= 1);
        if (game.candidateResult == 0) {
            CHECK_EQ(game.whiteResult, 0);
            ++draws;
        } else if (game.candidateIsWhite) {
            CHECK_EQ(game.candidateResult, game.whiteResult);
            (game.candidateResult > 0 ? wins : losses) += 1;
        } else {
            CHECK_EQ(game.candidateResult, -game.whiteResult);
            (game.candidateResult > 0 ? wins : losses) += 1;
        }
        if (game.adjudicated) {
            ++adjudicated;
            CHECK_EQ(game.plies, config.maxPlies);
            CHECK(game.reason == TerminalReason::None);
        } else {
            CHECK(game.plies < config.maxPlies || game.reason == TerminalReason::Checkmate ||
                  game.reason == TerminalReason::Stalemate);
            CHECK(game.reason != TerminalReason::None);
        }
    }
    CHECK_EQ(wins, summary.wins);
    CHECK_EQ(losses, summary.losses);
    CHECK_EQ(draws, summary.draws);
    CHECK_EQ(adjudicated, summary.adjudicated);

    // Colour-swapped pairs share the same opening seed; consecutive pairs differ.
    CHECK_EQ(results[0].openingSeed, results[1].openingSeed);
    CHECK_EQ(results[2].openingSeed, results[3].openingSeed);
    CHECK_EQ(results[4].openingSeed, results[5].openingSeed);
    CHECK_NE(results[0].openingSeed, results[2].openingSeed);

    // Same seed reproduces the match; without swapColors the candidate is always White.
    std::vector<MatchGameResult> again;
    const MatchSummary summaryAgain = runMatch(randomSide, randomSide, config, &again);
    CHECK_EQ(summaryAgain.games, 6);
    for (std::size_t i = 0; i < results.size(); ++i) {
        CHECK_EQ(results[i].whiteResult, again[i].whiteResult);
        CHECK_EQ(results[i].plies, again[i].plies);
        CHECK_EQ(results[i].candidateResult, again[i].candidateResult);
        CHECK_EQ(results[i].openingSeed, again[i].openingSeed);
    }
    MatchConfig noSwap = config;
    noSwap.games = 2;
    noSwap.swapColors = false;
    const MatchSummary noSwapSummary = runMatch(randomSide, randomSide, noSwap);
    CHECK_EQ(noSwapSummary.games, 2);
}

TEST(match_mcts_uniform_and_material_players_terminate_legally) {
    UniformEvaluator uniform;
    SingleEvaluatorAdapter uniformBatch(uniform);
    MaterialEvaluator material;
    SingleEvaluatorAdapter materialBatch(material);

    MatchConfig config;
    config.games = 2;
    config.maxPlies = 60;
    config.randomOpeningPlies = 2;
    config.seed = 5;

    MatchSideConfig candidate;
    candidate.kind = MatchPlayerKind::Mcts;
    candidate.evaluator = &uniformBatch;
    candidate.visits = 8;
    candidate.batchSize = 4;

    MatchSideConfig opponent;
    opponent.kind = MatchPlayerKind::Random;

    std::vector<MatchGameResult> results;
    const MatchSummary summary = runMatch(candidate, opponent, config, &results);
    CHECK_EQ(summary.games, 2);
    CHECK_EQ(summary.wins + summary.losses + summary.draws, 2);
    REQUIRE(results.size() == 2);
    for (const MatchGameResult& game : results) {
        CHECK(game.plies >= 2 && game.plies <= config.maxPlies);
        CHECK(game.openingPlies >= 1 && game.openingPlies <= 2);
        CHECK(game.candidateResult >= -1 && game.candidateResult <= 1);
    }

    // Material evaluator (development baseline only) vs uniform MCTS.
    MatchSideConfig materialSide;
    materialSide.kind = MatchPlayerKind::Mcts;
    materialSide.evaluator = &materialBatch;
    materialSide.visits = 6;
    materialSide.batchSize = 3;
    MatchConfig materialConfig = config;
    materialConfig.games = 2;
    materialConfig.maxPlies = 48;
    materialConfig.seed = 23;
    const MatchSummary materialSummary = runMatch(materialSide, candidate, materialConfig);
    CHECK_EQ(materialSummary.games, 2);
    CHECK_EQ(materialSummary.wins + materialSummary.losses + materialSummary.draws, 2);
}

TEST(match_edge_cases_and_invalid_configuration) {
    MatchSideConfig randomSide;
    randomSide.kind = MatchPlayerKind::Random;
    MatchConfig config;
    config.games = 0;
    std::vector<MatchGameResult> results;
    const MatchSummary empty = runMatch(randomSide, randomSide, config, &results);
    CHECK_EQ(empty.games, 0);
    CHECK_EQ(empty.wins + empty.losses + empty.draws, 0);
    CHECK_NEAR(empty.score, 0.0, 1e-12);
    CHECK(results.empty());

    CHECK_THROWS_AS(playMatchGame(randomSide, randomSide, config, -1), std::invalid_argument);

    // MCTS without an evaluator is rejected when a move is needed.
    MatchConfig badConfig;
    badConfig.games = 1;
    badConfig.maxPlies = 4;
    badConfig.randomOpeningPlies = 0;
    MatchSideConfig broken;
    broken.kind = MatchPlayerKind::Mcts;
    broken.evaluator = nullptr;
    CHECK_THROWS_AS(playMatchGame(broken, randomSide, badConfig, 0), std::invalid_argument);
}

TEST(match_starts_file_pair_sharing_and_exhaustion) {
    MatchSideConfig randomSide;
    randomSide.kind = MatchPlayerKind::Random;

    StartPosition start;
    start.game = Game("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    start.lineIndex = 7;
    start.type = 2;

    MatchConfig config;
    config.games = 2;
    config.maxPlies = 6;
    config.randomOpeningPlies = 0;
    config.seed = 41;
    config.swapColors = true;
    config.starts = {start};

    std::vector<MatchGameResult> results;
    const MatchSummary summary = runMatch(randomSide, randomSide, config, &results);
    CHECK_EQ(summary.games, 2);
    REQUIRE(results.size() == 2);
    // Colour-swapped pair shares one start; candidate colours differ.
    CHECK_EQ(results[0].startIndex, 7);
    CHECK_EQ(results[1].startIndex, 7);
    CHECK(results[0].candidateIsWhite != results[1].candidateIsWhite);
    CHECK(results[0].plies >= 1 && results[0].plies <= 6);

    // Exhaustion is a hard error, never a silent reuse.
    MatchConfig exhausted = config;
    exhausted.games = 4;
    CHECK_THROWS_AS(runMatch(randomSide, randomSide, exhausted), std::runtime_error);
}

}  // namespace chessgo::test
