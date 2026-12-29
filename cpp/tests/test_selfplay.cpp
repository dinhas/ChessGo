#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/selfplay.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace selfplay_detail {

class UniformMockEvaluator final : public BatchedEvaluator {
   public:
    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override {
        std::vector<Evaluation> evaluations;
        evaluations.reserve(requests.size());
        for (const EvaluationRequest& request : requests) {
            Evaluation evaluation;
            evaluation.value = 0.25f;
            const std::size_t moveCount = request.legal != nullptr ? request.legal->size() : 0;
            evaluation.policy.assign(moveCount, 1.0f);
            evaluations.push_back(std::move(evaluation));
        }
        return evaluations;
    }
};

// Concentrates almost all prior mass on one UCI move so the search plays it.
class ConcentratedMockEvaluator final : public BatchedEvaluator {
   public:
    explicit ConcentratedMockEvaluator(std::string targetUci) : targetUci_(std::move(targetUci)) {}

    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override {
        std::vector<Evaluation> evaluations;
        evaluations.reserve(requests.size());
        for (const EvaluationRequest& request : requests) {
            Evaluation evaluation;
            evaluation.value = 0.0f;
            const std::size_t moveCount = request.legal != nullptr ? request.legal->size() : 0;
            evaluation.policy.assign(moveCount, 1.0f);
            if (request.legal != nullptr) {
                for (std::size_t i = 0; i < request.legal->size(); ++i) {
                    if (Game::moveToUci((*request.legal)[i]) == targetUci_) {
                        evaluation.policy[i] = 100.0f;
                    }
                }
            }
            evaluations.push_back(std::move(evaluation));
        }
        return evaluations;
    }

   private:
    std::string targetUci_;
};

SelfPlayConfig testConfig() {
    SelfPlayConfig config;
    config.visits = 16;
    config.batchSize = 4;
    config.temperature = 0.8f;
    config.temperatureDecay = 0.93f;
    config.dirichletAlpha = 0.2f;
    config.dirichletEpsilon = 0.25f;
    config.maxPlies = 6;
    config.generation = 3;
    return config;
}

}  // namespace selfplay_detail

TEST(selfplay_temperature_decays_every_two_plies) {
    const SelfPlayConfig config = selfplay_detail::testConfig();
    CHECK_NEAR(selfPlayTemperature(config, 0), 0.8, 1e-6);
    CHECK_NEAR(selfPlayTemperature(config, 1), 0.8, 1e-6);
    CHECK_NEAR(selfPlayTemperature(config, 2), 0.8 * 0.93, 1e-6);
    CHECK_NEAR(selfPlayTemperature(config, 3), 0.8 * 0.93, 1e-6);
    CHECK_NEAR(selfPlayTemperature(config, 4), 0.8 * 0.93 * 0.93, 1e-6);
}

TEST(selfplay_half_bits_basics) {
    CHECK_EQ(floatToHalfBits(0.0f), 0x0000);
    CHECK_EQ(floatToHalfBits(1.0f), 0x3C00);
    CHECK_EQ(floatToHalfBits(-1.0f), 0xBC00);
    CHECK_EQ(floatToHalfBits(0.5f), 0x3800);
    CHECK_EQ(floatToHalfBits(-0.5f), 0xB800);
    CHECK_EQ(floatToHalfBits(std::numeric_limits<float>::quiet_NaN()), 0x7E00);
}

TEST(selfplay_capped_game_is_adjudicated_with_zero_values) {
    selfplay_detail::UniformMockEvaluator evaluator;
    SelfPlayConfig config = selfplay_detail::testConfig();
    SelfPlayGameResult result;
    std::vector<float> rootQ;
    const Game start;
    const std::vector<ReplayRecord> records =
        playSelfPlayGame(evaluator, config, 7, 12345, &start, 0, -1, &result, &rootQ);

    REQUIRE(static_cast<int>(records.size()) == config.maxPlies);
    CHECK(result.adjudicated);
    CHECK_EQ(result.whiteResult, 0);
    REQUIRE(static_cast<int>(rootQ.size()) == config.maxPlies);
    for (int i = 0; i < config.maxPlies; ++i) {
        const ReplayRecord& record = records[static_cast<std::size_t>(i)];
        CHECK_EQ(static_cast<int>(record.value), 0);
        CHECK((record.flags & 2) != 0);                    // adjudicated bit
        CHECK_EQ((record.flags & 1) != 0, i % 2 == 1);     // side-to-move bit alternates, White first
        CHECK_EQ(static_cast<int>(record.ply), i);
        CHECK_EQ(record.gameId, 7u);
        CHECK_EQ(record.generation, 3u);
        CHECK(std::isfinite(rootQ[static_cast<std::size_t>(i)]));
        CHECK(rootQ[static_cast<std::size_t>(i)] >= -1.0f && rootQ[static_cast<std::size_t>(i)] <= 1.0f);
        std::uint32_t probabilitySum = 0;
        for (const std::uint16_t probability : record.policyProbability) {
            probabilitySum += probability;
        }
        // quantizePolicyTarget uses per-entry lround(p * 65535) (plus a floor of
        // 1 for tiny positive weights), so up to kReplayTopK entries can round
        // slightly past 65535; training renormalizes.
        CHECK(std::abs(static_cast<long long>(probabilitySum) - 65535LL) <= kReplayTopK);
        CHECK(record.legalMoveCount >= 20);
        for (int legal = 1; legal < record.legalMoveCount; ++legal) {
            CHECK(record.legalMoveIndex[static_cast<std::size_t>(legal - 1)] <
                  record.legalMoveIndex[static_cast<std::size_t>(legal)]);
        }
    }
}

TEST(selfplay_mate_in_one_backfills_white_win) {
    // White: Qe7 + Kg6 vs Black Kg8 (not in check). Qg7 is checkmate (queen
    // defended by the king, every flight square covered).
    selfplay_detail::ConcentratedMockEvaluator evaluator("e7g7");
    SelfPlayConfig config = selfplay_detail::testConfig();
    config.visits = 32;
    config.batchSize = 8;
    config.temperature = 0.001f;  // sampleMove -> bestMove
    config.maxPlies = 512;
    SelfPlayGameResult result;
    std::vector<float> rootQ;
    const Game start("6k1/4Q3/6K1/8/8/8/8/8 w - - 0 1");
    const std::vector<ReplayRecord> records =
        playSelfPlayGame(evaluator, config, 9, 999, &start, 0, -1, &result, &rootQ);

    REQUIRE(static_cast<int>(records.size()) == 1);
    CHECK(!result.adjudicated);
    CHECK_EQ(result.whiteResult, 1);
    CHECK(result.reason == TerminalReason::Checkmate);
    CHECK_EQ(static_cast<int>(records[0].value), 1);  // White to move, White won
    CHECK_EQ(records[0].flags & 1, 0);
}

TEST(selfplay_mate_in_one_backfills_black_win) {
    // Black: Qe2 + Kg3 vs White Kg1 (not in check). Qg2 is checkmate.
    selfplay_detail::ConcentratedMockEvaluator evaluator("e2g2");
    SelfPlayConfig config = selfplay_detail::testConfig();
    config.visits = 32;
    config.batchSize = 8;
    config.temperature = 0.001f;
    config.maxPlies = 512;
    SelfPlayGameResult result;
    std::vector<float> rootQ;
    const Game start("8/8/8/8/8/6k1/4q3/6K1 b - - 0 1");
    const std::vector<ReplayRecord> records =
        playSelfPlayGame(evaluator, config, 10, 1001, &start, 0, -1, &result, &rootQ);

    REQUIRE(static_cast<int>(records.size()) == 1);
    CHECK(!result.adjudicated);
    CHECK_EQ(result.whiteResult, -1);
    CHECK(result.reason == TerminalReason::Checkmate);
    CHECK_EQ(static_cast<int>(records[0].value), 1);  // Black to move, Black won
    CHECK_EQ(records[0].flags & 1, 1);
}

TEST(selfplay_run_writes_verified_shard_and_atomic_sidecars) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "chessgo_test_selfplay_run";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    selfplay_detail::UniformMockEvaluator evaluator;
    SelfPlayConfig config = selfplay_detail::testConfig();
    config.outputDir = dir.string();
    config.maxPlies = 4;
    config.shardSize = 100;
    config.generation = 2;
    config.workerId = 1;
    config.gameIdBase = 10;

    const SelfPlaySummary summary = runSelfPlay(evaluator, config, 2);
    CHECK_EQ(summary.games, 2);
    CHECK_EQ(summary.positions, 8);
    CHECK_EQ(summary.adjudicated, 2);

    int cgrCount = 0;
    int qCount = 0;
    int jsonCount = 0;
    int tmpCount = 0;
    std::filesystem::path shardPath;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.size() >= 4 && name.substr(name.size() - 4) == ".tmp") {
            ++tmpCount;
        } else if (name.size() >= 4 && name.substr(name.size() - 4) == ".cgr") {
            ++cgrCount;
            shardPath = entry.path();
        } else if (name.size() >= 6 && name.substr(name.size() - 6) == ".cgr.q") {
            ++qCount;
        } else if (name.size() >= 9 && name.substr(name.size() - 9) == ".cgr.json") {
            ++jsonCount;
        }
    }
    CHECK_EQ(tmpCount, 0);
    CHECK_EQ(cgrCount, 1);
    CHECK_EQ(qCount, 1);
    CHECK_EQ(jsonCount, 1);
    REQUIRE(!shardPath.empty());

    ReplayShardInfo info;
    const std::vector<ReplayRecord> loaded = readReplayShard(shardPath.string(), &info);
    CHECK_EQ(static_cast<int>(loaded.size()), 8);
    CHECK_EQ(info.recordCount, 8u);
    CHECK_EQ(info.generation, 2u);
    CHECK_EQ(info.workerId, 1u);
    CHECK_EQ(info.gameId, 10u);
    CHECK_EQ(std::filesystem::file_size(shardPath.string() + ".q"), static_cast<std::uintmax_t>(8 * 2));

    std::filesystem::remove_all(dir, ec);
}

TEST(selfplay_unexpanded_child_is_reset_for_noise) {
    // With high temperature and only 1 visit across 20 legal moves, sampling
    // can pick an unexpanded 0-visit child; playSelfPlayGame must still finish
    // cleanly with finite root_q and normalized policy targets on every ply.
    selfplay_detail::UniformMockEvaluator evaluator;
    SelfPlayConfig config = selfplay_detail::testConfig();
    config.visits = 1;
    config.batchSize = 1;
    config.temperature = 10.0f;
    config.maxPlies = 12;
    SelfPlayGameResult result;
    std::vector<float> rootQ;
    const Game start;
    const std::vector<ReplayRecord> records =
        playSelfPlayGame(evaluator, config, 1, 77, &start, 0, -1, &result, &rootQ);
    REQUIRE(static_cast<int>(records.size()) == config.maxPlies);
    REQUIRE(static_cast<int>(rootQ.size()) == config.maxPlies);
    for (int i = 0; i < config.maxPlies; ++i) {
        CHECK(std::isfinite(rootQ[static_cast<std::size_t>(i)]));
    }
}

TEST(selfplay_same_seed_is_deterministic) {
    selfplay_detail::UniformMockEvaluator evaluator;
    const SelfPlayConfig config = selfplay_detail::testConfig();
    const Game start;
    const std::vector<ReplayRecord> a = playSelfPlayGame(evaluator, config, 5, 4242, &start, 0, -1, nullptr, nullptr);
    const std::vector<ReplayRecord> b = playSelfPlayGame(evaluator, config, 5, 4242, &start, 0, -1, nullptr, nullptr);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].planes == b[i].planes);
        CHECK(a[i].policyProbability == b[i].policyProbability);
        CHECK_EQ(static_cast<int>(a[i].value), static_cast<int>(b[i].value));
    }
}

}  // namespace chessgo::test
