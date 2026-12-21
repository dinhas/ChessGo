#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/replay.hpp"

namespace chessgo {

struct SelfPlayConfig {
    int games = 1;
    // Games played concurrently by interleaved threads inside this worker,
    // sharing one coalescing wrapper around the evaluator so their leaf
    // batches merge into single underlying evaluateBatch calls
    // (1 = sequential, the historical behaviour).
    int concurrentGames = 1;
    int visits = 64;
    int batchSize = 4;
    int temperaturePlies = 12;
    float temperature = 1.0f;
    float cPuct = 1.5f;
    float dirichletAlpha = 0.3f;
    float dirichletEpsilon = 0.25f;
    float fpuReduction = 0.15f;
    float fpuValue = 0.0f;
    float mateDiscount = 1.0f;
    int maxPlies = kAdjudicationPlyCap;
    std::uint64_t seed = 0;
    int workerId = 0;
    std::uint32_t generation = 0;
    std::string outputDir;
    bool useNoise = true;
    bool writeShards = true;
};

struct SelfPlayGameResult {
    int plies = 0;
    int result = 0;  // +1 White wins, -1 Black wins, 0 draw
    TerminalReason reason = TerminalReason::None;
    bool adjudicated = false;
    std::uint64_t seed = 0;
};

struct SelfPlaySummary {
    int games = 0;
    int positions = 0;
    int whiteWins = 0;
    int blackWins = 0;
    int draws = 0;
    int adjudicated = 0;
    int checkmates = 0;
    int stalemates = 0;
    int insufficientMaterial = 0;
    int fiftyMoveRule = 0;
    int threefoldRepetition = 0;
    long long elapsedMs = 0;
};

// Plays one self-play game from the standard initial position and returns its
// training records (with the game outcome already filled into every record).
std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed,
                                           SelfPlayGameResult* result = nullptr);

// Plays config.games games and, when enabled, writes one compact shard plus a
// JSON sidecar per game under config.outputDir.
SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config);

}  // namespace chessgo
