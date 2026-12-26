#pragma once

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/replay.hpp"
#include "chessgo/starts.hpp"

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
    int maxPlies = kAdjudicationPlyCap;
    std::uint64_t seed = 0;
    int workerId = 0;
    std::uint32_t generation = 0;
    std::string outputDir;
    bool useNoise = true;
    bool writeShards = true;
    // RL v3 start typing (docs/rl-v3-design.md §5): records carry
    // reserved=startType (0 startpos .. 7 phaseB).
    int startType = 0;
    // Dirichlet root noise is applied only while ply < noisePlies
    // (INT_MAX = every ply, the legacy behaviour).
    int noisePlies = INT_MAX;
    // Temperature-exploration copies (StartPosition::explore): when
    // exploreTemperaturePlies >= 0 those games sample with these values
    // instead of temperaturePlies/temperature.
    int exploreTemperaturePlies = -1;
    float exploreTemperature = 0.8f;
    // When non-empty, game i starts from starts[i]; size must equal games.
    std::vector<StartPosition> starts;
};

struct SelfPlayGameResult {
    int plies = 0;
    int result = 0;  // +1 White wins, -1 Black wins, 0 draw
    TerminalReason reason = TerminalReason::None;
    bool adjudicated = false;
    std::uint64_t seed = 0;
    int startType = 0;
    int startIndex = -1;
    std::string startSource;
    bool resetClock = false;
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

// Plays one self-play game (from ``start`` when given, otherwise the
// standard initial position) and returns its training records (with the game
// outcome already filled into every record).
std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed,
                                           SelfPlayGameResult* result = nullptr,
                                           const StartPosition* start = nullptr);

// Plays config.games games and, when enabled, writes one compact shard plus a
// JSON sidecar per game under config.outputDir.
SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config);

}  // namespace chessgo
