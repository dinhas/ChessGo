#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/replay.hpp"
#include "chessgo/starts.hpp"

namespace chessgo {

// Self-play data generation for RL fine-tuning (fresh implementation).
//
// Reward/target contract (frozen):
//  * Reward is the terminal game outcome only: +1/-1 for a checkmate win/loss
//    from the side-to-move perspective, 0 for every other terminal result.
//    No material/capture/mobility/fast-win shaping, no discounting, no
//    resignation. Games run to a terminal state or the ply cap; capped games
//    are adjudicated (value 0, flags bit 1 set, excluded from the value loss
//    by the trainer's adjudicated_value_weight).
//  * pi: the MCTS root visit distribution (proof-aware adjusted weights over
//    visit counts), stored in the sparse top-32 replay-v3 policy fields.
//    Temperature affects only which move is played, never the stored target.
//  * z: the terminal outcome above, sign-flipped into each record's
//    side-to-move perspective and backfilled after the game ends.
//  * root_q: the search root mean value (W/N) from the side-to-move
//    perspective, clamped to [-1, 1], captured after the search and before
//    the tree advance. It does NOT fit the frozen 820-byte replay-v3 record,
//    so runSelfPlay writes it in a float16 sidecar <shard>.cgr.q with one
//    little-endian half per record, in record order (NaN when unavailable).
struct SelfPlayConfig {
    int visits = 256;        // MCTS simulations per move (generation budget, never a checkpoint property)
    int batchSize = 4;       // leaves collected per batched evaluator call
    float temperature = 0.8f;          // move-sampling temperature at ply 0
    float temperatureDecay = 0.93f;    // multiplied in every 2 plies
    float cPuct = 1.5f;
    float fpuReduction = 0.15f;
    float fpuValue = 0.0f;
    float dirichletAlpha = 0.2f;
    float dirichletEpsilon = 0.25f;
    int maxPlies = kAdjudicationPlyCap;
    std::uint64_t seed = 1;
    std::uint32_t generation = 0;
    std::uint32_t workerId = 0;
    std::uint32_t gameIdBase = 0;
    std::string outputDir;          // shards + sidecars land here (runSelfPlay only)
    int shardSize = 10000;          // records per shard file (runSelfPlay only)
    int startType = 0;              // reserved field when no starts file is used
};

// Sampling temperature for the move played from generated ply `ply`:
// temperature * temperatureDecay^(ply/2), i.e. x0.93 every two plies.
float selfPlayTemperature(const SelfPlayConfig& config, int ply);

struct SelfPlayGameResult {
    int plies = 0;
    int whiteResult = 0;  // +1 White won, -1 Black won, 0 draw/adjudicated
    TerminalReason reason = TerminalReason::None;
    bool adjudicated = false;
    std::uint64_t seed = 0;
    int startType = 0;
    int startIndex = -1;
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

// IEEE-754 binary16 bits for a finite (or NaN) float; used for the root_q
// sidecar. Values are clamped by callers to [-1, 1] before conversion.
std::uint16_t floatToHalfBits(float value);

// Plays one self-play game (from `start` when given, otherwise the standard
// initial position) and returns its training records with z already filled
// in. When `rootQ` is non-null it receives one side-to-move-perspective root
// mean value per record, in record order (NaN when the search produced no
// visits for that position).
std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed,
                                           const Game* start = nullptr, int startType = 0, int startIndex = -1,
                                           SelfPlayGameResult* result = nullptr,
                                           std::vector<float>* rootQ = nullptr);

// Plays `games` games (cycling through `starts` when non-empty), buffering
// records across games and flushing replay-v3 shards of ~config.shardSize
// records into config.outputDir, each with its <shard>.cgr.q root_q sidecar
// and <shard>.cgr.json provenance sidecar. Throws on any write/count error.
SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config, int games,
                            const std::vector<StartPosition>& starts = {});

}  // namespace chessgo
