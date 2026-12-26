#pragma once

#include <cstdint>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/starts.hpp"

namespace chessgo {

enum class MatchPlayerKind : std::uint8_t {
    Random,
    Mcts,
};

struct MatchSideConfig {
    MatchPlayerKind kind = MatchPlayerKind::Random;
    const BatchedEvaluator* evaluator = nullptr;  // required when kind == Mcts
    int visits = 64;
    int batchSize = 4;
    float cPuct = 1.5f;
    float fpuReduction = 0.15f;
    float fpuValue = 0.0f;
};

struct MatchConfig {
    int games = 2;
    int maxPlies = kAdjudicationPlyCap;
    // Number of uniformly random legal opening plies played before MCTS/random
    // play begins (pair games share the same opening for colour balance).
    int randomOpeningPlies = 0;
    std::uint64_t seed = 1;
    // When true, even games put player A (candidate) on White and odd games on
    // Black. Game i and i+1 then share opening seed i/2.
    bool swapColors = true;
    // When non-empty, colour-swapped pair i (games 2i, 2i+1) both start from
    // starts[i] (or starts[gameIndex] without colour swapping). Running out
    // of starts is a hard error, never a silent reuse (§5.3).
    std::vector<StartPosition> starts;
};

struct MatchGameResult {
    int gameIndex = 0;
    bool candidateIsWhite = true;
    int candidateResult = 0;  // +1 candidate win, 0 draw, -1 candidate loss
    int whiteResult = 0;      // +1 White wins, 0 draw, -1 Black wins
    int plies = 0;
    int openingPlies = 0;
    TerminalReason reason = TerminalReason::None;
    bool adjudicated = false;
    std::uint64_t openingSeed = 0;
    int startIndex = -1;
};

struct MatchSummary {
    int games = 0;
    int wins = 0;
    int losses = 0;
    int draws = 0;
    int adjudicated = 0;
    double score = 0.0;  // (wins + 0.5 * draws) / games
    long long elapsedMs = 0;
};

MatchGameResult playMatchGame(const MatchSideConfig& candidate, const MatchSideConfig& opponent,
                              const MatchConfig& config, int gameIndex);

MatchSummary runMatch(const MatchSideConfig& candidate, const MatchSideConfig& opponent, const MatchConfig& config,
                      std::vector<MatchGameResult>* results = nullptr);

}  // namespace chessgo
