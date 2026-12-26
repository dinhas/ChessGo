#include "chessgo/match.hpp"

#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/mcts.hpp"

namespace chessgo {

namespace {

constexpr std::uint64_t kGoldenGamma = 0x9E3779B97F4A7C15ULL;

Move chooseRandomMove(const Board& board, std::mt19937_64& rng) {
    const std::vector<Move> legal = legalMoves(board);
    if (legal.empty()) {
        return Move(Move::NO_MOVE);
    }
    std::uniform_int_distribution<std::size_t> distribution(0, legal.size() - 1);
    return legal[distribution(rng)];
}

Move chooseMctsMove(const MatchSideConfig& side, const Game& game, const PositionHistory& history, std::uint64_t seed) {
    if (side.evaluator == nullptr) {
        throw std::invalid_argument("MCTS match player requires an evaluator");
    }
    MctsConfig mctsConfig;
    mctsConfig.cPuct = side.cPuct;
    mctsConfig.fpuReduction = side.fpuReduction;
    mctsConfig.fpuValue = side.fpuValue;
    MCTS mcts(*side.evaluator, mctsConfig);
    mcts.seed(seed);
    mcts.reset(game.board(), history);
    mcts.searchBatched(std::max(1, side.visits), std::max(1, side.batchSize));
    return mcts.bestMove();
}

int terminalWhiteResult(const Game& game) {
    const TerminalStatus status = game.terminalStatus();
    if (!status.isTerminal) {
        return 0;
    }
    if (status.reason != TerminalReason::Checkmate) {
        return 0;
    }
    // The side to move is checkmated and loses.
    return game.sideToMove() == Color::WHITE ? -1 : 1;
}

}  // namespace

MatchGameResult playMatchGame(const MatchSideConfig& candidate, const MatchSideConfig& opponent,
                              const MatchConfig& config, int gameIndex) {
    if (gameIndex < 0) {
        throw std::invalid_argument("gameIndex must be non-negative");
    }
    const int maxPlies = std::max(1, config.maxPlies);
    const int openingPlies = std::max(0, config.randomOpeningPlies);

    MatchGameResult result;
    result.gameIndex = gameIndex;
    result.candidateIsWhite = config.swapColors ? (gameIndex % 2 == 0) : true;

    const std::uint64_t pairIndex = config.swapColors ? static_cast<std::uint64_t>(gameIndex / 2)
                                                      : static_cast<std::uint64_t>(gameIndex);
    result.openingSeed = config.seed + (pairIndex + 1) * kGoldenGamma;
    const std::uint64_t gameSeed =
        config.seed ^ (static_cast<std::uint64_t>(gameIndex) + 1) * 0xD1B54A32D192ED03ULL;

    Game game;
    if (!config.starts.empty()) {
        const std::size_t startIdx = config.swapColors ? static_cast<std::size_t>(pairIndex)
                                                       : static_cast<std::size_t>(gameIndex);
        if (startIdx >= config.starts.size()) {
            throw std::runtime_error("match starts exhausted at game " + std::to_string(gameIndex) +
                                     ": need start " + std::to_string(startIdx) + " of " +
                                     std::to_string(config.starts.size()));
        }
        game = config.starts[startIdx].game;
        result.startIndex = config.starts[startIdx].lineIndex;
    }
    PositionHistory history;
    history.push(game.board());
    std::mt19937_64 playerRng(gameSeed);

    // Random opening plies, shared by a colour-swapped pair.
    if (openingPlies > 0) {
        std::mt19937_64 openingRng(result.openingSeed);
        for (int ply = 0; ply < openingPlies; ++ply) {
            if (game.terminalStatus().isTerminal) {
                break;
            }
            const Move move = chooseRandomMove(game.board(), openingRng);
            if (move == Move(Move::NO_MOVE) || !game.play(move)) {
                throw std::runtime_error("failed to play a random opening move");
            }
            history.push(game.board());
            result.openingPlies += 1;
        }
    }

    const MatchSideConfig& whiteSide = result.candidateIsWhite ? candidate : opponent;
    const MatchSideConfig& blackSide = result.candidateIsWhite ? opponent : candidate;

    while (static_cast<int>(game.ply()) < maxPlies) {
        if (game.terminalStatus().isTerminal) {
            break;
        }
        const bool whiteToMove = game.sideToMove() == Color::WHITE;
        const MatchSideConfig& side = whiteToMove ? whiteSide : blackSide;
        Move move(Move::NO_MOVE);
        if (side.kind == MatchPlayerKind::Random) {
            move = chooseRandomMove(game.board(), playerRng);
        } else {
            const std::uint64_t moveSeed = gameSeed + static_cast<std::uint64_t>(game.ply()) * kGoldenGamma;
            move = chooseMctsMove(side, game, history, moveSeed);
        }
        if (move == Move(Move::NO_MOVE) || !game.play(move)) {
            throw std::runtime_error("match player produced an illegal or missing move at ply " +
                                     std::to_string(game.ply()));
        }
        history.push(game.board());
    }

    const TerminalStatus finalStatus = game.terminalStatus();
    result.adjudicated = !finalStatus.isTerminal;
    result.reason = finalStatus.isTerminal ? finalStatus.reason : TerminalReason::None;
    result.whiteResult = terminalWhiteResult(game);
    result.plies = static_cast<int>(game.ply());
    if (result.whiteResult == 0) {
        result.candidateResult = 0;
    } else if (result.candidateIsWhite) {
        result.candidateResult = result.whiteResult;
    } else {
        result.candidateResult = -result.whiteResult;
    }
    return result;
}

MatchSummary runMatch(const MatchSideConfig& candidate, const MatchSideConfig& opponent, const MatchConfig& config,
                      std::vector<MatchGameResult>* results) {
    if (config.games <= 0) {
        return {};
    }
    const auto start = std::chrono::steady_clock::now();
    MatchSummary summary;
    if (results != nullptr) {
        results->clear();
    }
    for (int gameIndex = 0; gameIndex < config.games; ++gameIndex) {
        const MatchGameResult game = playMatchGame(candidate, opponent, config, gameIndex);
        summary.games += 1;
        if (game.candidateResult > 0) {
            summary.wins += 1;
        } else if (game.candidateResult < 0) {
            summary.losses += 1;
        } else {
            summary.draws += 1;
        }
        if (game.adjudicated) {
            summary.adjudicated += 1;
        }
        if (results != nullptr) {
            results->push_back(game);
        }
    }
    const auto end = std::chrono::steady_clock::now();
    summary.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    summary.score = (static_cast<double>(summary.wins) + 0.5 * static_cast<double>(summary.draws)) /
                    static_cast<double>(summary.games);
    return summary;
}

}  // namespace chessgo
