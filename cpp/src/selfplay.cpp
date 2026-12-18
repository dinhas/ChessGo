#include "chessgo/selfplay.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "chessgo/mcts.hpp"

namespace chessgo {

namespace {

void writeSidecar(const std::string& path, const std::string& fileBase, const ReplayShardInfo& info,
                  const SelfPlayGameResult& result) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open replay sidecar for writing: " + path);
    }
    out << "{\"file\":\"" << fileBase << ".cgr\""
        << ",\"records\":" << info.recordCount << ",\"crc32\":" << info.crc32
        << ",\"generation\":" << info.generation << ",\"worker\":" << info.workerId
        << ",\"game\":" << info.gameId << ",\"seed\":" << info.seed << ",\"result\":" << result.result
        << ",\"reason\":\"" << (result.adjudicated ? "adjudication_cap" : toString(result.reason)) << "\""
        << ",\"adjudicated\":" << (result.adjudicated ? "true" : "false")
        << ",\"plies\":" << result.plies << "}\n";
    if (!out) {
        throw std::runtime_error("failed while writing replay sidecar: " + path);
    }
}

}  // namespace

std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed,
                                           SelfPlayGameResult* result) {
    Game game;
    PositionHistory history;
    history.push(game.board());

    MctsConfig mctsConfig;
    mctsConfig.cPuct = config.cPuct;
    mctsConfig.dirichletAlpha = config.dirichletAlpha;
    mctsConfig.dirichletEpsilon = config.dirichletEpsilon;

    MCTS mcts(evaluator, mctsConfig);
    mcts.seed(gameSeed);
    mcts.reset(game.board(), history);

    const int visits = std::max(1, config.visits);
    const int batch = std::max(1, config.batchSize);
    const int maxPlies = std::max(1, config.maxPlies);

    std::mt19937_64 moveRng(gameSeed ^ 0x9E3779B97F4A7C15ULL);
    std::vector<ReplayRecord> records;
    records.reserve(static_cast<std::size_t>(std::min(maxPlies, 256)));

    for (int ply = 0; ply < maxPlies; ++ply) {
        const TerminalStatus before = game.terminalStatus();
        if (before.isTerminal) {
            break;
        }

        if (config.useNoise) {
            mcts.addDirichletNoise();
        }
        mcts.searchBatched(visits, batch);
        if (mcts.rootVisits() == 0) {
            break;
        }

        std::vector<MoveVisit> moveVisits;
        const std::vector<RootChildStats> stats = mcts.rootStats();
        moveVisits.reserve(stats.size());
        for (const RootChildStats& stat : stats) {
            moveVisits.push_back(MoveVisit{stat.move, stat.visits, stat.prior});
        }

        ReplayRecord record;
        record.planes = encodePosition(game.board(), history).bytes();
        const std::vector<PolicyTargetEntry> target = makePolicyTarget(moveVisits, game.sideToMove(), kReplayTopK);
        const std::size_t targetCount = std::min<std::size_t>(target.size(), static_cast<std::size_t>(kReplayTopK));
        for (std::size_t i = 0; i < targetCount; ++i) {
            record.policyIndex[i] = target[i].index;
            record.policyProbability[i] = target[i].probability;
        }
        for (std::size_t i = targetCount; i < static_cast<std::size_t>(kReplayTopK); ++i) {
            record.policyIndex[i] = kInvalidPolicyIndex;
            record.policyProbability[i] = 0;
        }
        record.ply = static_cast<std::uint16_t>(ply);
        record.flags = game.sideToMove() == Color::BLACK ? 1 : 0;
        record.gameId = gameId;
        record.generation = config.generation;
        records.push_back(record);

        const Move move =
            (ply < config.temperaturePlies) ? mcts.sampleMove(config.temperature, moveRng) : mcts.bestMove();
        if (move == Move(Move::NO_MOVE)) {
            break;
        }
        const bool advanced = mcts.advanceRoot(move);
        if (!game.play(move)) {
            break;
        }
        history.push(game.board());
        if (!advanced) {
            mcts.reset(game.board(), history);
        }
    }

    const TerminalStatus finalStatus = game.terminalStatus();
    TerminalReason reason = finalStatus.reason;
    bool adjudicated = false;
    int gameResult = 0;  // +1 White wins, -1 Black wins, 0 draw
    if (finalStatus.isTerminal) {
        if (finalStatus.reason == TerminalReason::Checkmate) {
            gameResult = game.sideToMove() == Color::WHITE ? -1 : 1;
        }
    } else {
        adjudicated = true;
        reason = TerminalReason::None;
    }

    for (ReplayRecord& record : records) {
        const bool black = (record.flags & 1U) != 0;
        if (gameResult == 0) {
            record.value = 0;
        } else if ((gameResult > 0 && !black) || (gameResult < 0 && black)) {
            record.value = 1;
        } else {
            record.value = -1;
        }
        if (adjudicated) {
            record.flags |= 2U;
        }
    }

    if (result != nullptr) {
        result->plies = static_cast<int>(records.size());
        result->result = gameResult;
        result->reason = reason;
        result->adjudicated = adjudicated;
        result->seed = gameSeed;
    }
    return records;
}

SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config) {
    if (config.writeShards && !config.outputDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(config.outputDir, ec);
        if (ec) {
            throw std::runtime_error("cannot create self-play output directory: " + config.outputDir);
        }
    }

    const auto start = std::chrono::steady_clock::now();
    SelfPlaySummary summary;

    for (int gameIndex = 0; gameIndex < config.games; ++gameIndex) {
        const std::uint64_t gameSeed =
            config.seed + static_cast<std::uint64_t>(gameIndex) * 0x9E3779B97F4A7C15ULL;
        const std::uint32_t gameId = (static_cast<std::uint32_t>(config.workerId) & 0xFFU) << 24 |
                                     (static_cast<std::uint32_t>(gameIndex) & 0xFFFFFFU);

        SelfPlayGameResult result;
        std::vector<ReplayRecord> records = playSelfPlayGame(evaluator, config, gameId, gameSeed, &result);

        summary.games += 1;
        summary.positions += static_cast<int>(records.size());
        if (result.result > 0) {
            summary.whiteWins += 1;
        } else if (result.result < 0) {
            summary.blackWins += 1;
        } else {
            summary.draws += 1;
        }
        if (result.adjudicated) {
            summary.adjudicated += 1;
        }

        if (config.writeShards && !config.outputDir.empty() && !records.empty()) {
            const std::string base = "shard_" + std::to_string(config.generation) + "_" +
                                     std::to_string(config.workerId) + "_" + std::to_string(gameIndex);
            const std::filesystem::path shardPath = std::filesystem::path(config.outputDir) / (base + ".cgr");
            ReplayShardInfo info;
            info.generation = config.generation;
            info.seed = gameSeed;
            info.workerId = static_cast<std::uint32_t>(config.workerId);
            info.gameId = gameId;
            const ReplayShardInfo written = writeReplayShard(shardPath.string(), records, info);
            writeSidecar(shardPath.string() + ".json", base, written, result);
        }
    }

    const auto end = std::chrono::steady_clock::now();
    summary.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    return summary;
}

}  // namespace chessgo
