#include "chessgo/selfplay.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

#include "chessgo/encoding.hpp"
#include "chessgo/mcts.hpp"

namespace chessgo {
namespace {

int clampStartType(int startType) { return std::clamp(startType, 0, 7); }

float clampRootQ(double value) {
    if (!std::isfinite(value)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return static_cast<float>(std::clamp(value, -1.0, 1.0));
}

// Named differently from slimport.cpp's jsonEscape: the unity test build
// merges the anonymous namespaces of all production TUs into one.
std::string jsonEscapeShardName(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

void atomicReplaceFile(const std::filesystem::path& temporary, const std::filesystem::path& target,
                       const char* label) {
    std::error_code ec;
    std::filesystem::remove(target, ec);
    ec.clear();
    std::filesystem::rename(temporary, target, ec);
    if (ec) {
        std::error_code cleanupEc;
        std::filesystem::remove(temporary, cleanupEc);
        throw std::runtime_error(std::string("cannot rename ") + label + " into place: " + target.string());
    }
}

void writeRootQSidecar(const std::string& path, const std::vector<float>& rootQ, std::size_t expectedRecords) {
    if (rootQ.size() != expectedRecords) {
        throw std::runtime_error("root_q sidecar count " + std::to_string(rootQ.size()) +
                                 " != shard record count " + std::to_string(expectedRecords) + " for " + path);
    }
    const std::filesystem::path target(path);
    const std::filesystem::path temporary = target.string() + ".tmp";
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot open root_q sidecar for writing: " + temporary.string());
        }
        for (const float q : rootQ) {
            const std::uint16_t bits = floatToHalfBits(q);
            const std::uint8_t bytes[2] = {static_cast<std::uint8_t>(bits & 0xFF),
                                           static_cast<std::uint8_t>((bits >> 8) & 0xFF)};
            out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
        }
        out.flush();
        if (!out) {
            throw std::runtime_error("failed while writing root_q sidecar: " + temporary.string());
        }
        out.close();
        if (!out) {
            throw std::runtime_error("failed to close root_q sidecar: " + temporary.string());
        }
        atomicReplaceFile(temporary, target, "root_q sidecar");
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
}

void writeJsonSidecar(const std::string& path, const std::string& fileName, const ReplayShardInfo& info,
                      const std::vector<SelfPlayGameResult>& games) {
    const std::filesystem::path target(path);
    const std::filesystem::path temporary = target.string() + ".tmp";
    try {
        std::ofstream out(temporary, std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot open shard sidecar for writing: " + temporary.string());
        }
        out << "{\"file\":\"" << jsonEscapeShardName(fileName) << "\",\"records\":" << info.recordCount
            << ",\"crc32\":" << info.crc32 << ",\"generation\":" << info.generation
            << ",\"worker\":" << info.workerId << ",\"game\":" << info.gameId
            << ",\"seed\":" << info.seed << ",\"games\":[";
        bool first = true;
        for (const SelfPlayGameResult& game : games) {
            if (!first) {
                out << ",";
            }
            first = false;
            out << "{\"plies\":" << game.plies << ",\"whiteResult\":" << game.whiteResult
                << ",\"adjudicated\":" << (game.adjudicated ? "true" : "false")
                << ",\"reason\":\"" << toString(game.reason) << "\",\"startType\":" << game.startType
                << ",\"startIndex\":" << game.startIndex << ",\"seed\":" << game.seed << "}";
        }
        out << "]}\n";
        out.flush();
        if (!out) {
            throw std::runtime_error("failed while writing shard sidecar: " + temporary.string());
        }
        out.close();
        if (!out) {
            throw std::runtime_error("failed to close shard sidecar: " + temporary.string());
        }
        atomicReplaceFile(temporary, target, "shard sidecar");
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
}

}  // namespace

std::uint16_t floatToHalfBits(float value) {
    const std::uint16_t sign = std::signbit(value) ? 0x8000 : 0;
    if (std::isnan(value)) {
        return static_cast<std::uint16_t>(sign | 0x7E00);
    }
    const double magnitude = std::fabs(static_cast<double>(value));
    if (magnitude == 0.0) {
        return sign;
    }
    if (magnitude >= 65520.0) {  // rounds past the largest finite half (65504)
        return static_cast<std::uint16_t>(sign | 0x7C00);
    }
    int exponent = 0;
    const double mantissa = std::frexp(magnitude, &exponent);  // magnitude = mantissa * 2^exponent, mantissa in [0.5, 1)
    const int unbiased = exponent - 1;                          // magnitude = (1 + f) * 2^unbiased
    if (unbiased >= -14) {
        long fraction = std::lround((mantissa * 2.0 - 1.0) * 1024.0);
        int exp = unbiased;
        if (fraction == 1024) {  // rounding carried into the next binade
            fraction = 0;
            ++exp;
        }
        if (exp > 15) {
            return static_cast<std::uint16_t>(sign | 0x7C00);
        }
        return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>((exp + 15) << 10) |
                                          static_cast<std::uint16_t>(fraction));
    }
    // Subnormal half (or rounds to the smallest normal).
    const long fraction = std::lround(magnitude * 16777216.0);  // * 2^24
    if (fraction >= 1024) {
        return static_cast<std::uint16_t>(sign | 0x0400);
    }
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(fraction));
}

float selfPlayTemperature(const SelfPlayConfig& config, int ply) {
    const int halvings = std::max(0, ply) / 2;
    return static_cast<float>(static_cast<double>(config.temperature) *
                              std::pow(static_cast<double>(config.temperatureDecay), halvings));
}

std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed, const Game* start,
                                           int startType, int startIndex, SelfPlayGameResult* result,
                                           std::vector<float>* rootQ) {
    Game game = start != nullptr ? *start : Game();
    MctsConfig mctsConfig;
    mctsConfig.cPuct = config.cPuct;
    mctsConfig.fpuReduction = config.fpuReduction;
    mctsConfig.fpuValue = config.fpuValue;
    mctsConfig.dirichletAlpha = config.dirichletAlpha;
    mctsConfig.dirichletEpsilon = config.dirichletEpsilon;
    MCTS mcts(evaluator, mctsConfig);
    mcts.seed(gameSeed);
    mcts.reset(game.board());
    std::mt19937_64 sampleRng(gameSeed ^ 0x9E3779B97F4A7C15ULL);

    std::vector<ReplayRecord> records;
    std::vector<float> localRootQ;
    if (rootQ != nullptr) {
        rootQ->clear();
    }

    TerminalStatus status = game.terminalStatus();
    bool adjudicated = false;
    while (true) {
        status = game.terminalStatus();
        if (status.isTerminal) {
            break;
        }
        if (static_cast<int>(records.size()) >= config.maxPlies) {
            adjudicated = true;
            break;
        }

        const Color stm = game.sideToMove();
        mcts.addDirichletNoise();
        mcts.searchBatched(config.visits, config.batchSize);

        const std::vector<RootChildStats> stats = mcts.rootStats();
        if (stats.empty()) {
            adjudicated = true;  // defensive: non-terminal roots have children;
            break;               // never backfill an abnormal end as a draw
        }
        std::vector<MoveVisit> moveVisits;
        moveVisits.reserve(stats.size());
        for (const RootChildStats& stat : stats) {
            moveVisits.push_back(MoveVisit{stat.move, stat.visits, stat.prior, stat.proven, stat.provenDist});
        }
        const float q = mcts.rootVisits() > 0 ? clampRootQ(mcts.rootValue()) : std::numeric_limits<float>::quiet_NaN();

        ReplayRecord record;
        record.planes = encodePosition(game.board()).bytes();
        const std::vector<PolicyTargetEntry> target = makeAdjustedPolicyTarget(moveVisits, stm, kReplayTopK);
        for (int i = 0; i < kReplayTopK && i < static_cast<int>(target.size()); ++i) {
            record.policyIndex[static_cast<std::size_t>(i)] = target[static_cast<std::size_t>(i)].index;
            record.policyProbability[static_cast<std::size_t>(i)] = target[static_cast<std::size_t>(i)].probability;
        }
        const std::vector<std::uint16_t> legal = makeLegalMoveIndices(moveVisits, stm);
        record.legalMoveCount = static_cast<std::uint16_t>(legal.size());
        for (std::size_t i = 0; i < legal.size() && i < record.legalMoveIndex.size(); ++i) {
            record.legalMoveIndex[i] = legal[i];
        }
        record.value = 0;  // backfilled below once the outcome is known
        record.ply = static_cast<std::uint16_t>(records.size());
        record.flags = stm == chess::Color::BLACK ? 1 : 0;
        record.gameId = gameId;
        record.generation = config.generation;
        record.reserved = static_cast<std::uint16_t>(clampStartType(startType));

        const Move move = mcts.sampleMove(selfPlayTemperature(config, static_cast<int>(records.size())), sampleRng);
        if (move == Move::NO_MOVE) {
            adjudicated = true;
            break;
        }
        records.push_back(record);
        localRootQ.push_back(q);
        if (!game.play(move)) {
            records.pop_back();
            localRootQ.pop_back();
            adjudicated = true;
            break;
        }
        if (!game.terminalStatus().isTerminal) {
            // Reset if the played move was missing from the root or landed on
            // an unexpanded child (0 visits): otherwise addDirichletNoise() on
            // the next ply would be a no-op and the first batch would dedupe
            // onto the unexpanded root itself.
            if (!mcts.advanceRoot(move) || mcts.rootStats().empty()) {
                mcts.reset(game.board());
            }
        }
    }

    const bool terminal = status.isTerminal;
    const int whiteResult = terminal ? (game.sideToMove() == chess::Color::WHITE ? status.resultForSideToMove
                                                                                   : -status.resultForSideToMove)
                                     : 0;
    for (ReplayRecord& record : records) {
        const bool blackToMove = (record.flags & 1) != 0;
        const int z = adjudicated || !terminal ? 0 : (blackToMove ? -whiteResult : whiteResult);
        record.value = static_cast<std::int8_t>(z);
        if (adjudicated) {
            record.flags = static_cast<std::uint8_t>(record.flags | 2);
        }
    }
    if (rootQ != nullptr) {
        *rootQ = localRootQ;
    }
    if (result != nullptr) {
        result->plies = static_cast<int>(records.size());
        result->whiteResult = whiteResult;
        result->reason = terminal ? status.reason : TerminalReason::None;
        result->adjudicated = adjudicated;
        result->seed = gameSeed;
        result->startType = clampStartType(startType);
        result->startIndex = startIndex;
    }
    return records;
}

SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config, int games,
                            const std::vector<StartPosition>& starts) {
    const auto startedAt = std::chrono::steady_clock::now();
    SelfPlaySummary summary;
    std::vector<ReplayRecord> buffer;
    std::vector<float> bufferRootQ;
    std::vector<SelfPlayGameResult> bufferGames;
    std::uint32_t bufferFirstGame = config.gameIdBase;
    int shardIndex = 0;

    const auto flush = [&]() {
        if (buffer.empty()) {
            return;
        }
        char nameBuffer[128];
        std::snprintf(nameBuffer, sizeof(nameBuffer), "gen%06u_worker%u_game%u_%d.cgr", config.generation,
                      config.workerId, bufferFirstGame, shardIndex);
        const std::string fileName(nameBuffer);
        ReplayShardInfo info;
        info.generation = config.generation;
        info.seed = config.seed;
        info.workerId = config.workerId;
        info.gameId = bufferFirstGame;
        const std::string path = (std::filesystem::path(config.outputDir) / fileName).string();
        // Publish root_q atomically BEFORE the shard so a visible .cgr file
        // never lacks its matching .cgr.q sidecar on a crash/restart.
        writeRootQSidecar(path + ".q", bufferRootQ, buffer.size());
        const ReplayShardInfo written = writeReplayShard(path, buffer, info);
        writeJsonSidecar(path + ".json", fileName, written, bufferGames);
        buffer.clear();
        bufferRootQ.clear();
        bufferGames.clear();
        ++shardIndex;
    };

    for (int i = 0; i < games; ++i) {
        const std::uint32_t gameId = config.gameIdBase + static_cast<std::uint32_t>(i);
        const std::uint64_t gameSeed = config.seed + static_cast<std::uint64_t>(gameId) * 0x9E3779B97F4A7C15ULL;
        const StartPosition* start = nullptr;
        int startType = config.startType;
        int startIndex = -1;
        if (!starts.empty()) {
            // Index by the global gameId (workers get disjoint gameId ranges)
            // so worker threads partition the start pool instead of each
            // replaying it from the first entry.
            start = &starts[static_cast<std::size_t>(gameId) % starts.size()];
            startType = start->type >= 0 ? start->type : config.startType;
            startIndex = start->lineIndex;
        }
        std::vector<float> rootQ;
        SelfPlayGameResult gameResult;
        std::vector<ReplayRecord> records = playSelfPlayGame(evaluator, config, gameId, gameSeed,
                                                             start != nullptr ? &start->game : nullptr, startType,
                                                             startIndex, &gameResult, &rootQ);
        ++summary.games;
        summary.positions += static_cast<int>(records.size());
        if (gameResult.adjudicated) {
            ++summary.adjudicated;
        } else if (gameResult.whiteResult > 0) {
            ++summary.whiteWins;
        } else if (gameResult.whiteResult < 0) {
            ++summary.blackWins;
        } else {
            ++summary.draws;
        }
        switch (gameResult.reason) {
            case TerminalReason::Checkmate: ++summary.checkmates; break;
            case TerminalReason::Stalemate: ++summary.stalemates; break;
            case TerminalReason::InsufficientMaterial: ++summary.insufficientMaterial; break;
            case TerminalReason::FiftyMoveRule: ++summary.fiftyMoveRule; break;
            case TerminalReason::ThreefoldRepetition: ++summary.threefoldRepetition; break;
            case TerminalReason::None: break;
        }
        if (buffer.empty()) {
            bufferFirstGame = gameId;
        }
        buffer.insert(buffer.end(), records.begin(), records.end());
        bufferRootQ.insert(bufferRootQ.end(), rootQ.begin(), rootQ.end());
        bufferGames.push_back(gameResult);
        if (static_cast<int>(buffer.size()) >= std::max(1, config.shardSize)) {
            flush();
        }
    }
    flush();
    summary.elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startedAt).count();
    return summary;
}

}  // namespace chessgo
