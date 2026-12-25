#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/evaluator.hpp"
#include "chessgo/replay.hpp"
#include "chessgo/selfplay.hpp"
#include "chessgo/starts.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace selfplay_detail {

struct TempDir {
    std::filesystem::path dir;

    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / ("chessgo_selfplay_test_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

class RecordingWrapperEvaluator final : public BatchedEvaluator {
   public:
    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override {
        batchSizes.push_back(requests.size());
        UniformEvaluator uniform;
        std::vector<Evaluation> evaluations;
        evaluations.reserve(requests.size());
        for (const EvaluationRequest& request : requests) {
            static const std::vector<Move> kEmpty;
            const std::vector<Move>& legal = request.legal != nullptr ? *request.legal : kEmpty;
            evaluations.push_back(uniform.evaluate(*request.board, legal));
        }
        return evaluations;
    }

    mutable std::vector<std::size_t> batchSizes;
};

std::string readTextFile(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

bool sameRecords(const std::vector<ReplayRecord>& a, const std::vector<ReplayRecord>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t r = 0; r < a.size(); ++r) {
        if (a[r].planes != b[r].planes || a[r].policyIndex != b[r].policyIndex ||
            a[r].policyProbability != b[r].policyProbability || a[r].value != b[r].value ||
            a[r].ply != b[r].ply || a[r].flags != b[r].flags || a[r].gameId != b[r].gameId ||
            a[r].generation != b[r].generation || a[r].legalMoveCount != b[r].legalMoveCount ||
            a[r].reserved != b[r].reserved || a[r].legalMoveIndex != b[r].legalMoveIndex) {
            return false;
        }
    }
    return true;
}

void checkRecordInvariants(const ReplayRecord& record, std::size_t ply, int gameResult, bool adjudicated,
                           std::uint32_t gameId, std::uint32_t generation) {
    CHECK_EQ(record.ply, static_cast<std::uint16_t>(ply));
    CHECK_EQ(record.gameId, gameId);
    CHECK_EQ(record.generation, generation);

    const bool black = (record.flags & 1U) != 0;
    CHECK_EQ(black, (ply % 2) == 1);
    CHECK_EQ(((record.flags & 2U) != 0), adjudicated);

    int expectedValue = 0;
    if (gameResult != 0) {
        expectedValue = ((gameResult > 0 && !black) || (gameResult < 0 && black)) ? 1 : -1;
    }
    CHECK_EQ(static_cast<int>(record.value), expectedValue);

    // Full legal-move list from MCTS root statistics (replay v3).
    CHECK_EQ(record.reserved, static_cast<std::uint16_t>(0));
    CHECK(record.legalMoveCount > 0);
    CHECK(static_cast<int>(record.legalMoveCount) <= kReplayMaxLegalMoves);
    std::set<std::uint16_t> legalIndices;
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        const std::uint16_t index = record.legalMoveIndex[static_cast<std::size_t>(i)];
        if (i < static_cast<int>(record.legalMoveCount)) {
            CHECK(index != kInvalidPolicyIndex);
            CHECK(index <= kMaxPolicyIndex);
            CHECK(legalIndices.insert(index).second);
            if (i > 0) {
                CHECK(record.legalMoveIndex[static_cast<std::size_t>(i - 1)] < index);
            }
            const PolicyIndexParts parts = decodePolicyIndex(index);
            CHECK(parts.from >= 0 && parts.from < 64);
            CHECK(parts.to >= 0 && parts.to < 64);
            CHECK(parts.promoClass >= 0 && parts.promoClass <= 4);
        } else {
            CHECK_EQ(index, kInvalidPolicyIndex);
        }
    }

    // Policy target: top-k quantized visits. The first slot is always populated
    // because the root received visits; padding slots are invalid with zero mass.
    CHECK_NE(record.policyIndex[0], kInvalidPolicyIndex);
    CHECK(record.policyProbability[0] > 0);
    long long sum = 0;
    std::set<std::uint16_t> validIndices;
    for (int i = 0; i < kReplayTopK; ++i) {
        const std::uint16_t index = record.policyIndex[static_cast<std::size_t>(i)];
        const std::uint16_t probability = record.policyProbability[static_cast<std::size_t>(i)];
        if (index == kInvalidPolicyIndex) {
            CHECK_EQ(probability, static_cast<std::uint16_t>(0));
            continue;
        }
        CHECK(validIndices.insert(index).second);
        CHECK_EQ(legalIndices.count(index), static_cast<std::size_t>(1));
        sum += probability;
        if (i > 0) {
            CHECK(probability <= record.policyProbability[static_cast<std::size_t>(i - 1)]);
        }
        const PolicyIndexParts parts = decodePolicyIndex(index);
        CHECK(parts.from >= 0 && parts.from < 64);
        CHECK(parts.to >= 0 && parts.to < 64);
        CHECK(parts.promoClass >= 0 && parts.promoClass <= 4);
    }
    CHECK(std::abs(sum - 65535LL) <= 32);
}

}  // namespace selfplay_detail

TEST(selfplay_uniform_game_targets_values_determinism_and_adjudication) {
    SelfPlayConfig config;
    config.visits = 4;
    config.batchSize = 4;
    config.temperaturePlies = 6;
    config.temperature = 1.0f;
    config.maxPlies = 24;
    config.seed = 2024;
    config.generation = 5;
    config.useNoise = true;
    config.writeShards = false;

    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);

    SelfPlayGameResult resultA;
    const std::vector<ReplayRecord> recordsA = playSelfPlayGame(evaluator, config, 77U, 0xABCDEF1234567890ULL, &resultA);
    REQUIRE(!recordsA.empty());
    CHECK_EQ(static_cast<int>(recordsA.size()), resultA.plies);
    CHECK(resultA.plies <= config.maxPlies);
    CHECK_EQ(resultA.seed, static_cast<std::uint64_t>(0xABCDEF1234567890ULL));
    CHECK_EQ(resultA.adjudicated, !(resultA.reason == TerminalReason::Checkmate ||
                                    resultA.reason == TerminalReason::Stalemate ||
                                    resultA.reason == TerminalReason::InsufficientMaterial ||
                                    resultA.reason == TerminalReason::FiftyMoveRule ||
                                    resultA.reason == TerminalReason::ThreefoldRepetition));
    if (resultA.adjudicated) {
        CHECK(resultA.reason == TerminalReason::None);
    }
    // First recorded position is the start position: all 20 legal moves emitted.
    CHECK_EQ(recordsA[0].legalMoveCount, static_cast<std::uint16_t>(20));
    for (std::size_t ply = 0; ply < recordsA.size(); ++ply) {
        selfplay_detail::checkRecordInvariants(recordsA[ply], ply, resultA.result, resultA.adjudicated, 77U, 5U);
    }

    // Identical seeds reproduce the complete game and records bit-for-bit.
    SelfPlayGameResult resultB;
    const std::vector<ReplayRecord> recordsB = playSelfPlayGame(evaluator, config, 77U, 0xABCDEF1234567890ULL, &resultB);
    CHECK_EQ(resultA.plies, resultB.plies);
    CHECK_EQ(resultA.result, resultB.result);
    CHECK_EQ(static_cast<int>(resultA.reason), static_cast<int>(resultB.reason));
    CHECK_EQ(resultA.adjudicated, resultB.adjudicated);
    CHECK(selfplay_detail::sameRecords(recordsA, recordsB));

    // A different seed changes at least one recorded plane/target sequence.
    SelfPlayGameResult resultC;
    const std::vector<ReplayRecord> recordsC = playSelfPlayGame(evaluator, config, 77U, 0xABCDEF1234567891ULL, &resultC);
    CHECK(!selfplay_detail::sameRecords(recordsA, recordsC));
}

TEST(selfplay_short_games_are_adjudicated_draws_with_flag_bit) {
    SelfPlayConfig config;
    config.visits = 2;
    config.batchSize = 2;
    config.maxPlies = 6;
    config.seed = 11;
    config.generation = 2;
    config.writeShards = false;
    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);

    SelfPlayGameResult result;
    const std::vector<ReplayRecord> records = playSelfPlayGame(evaluator, config, 3U, 99ULL, &result);
    REQUIRE(result.plies <= 6);
    CHECK(result.adjudicated);
    CHECK_EQ(result.result, 0);
    CHECK(result.reason == TerminalReason::None);
    CHECK_EQ(static_cast<int>(records.size()), result.plies);
    if (!records.empty()) {
        for (const ReplayRecord& record : records) {
            CHECK_EQ(static_cast<int>(record.value), 0);
            CHECK((record.flags & 2U) != 0);
        }
    }
}

TEST(selfplay_uses_batched_evaluations) {
    SelfPlayConfig config;
    config.visits = 8;
    config.batchSize = 4;
    config.maxPlies = 2;
    config.seed = 5;
    config.writeShards = false;
    selfplay_detail::RecordingWrapperEvaluator evaluator;
    const std::vector<ReplayRecord> records = playSelfPlayGame(evaluator, config, 1U, 123ULL);
    CHECK(!records.empty());
    REQUIRE(!evaluator.batchSizes.empty());
    std::size_t maxBatch = 0;
    for (const std::size_t size : evaluator.batchSizes) {
        CHECK(size >= 1 && size <= 4);
        maxBatch = std::max(maxBatch, size);
    }
    CHECK(maxBatch >= 2);
}

TEST(selfplay_run_writes_shards_and_sidecars_that_roundtrip) {
    selfplay_detail::TempDir temp;
    SelfPlayConfig config;
    config.games = 2;
    config.visits = 2;
    config.batchSize = 2;
    config.maxPlies = 16;
    config.seed = 99;
    config.generation = 7;
    config.workerId = 3;
    config.temperaturePlies = 4;
    config.outputDir = temp.dir.string();
    config.writeShards = true;
    config.useNoise = true;

    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);
    const SelfPlaySummary summary = runSelfPlay(evaluator, config);
    CHECK_EQ(summary.games, 2);
    CHECK_EQ(summary.whiteWins + summary.blackWins + summary.draws, 2);
    CHECK(summary.adjudicated >= 0 && summary.adjudicated <= 2);
    CHECK(summary.elapsedMs >= 0);

    int totalPositions = 0;
    int totalAdjudicated = 0;
    for (int gameIndex = 0; gameIndex < 2; ++gameIndex) {
        const std::string base = "shard_7_3_" + std::to_string(gameIndex);
        const std::filesystem::path shardPath = temp.dir / (base + ".cgr");
        const std::filesystem::path sidecarPath = temp.dir / (base + ".cgr.json");
        REQUIRE(std::filesystem::exists(shardPath));
        REQUIRE(std::filesystem::exists(sidecarPath));

        ReplayShardInfo info;
        const std::vector<ReplayRecord> records = readReplayShard(shardPath.string(), &info);
        CHECK_EQ(info.recordCount, static_cast<std::uint32_t>(records.size()));
        CHECK_EQ(info.generation, static_cast<std::uint32_t>(7));
        CHECK_EQ(info.workerId, static_cast<std::uint32_t>(3));
        CHECK_EQ(info.gameId, (3U << 24) | static_cast<std::uint32_t>(gameIndex));
        CHECK_EQ(info.seed, config.seed + static_cast<std::uint64_t>(gameIndex) * 0x9E3779B97F4A7C15ULL);
        CHECK_EQ(static_cast<std::uintmax_t>(std::filesystem::file_size(shardPath)),
                 static_cast<std::uintmax_t>(kReplayHeaderSize + records.size() * kReplayRecordSize));
        totalPositions += static_cast<int>(records.size());

        const std::string sidecar = selfplay_detail::readTextFile(sidecarPath);
        CHECK(selfplay_detail::contains(sidecar, "\"file\":\"" + base + ".cgr\""));
        CHECK(selfplay_detail::contains(sidecar, "\"generation\":7"));
        CHECK(selfplay_detail::contains(sidecar, "\"worker\":3"));
        CHECK(selfplay_detail::contains(sidecar, "\"records\":" + std::to_string(records.size())));

        const bool adjudicated = selfplay_detail::contains(sidecar, "\"adjudicated\":true");
        if (adjudicated) {
            ++totalAdjudicated;
            CHECK(selfplay_detail::contains(sidecar, "\"reason\":\"adjudication_cap\""));
        }
        int result = 0;
        if (selfplay_detail::contains(sidecar, "\"result\":1")) {
            result = 1;
        } else if (selfplay_detail::contains(sidecar, "\"result\":-1")) {
            result = -1;
        }
        for (std::size_t ply = 0; ply < records.size(); ++ply) {
            selfplay_detail::checkRecordInvariants(records[ply], ply, result, adjudicated,
                                                    (3U << 24) | static_cast<std::uint32_t>(gameIndex), 7U);
        }
    }
    CHECK_EQ(summary.positions, totalPositions);
    CHECK_EQ(summary.adjudicated, totalAdjudicated);
    CHECK_EQ(totalPositions, 32);  // both short games hit the 16-ply adjudication cap
}

TEST(selfplay_write_shards_disabled_creates_no_files) {
    selfplay_detail::TempDir temp;
    SelfPlayConfig config;
    config.games = 1;
    config.visits = 1;
    config.batchSize = 1;
    config.maxPlies = 4;
    config.seed = 1;
    config.outputDir = temp.dir.string();
    config.writeShards = false;
    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);
    const SelfPlaySummary summary = runSelfPlay(evaluator, config);
    CHECK_EQ(summary.games, 1);
    CHECK(summary.positions > 0);
    int fileCount = 0;
    for (const auto& entry : std::filesystem::directory_iterator(temp.dir)) {
        (void)entry;
        ++fileCount;
    }
    CHECK_EQ(fileCount, 0);
}

TEST(selfplay_concurrent_games_match_sequential_records) {
    SelfPlayConfig config;
    config.games = 3;
    config.visits = 4;
    config.batchSize = 2;
    config.maxPlies = 16;
    config.seed = 4242;
    config.generation = 9;
    config.workerId = 1;
    config.temperaturePlies = 4;
    config.writeShards = false;
    config.useNoise = true;

    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);

    // Sequential reference records per game.
    std::vector<std::vector<ReplayRecord>> reference;
    for (int gameIndex = 0; gameIndex < config.games; ++gameIndex) {
        const std::uint64_t gameSeed =
            config.seed + static_cast<std::uint64_t>(gameIndex) * 0x9E3779B97F4A7C15ULL;
        const std::uint32_t gameId = (1U << 24) | static_cast<std::uint32_t>(gameIndex);
        reference.push_back(playSelfPlayGame(evaluator, config, gameId, gameSeed));
    }

    // Concurrent interleaved games through the coalescing evaluator must
    // reproduce the same games (seeds are per-game) and aggregate counts.
    SelfPlayConfig concurrentConfig = config;
    concurrentConfig.concurrentGames = 3;
    const SelfPlaySummary summary = runSelfPlay(evaluator, concurrentConfig);
    CHECK_EQ(summary.games, 3);
    int referencePositions = 0;
    for (const auto& records : reference) {
        referencePositions += static_cast<int>(records.size());
    }
    CHECK_EQ(summary.positions, referencePositions);
    CHECK_EQ(summary.whiteWins + summary.blackWins + summary.draws, 3);
    CHECK_EQ(summary.adjudicated + summary.checkmates + summary.stalemates + summary.insufficientMaterial +
                 summary.fiftyMoveRule + summary.threefoldRepetition,
             3);
}

TEST(starts_loader_dataset_and_spec_schemas_skip_bad_lines) {
    selfplay_detail::TempDir temp;
    const std::filesystem::path path = temp.dir / "starts.jsonl";
    {
        std::ofstream out(path);
        // Dataset schema: startpos + prefix, expected FEN validates.
        out << "{\"start_fen\":null,\"prefix_moves\":[\"g1f3\",\"d7d5\"],"
               "\"expected_fen\":\"rnbqkbnr/ppp1pppp/8/3p4/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2\","
               "\"type\":2,\"source\":\"dataset:prefix\"}\n";
        // Dataset schema: RESET start from a FEN.
        out << "{\"start_fen\":\"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\","
               "\"prefix_moves\":[],\"type\":2,\"source\":\"dataset:fen\"}\n";
        // Spec schema: fen is the expected result of replaying moves.
        out << "{\"fen\":\"rnbqkbnr/ppp1pppp/8/3p4/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2\","
               "\"moves\":[\"g1f3\",\"d7d5\"],\"type\":2,\"source\":\"spec:moves\"}\n";
        // Terminal after replay (fool's mate): skipped, counted.
        out << "{\"start_fen\":null,\"prefix_moves\":[\"f2f3\",\"e7e5\",\"g2g4\",\"d8h4\"],"
               "\"type\":2,\"source\":\"terminal\"}\n";
        // Illegal prefix move: skipped, counted.
        out << "{\"start_fen\":null,\"prefix_moves\":[\"e2e5\"],\"type\":2,\"source\":\"illegal\"}\n";
        // Explore-flagged copy.
        out << "{\"start_fen\":null,\"prefix_moves\":[\"d2d4\"],\"type\":2,"
               "\"source\":\"explore\",\"explore\":true}\n";
    }

    std::vector<StartPosition> starts;
    const StartsLoadStats stats = loadStarts(path.string(), starts);
    CHECK_EQ(stats.lines, 6);
    CHECK_EQ(stats.skippedTerminal, 1);
    CHECK_EQ(stats.skippedInvalid, 1);
    REQUIRE(starts.size() == 4);
    CHECK_EQ(starts[0].lineIndex, 0);
    CHECK(!starts[0].resetClock);
    CHECK(starts[1].resetClock);
    CHECK_EQ(starts[1].type, 2);
    CHECK_EQ(starts[3].source, std::string("explore"));
    CHECK(starts[3].explore);
    CHECK_EQ(starts[0].fen, starts[2].fen);
}

TEST(selfplay_from_starts_type_byte_determinism_and_sidecars) {
    selfplay_detail::TempDir temp;
    const std::filesystem::path path = temp.dir / "starts.jsonl";
    {
        std::ofstream out(path);
        out << "{\"start_fen\":null,\"prefix_moves\":[\"g1f3\",\"d7d5\"],\"type\":2,"
               "\"source\":\"dataset:prefix\"}\n";
        out << "{\"start_fen\":\"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\","
               "\"prefix_moves\":[],\"type\":2,\"source\":\"dataset:fen\",\"explore\":true}\n";
    }
    const std::vector<StartPosition> starts = loadStarts(path.string());

    SelfPlayConfig config;
    config.visits = 2;
    config.batchSize = 2;
    config.temperaturePlies = 0;
    config.maxPlies = 6;
    config.seed = 31;
    config.generation = 4;
    config.useNoise = false;
    config.noisePlies = 0;
    config.startType = 2;
    config.writeShards = false;
    UniformEvaluator uniform;
    SingleEvaluatorAdapter evaluator(uniform);

    SelfPlayGameResult resultA;
    const std::vector<ReplayRecord> recordsA =
        playSelfPlayGame(evaluator, config, 9U, 777ULL, &resultA, &starts[0]);
    REQUIRE(!recordsA.empty());
    for (const ReplayRecord& record : recordsA) {
        CHECK_EQ(record.reserved, static_cast<std::uint16_t>(2));
    }
    CHECK_EQ(resultA.startType, 2);
    CHECK_EQ(resultA.startIndex, 0);
    CHECK_EQ(resultA.startSource, std::string("dataset:prefix"));
    CHECK(!resultA.resetClock);

    // Same start + seed reproduces the game bit-for-bit.
    const std::vector<ReplayRecord> recordsB = playSelfPlayGame(evaluator, config, 9U, 777ULL, nullptr, &starts[0]);
    CHECK(selfplay_detail::sameRecords(recordsA, recordsB));

    // RESET start from FEN reports resetClock through the result.
    SelfPlayGameResult resultC;
    (void)playSelfPlayGame(evaluator, config, 10U, 778ULL, &resultC, &starts[1]);
    CHECK(resultC.resetClock);
    CHECK_EQ(resultC.startIndex, 1);

    // runSelfPlay requires starts.size() == games.
    SelfPlayConfig mismatch = config;
    mismatch.games = 2;
    mismatch.starts = {starts[0]};
    CHECK_THROWS_AS(runSelfPlay(evaluator, mismatch), std::invalid_argument);

    // Shard + sidecar round-trip carries the start metadata.
    SelfPlayConfig runConfig = config;
    runConfig.games = 2;
    runConfig.starts = starts;
    runConfig.workerId = 5;
    runConfig.outputDir = temp.dir.string();
    runConfig.writeShards = true;
    const SelfPlaySummary summary = runSelfPlay(evaluator, runConfig);
    CHECK_EQ(summary.games, 2);
    const std::string sidecar = selfplay_detail::readTextFile(temp.dir / "shard_4_5_0.cgr.json");
    CHECK(selfplay_detail::contains(sidecar, "\"startType\":2"));
    CHECK(selfplay_detail::contains(sidecar, "\"startIndex\":0"));
    CHECK(selfplay_detail::contains(sidecar, "\"startSource\":\"dataset:prefix\""));
    CHECK(selfplay_detail::contains(sidecar, "\"resetClock\":false"));
    const std::vector<ReplayRecord> shardRecords = readReplayShard((temp.dir / "shard_4_5_0.cgr").string());
    REQUIRE(!shardRecords.empty());
    CHECK_EQ(shardRecords[0].reserved, static_cast<std::uint16_t>(2));
}

}  // namespace chessgo::test
