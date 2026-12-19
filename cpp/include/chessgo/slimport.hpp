#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace chessgo {

struct SlImportConfig {
    std::string inputPath;
    std::string outputDir;
    std::string format = "pgn";  // "pgn" or "fen"
    std::string source = "unknown";
    std::string license = "unspecified";
    std::uint32_t generation = 0;

    // Game-level deterministic split ratios (normalized if sum > 0).
    double trainRatio = 0.95;
    double valRatio = 0.05;
    double testRatio = 0.0;
    std::uint64_t splitSeed = 20261219ULL;

    // Multi-game packed shard capacity (records per .cgr file).
    std::uint32_t shardSize = 10000;

    // Filtering controls.
    int minElo = 0;
    int minPlies = 1;
    int maxPlies = 512;
    int skipPlies = 0;
    int sampleEvery = 1;
    bool skipDraws = false;
    bool skipUnfinished = true;
    bool markTruncatedAdjudicated = false;
    std::uint64_t maxGames = 0;      // 0 = unlimited
    std::uint64_t maxPositions = 0;  // 0 = unlimited

    // Engine-label (fen/TSV) value conversion threshold in centipawns.
    int cpWinThreshold = 100;
};

struct SlSplitSummary {
    std::string split;
    std::uint64_t games = 0;
    std::uint64_t positions = 0;
    std::uint64_t shards = 0;
    std::vector<std::string> shardFiles;
};

struct SlImportSummary {
    std::string format;
    std::string outputDir;
    std::string manifestPath;
    std::uint64_t gamesSeen = 0;
    std::uint64_t gamesImported = 0;
    std::uint64_t gamesSkipped = 0;
    std::uint64_t positionsImported = 0;
    std::uint64_t positionsSkipped = 0;
    std::uint64_t whiteWins = 0;
    std::uint64_t blackWins = 0;
    std::uint64_t draws = 0;
    SlSplitSummary train;
    SlSplitSummary val;
    SlSplitSummary test;
    std::uint64_t elapsedMs = 0;
};

// Runs the SL importer and writes replay-v2 shards, JSON sidecars and
// dataset_manifest.json under config.outputDir. Throws std::invalid_argument on
// bad config or std::runtime_error on I/O failures.
SlImportSummary runSlImport(const SlImportConfig& config);

// Maps a centipawn evaluation (side-to-move perspective) to replay-v2 WDL
// target in {-1, 0, +1} using symmetric threshold cpWinThreshold.
std::int8_t cpToWdlValue(double centipawns, int cpWinThreshold);

// Deterministic split assignment: 0 = train, 1 = val, 2 = test.
int assignSlSplit(std::uint64_t seed, std::uint64_t gameKey, double trainRatio, double valRatio,
                  double testRatio);

}  // namespace chessgo
