#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "chessgo/slimport.hpp"

namespace {

void printUsage(std::ostream& out) {
    out << "Usage: chessgo-slimport --input FILE --output-dir DIR [options]\n"
           "  --format pgn|fen              input format (default pgn)\n"
           "  --source TEXT                 dataset source provenance label\n"
           "  --license TEXT                dataset license label\n"
           "  --generation N                replay generation label (default 0)\n"
           "  --shard-size N                records per packed .cgr shard (default 10000)\n"
           "  --train-ratio F               train split ratio (default 0.95)\n"
           "  --val-ratio F                 val split ratio (default 0.05)\n"
           "  --test-ratio F                test split ratio (default 0.0)\n"
           "  --split-seed N                deterministic game-level split seed\n"
           "  --min-elo N                   minimum Elo for both players in PGN (default 0)\n"
           "  --min-plies N                 minimum game length in plies (default 1)\n"
           "  --max-plies N                 maximum ply index imported per game (default 512)\n"
           "  --skip-plies N                initial plies skipped per game (default 0)\n"
           "  --sample-every N              keep 1 of every N plies (default 1)\n"
           "  --skip-draws                  drop drawn games/positions\n"
           "  --include-unfinished          keep PGN games with Result '*'\n"
           "  --mark-truncated-adjudicated  mark truncated games as adjudicated draws\n"
           "  --max-games N                 cap imported games (0 = unlimited)\n"
           "  --max-positions N             cap imported positions (0 = unlimited)\n"
           "  --cp-win-threshold N          centipawn threshold for WDL mapping in fen mode (default 100)\n";
}

std::string requireValue(int argc, char** argv, int& index, const std::string& flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument("missing value for " + flag);
    }
    return std::string(argv[++index]);
}

int parseInt(const std::string& value, const std::string& flag) {
    std::size_t consumed = 0;
    const int parsed = std::stoi(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument("invalid integer for " + flag + ": " + value);
    }
    return parsed;
}

double parseDouble(const std::string& value, const std::string& flag) {
    std::size_t consumed = 0;
    const double parsed = std::stod(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument("invalid number for " + flag + ": " + value);
    }
    return parsed;
}

std::uint64_t parseU64(const std::string& value, const std::string& flag) {
    std::size_t consumed = 0;
    const unsigned long long parsed = std::stoull(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument("invalid integer for " + flag + ": " + value);
    }
    return static_cast<std::uint64_t>(parsed);
}

chessgo::SlImportConfig parseArgs(int argc, char** argv) {
    chessgo::SlImportConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            printUsage(std::cout);
            std::exit(0);
        } else if (flag == "--input") {
            cfg.inputPath = requireValue(argc, argv, i, flag);
        } else if (flag == "--output-dir") {
            cfg.outputDir = requireValue(argc, argv, i, flag);
        } else if (flag == "--format") {
            cfg.format = requireValue(argc, argv, i, flag);
        } else if (flag == "--source") {
            cfg.source = requireValue(argc, argv, i, flag);
        } else if (flag == "--license") {
            cfg.license = requireValue(argc, argv, i, flag);
        } else if (flag == "--generation") {
            cfg.generation = static_cast<std::uint32_t>(parseU64(requireValue(argc, argv, i, flag), flag));
        } else if (flag == "--shard-size") {
            cfg.shardSize = static_cast<std::uint32_t>(parseU64(requireValue(argc, argv, i, flag), flag));
        } else if (flag == "--train-ratio") {
            cfg.trainRatio = parseDouble(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--val-ratio") {
            cfg.valRatio = parseDouble(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--test-ratio") {
            cfg.testRatio = parseDouble(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--split-seed") {
            cfg.splitSeed = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--min-elo") {
            cfg.minElo = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--min-plies") {
            cfg.minPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--max-plies") {
            cfg.maxPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--skip-plies") {
            cfg.skipPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--sample-every") {
            cfg.sampleEvery = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--skip-draws") {
            cfg.skipDraws = true;
        } else if (flag == "--include-unfinished") {
            cfg.skipUnfinished = false;
        } else if (flag == "--mark-truncated-adjudicated") {
            cfg.markTruncatedAdjudicated = true;
        } else if (flag == "--max-games") {
            cfg.maxGames = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--max-positions") {
            cfg.maxPositions = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--cp-win-threshold") {
            cfg.cpWinThreshold = parseInt(requireValue(argc, argv, i, flag), flag);
        } else {
            throw std::invalid_argument("unknown option: " + flag);
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const chessgo::SlImportConfig cfg = parseArgs(argc, argv);
        const chessgo::SlImportSummary s = chessgo::runSlImport(cfg);
        std::cout << "{\"format\":\"" << s.format << "\""
                  << ",\"gamesSeen\":" << s.gamesSeen
                  << ",\"gamesImported\":" << s.gamesImported
                  << ",\"gamesSkipped\":" << s.gamesSkipped
                  << ",\"positionsImported\":" << s.positionsImported
                  << ",\"positionsSkipped\":" << s.positionsSkipped
                  << ",\"whiteWins\":" << s.whiteWins
                  << ",\"blackWins\":" << s.blackWins
                  << ",\"draws\":" << s.draws
                  << ",\"trainPositions\":" << s.train.positions
                  << ",\"valPositions\":" << s.val.positions
                  << ",\"testPositions\":" << s.test.positions
                  << ",\"trainShards\":" << s.train.shards
                  << ",\"valShards\":" << s.val.shards
                  << ",\"testShards\":" << s.test.shards
                  << ",\"elapsedMs\":" << s.elapsedMs
                  << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-slimport error: " << error.what() << "\n";
        return 1;
    }
}
