#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "chessgo/simulator.hpp"

namespace {

void printUsage() {
    std::cout
        << "Usage: chessgo-sim --input positions.tsv --output labels.tsv [options]\n"
        << "  Input lines:  fen \\t game_key [\\t played_uci [\\t ignored...]]\n"
        << "                (played_uci is always included in soft targets with its searched weight)\n"
        << "  Output lines: fen \\t best_uci \\t cp:<cp> \\t move:weight,... \\t game_key [\\t depth[:bound]]\n"
        << "                (drop-in input for chessgo-slimport --format fen)\n"
        << "  --depth N            root search depth in plies (default 12)\n"
        << "  --max-nodes N        per-position node budget (default 60000)\n"
        << "  --topk N             soft targets per position (default 8)\n"
        << "  --temp-cp F          soft target temperature in cp (default 30)\n"
        << "  --limit N            only process first N positions (0 = all)\n"
        << "  --threads N          worker threads (0 = hardware concurrency)\n"
        << "  --scores-out FILE    optional per-option scores: fen \\t move:cp[*bound],...\n"
        << "  --min-depth N        skip rows whose achieved search depth is below N\n";
}

std::string requireValue(int argc, char** argv, int& index, const char* flag) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + flag);
    }
    return argv[++index];
}

int parseInt(const std::string& value, const char* flag) {
    std::size_t consumed = 0;
    const int parsed = std::stoi(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument(std::string("invalid integer for ") + flag + ": " + value);
    }
    return parsed;
}

std::uint64_t parseU64(const std::string& value, const char* flag) {
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument(std::string("invalid unsigned integer for ") + flag + ": " + value);
    }
    return parsed;
}

double parseDouble(const std::string& value, const char* flag) {
    std::size_t consumed = 0;
    const double parsed = std::stod(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument(std::string("invalid number for ") + flag + ": " + value);
    }
    return parsed;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        chessgo::SimulateFileConfig config;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--help" || flag == "-h") {
                printUsage();
                return 0;
            } else if (flag == "--input") {
                config.inputPath = requireValue(argc, argv, i, "--input");
            } else if (flag == "--output") {
                config.outputPath = requireValue(argc, argv, i, "--output");
            } else if (flag == "--scores-out") {
                config.scoresPath = requireValue(argc, argv, i, "--scores-out");
            } else if (flag == "--depth") {
                config.sim.depth = parseInt(requireValue(argc, argv, i, "--depth"), "--depth");
            } else if (flag == "--max-nodes") {
                config.sim.maxNodesPerPosition =
                    parseU64(requireValue(argc, argv, i, "--max-nodes"), "--max-nodes");
            } else if (flag == "--topk") {
                config.sim.topK = parseInt(requireValue(argc, argv, i, "--topk"), "--topk");
            } else if (flag == "--temp-cp") {
                config.sim.softTempCp = parseDouble(requireValue(argc, argv, i, "--temp-cp"), "--temp-cp");
            } else if (flag == "--limit") {
                config.limit = parseU64(requireValue(argc, argv, i, "--limit"), "--limit");
            } else if (flag == "--threads") {
                config.threads = parseInt(requireValue(argc, argv, i, "--threads"), "--threads");
            } else if (flag == "--min-depth") {
                config.minAchievedDepth = parseInt(requireValue(argc, argv, i, "--min-depth"), "--min-depth");
            } else {
                throw std::invalid_argument("unknown option: " + flag);
            }
        }

        const chessgo::SimulateSummary summary = chessgo::simulatePositionsFile(config);
        std::cout << "{\"positionsSeen\":" << summary.positionsSeen
                  << ",\"positionsWritten\":" << summary.positionsWritten
                  << ",\"positionsSkipped\":" << summary.positionsSkipped
                  << ",\"positionsBelowMinDepth\":" << summary.positionsBelowMinDepth
                  << ",\"positionsBoundSkipped\":" << summary.positionsBoundSkipped
                  << ",\"abortedSearches\":" << summary.abortedSearches
                  << ",\"playedPresent\":" << summary.playedPresent
                  << ",\"playedLegal\":" << summary.playedLegal
                  << ",\"playedWritten\":" << summary.playedWritten
                  << ",\"depth\":" << config.sim.depth
                  << ",\"topK\":" << config.sim.topK
                  << ",\"tempCp\":" << config.sim.softTempCp
                  << ",\"maxNodesPerPosition\":" << config.sim.maxNodesPerPosition
                  << ",\"avgAchievedDepth\":"
                  << (summary.positionsWritten > 0
                          ? static_cast<double>(summary.totalAchievedDepth) /
                                static_cast<double>(summary.positionsWritten)
                          : 0.0)
                  << ",\"totalNodes\":" << summary.totalNodes
                  << ",\"elapsedMs\":" << summary.elapsedMs
                  << ",\"positionsPerSecond\":" << summary.positionsPerSecond << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-sim error: " << error.what() << "\n";
        return 1;
    }
}
