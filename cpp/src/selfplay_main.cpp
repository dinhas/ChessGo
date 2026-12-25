#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/neural_client.hpp"
#include "chessgo/selfplay.hpp"
#include "chessgo/starts.hpp"

namespace {

void printUsage(std::ostream& out) {
    out << "Usage: chessgo-selfplay [options]\n"
           "  --evaluator uniform|material|neural   evaluator (default neural; non-neural is for tests only)\n"
           "  --games N                             games to play (default 1)\n"
           "  --concurrent-games N                  games interleaved per worker via a coalescing evaluator (default 1)\n"
           "  --visits N                            MCTS visits per move (default 64)\n"
           "  --batch N                             batched leaf evaluations per call (default 4)\n"
           "  --temperature-plies N                 exploratory plies (default 12)\n"
           "  --temperature F                       sampling temperature (default 1.0)\n"
           "  --c-puct F                            PUCT constant (default 1.5)\n"
           "  --dirichlet-alpha F                   root Dirichlet alpha (default 0.3)\n"
           "  --dirichlet-epsilon F                 root Dirichlet epsilon (default 0.25)\n"
           "  --fpu-reduction F                     FPU reduction for unvisited children (default 0.15)\n"
           "  --fpu-value F                         absolute unvisited-child Q when reduction is 0 (default 0)\n"
           "  --mate-discount F                     deprecated no-op: must be 1.0 (proven-state ordering replaces scalar mate discount)\n"
           "  --max-plies N                         adjudication cap (default 512)\n"
           "  --seed N                              base RNG seed\n"
           "  --worker-id N                         worker index\n"
           "  --generation N                        generation label stored in shards\n"
           "  --output-dir DIR                      directory for shards/sidecars\n"
           "  --no-noise                            disable Dirichlet root noise\n"
           "  --no-shards                           do not write shards/sidecars\n"
           "  --starts-file PATH                    JSONL start positions; one game per playable line (overrides --games)\n"
           "  --start-type N                        start type 0..7 stored in record reserved field (default 0)\n"
           "  --noise-plies N                       apply Dirichlet noise only while ply < N (default: all plies)\n"
           "  --explore-temp-plies N                temperature plies for explore-flagged starts (default unused)\n"
           "  --explore-temperature F               sampling temperature for explore-flagged starts (default 0.8)\n"
           "  --host HOST --port PORT --model-id N --timeout-ms N   neural server settings\n";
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

float parseFloat(const std::string& value, const std::string& flag) {
    std::size_t consumed = 0;
    const float parsed = std::stof(value, &consumed);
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

struct CliOptions {
    chessgo::SelfPlayConfig config;
    std::string evaluator = "neural";
    chessgo::NeuralClientConfig neural;
    std::string startsFile;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions options;
    options.config.seed = 12345;
    options.config.outputDir = "selfplay_out";
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            printUsage(std::cout);
            std::exit(0);
        } else if (flag == "--evaluator") {
            options.evaluator = requireValue(argc, argv, i, flag);
        } else if (flag == "--games") {
            options.config.games = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--concurrent-games") {
            options.config.concurrentGames = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--visits") {
            options.config.visits = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--batch") {
            options.config.batchSize = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--temperature-plies") {
            options.config.temperaturePlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--temperature") {
            options.config.temperature = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--c-puct") {
            options.config.cPuct = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--dirichlet-alpha") {
            options.config.dirichletAlpha = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--dirichlet-epsilon") {
            options.config.dirichletEpsilon = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-reduction") {
            options.config.fpuReduction = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-value") {
            options.config.fpuValue = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--mate-discount") {
            const float value = parseFloat(requireValue(argc, argv, i, flag), flag);
            if (value != 1.0f) {
                throw std::invalid_argument(
                    "--mate-discount must be 1.0: scalar mate discount removed, proven-state "
                    "ordering replaces it (docs/rl-v3-design.md §4.4)");
            }
        } else if (flag == "--max-plies") {
            options.config.maxPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--seed") {
            options.config.seed = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--worker-id") {
            options.config.workerId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--generation") {
            options.config.generation = static_cast<std::uint32_t>(parseU64(requireValue(argc, argv, i, flag), flag));
        } else if (flag == "--output-dir") {
            options.config.outputDir = requireValue(argc, argv, i, flag);
        } else if (flag == "--no-noise") {
            options.config.useNoise = false;
        } else if (flag == "--no-shards") {
            options.config.writeShards = false;
        } else if (flag == "--starts-file") {
            options.startsFile = requireValue(argc, argv, i, flag);
        } else if (flag == "--start-type") {
            options.config.startType = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--noise-plies") {
            options.config.noisePlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--explore-temp-plies") {
            options.config.exploreTemperaturePlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--explore-temperature") {
            options.config.exploreTemperature = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--host") {
            options.neural.host = requireValue(argc, argv, i, flag);
        } else if (flag == "--port") {
            options.neural.port = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--model-id") {
            options.neural.modelId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--timeout-ms") {
            options.neural.timeoutMs = parseInt(requireValue(argc, argv, i, flag), flag);
        } else {
            throw std::invalid_argument("unknown option: " + flag);
        }
    }
    if (options.config.games <= 0) {
        throw std::invalid_argument("--games must be positive");
    }
    if (options.config.concurrentGames < 1 || options.config.concurrentGames > 64) {
        throw std::invalid_argument("--concurrent-games must be in [1, 64]");
    }
    if (options.config.visits <= 0) {
        throw std::invalid_argument("--visits must be positive");
    }
    if (options.config.batchSize <= 0) {
        throw std::invalid_argument("--batch must be positive");
    }
    if (options.config.maxPlies <= 0) {
        throw std::invalid_argument("--max-plies must be positive");
    }
    if (options.config.startType < 0 || options.config.startType > 7) {
        throw std::invalid_argument("--start-type must be in [0, 7]");
    }
    if (options.config.noisePlies < 0) {
        throw std::invalid_argument("--noise-plies must be non-negative");
    }
    if (!options.startsFile.empty()) {
        // One game per playable line in the file; the loader skips terminal
        // or invalid lines (counted on stderr), so --games is overridden.
        options.config.starts = chessgo::loadStarts(options.startsFile);
        options.config.games = static_cast<int>(options.config.starts.size());
    }
    if (options.evaluator != "neural" && options.evaluator != "uniform" && options.evaluator != "material") {
        throw std::invalid_argument("--evaluator must be neural, uniform or material");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CliOptions options = parseArgs(argc, argv);

        chessgo::SelfPlaySummary summary;
        if (options.evaluator == "neural") {
            chessgo::NeuralClient client(options.neural);
            chessgo::NeuralEvaluator evaluator(client);
            summary = chessgo::runSelfPlay(evaluator, options.config);
        } else if (options.evaluator == "material") {
            chessgo::MaterialEvaluator single;
            chessgo::SingleEvaluatorAdapter evaluator(single);
            summary = chessgo::runSelfPlay(evaluator, options.config);
        } else {
            chessgo::UniformEvaluator single;
            chessgo::SingleEvaluatorAdapter evaluator(single);
            summary = chessgo::runSelfPlay(evaluator, options.config);
        }

        const double elapsedSeconds = static_cast<double>(summary.elapsedMs) / 1000.0;
        const double positionsPerSecond = elapsedSeconds > 0.0 ? static_cast<double>(summary.positions) / elapsedSeconds : 0.0;
        const double gamesPerHour = elapsedSeconds > 0.0 ? static_cast<double>(summary.games) * 3600.0 / elapsedSeconds : 0.0;
        std::cout << std::fixed << std::setprecision(3) << "{\"games\":" << summary.games
                  << ",\"positions\":" << summary.positions << ",\"whiteWins\":" << summary.whiteWins
                  << ",\"blackWins\":" << summary.blackWins << ",\"draws\":" << summary.draws
                  << ",\"adjudicated\":" << summary.adjudicated << ",\"checkmates\":" << summary.checkmates
                  << ",\"stalemates\":" << summary.stalemates
                  << ",\"insufficientMaterial\":" << summary.insufficientMaterial
                  << ",\"fiftyMoveRule\":" << summary.fiftyMoveRule
                  << ",\"threefoldRepetition\":" << summary.threefoldRepetition
                  << ",\"elapsedMs\":" << summary.elapsedMs
                  << ",\"positionsPerSecond\":" << positionsPerSecond << ",\"gamesPerHour\":" << gamesPerHour
                  << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-selfplay error: " << error.what() << "\n";
        return 1;
    }
}
