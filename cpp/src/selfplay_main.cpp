#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/neural_client.hpp"
#include "chessgo/selfplay.hpp"
#include "chessgo/starts.hpp"

namespace {

void printUsage(std::ostream& out) {
    out << "Usage: chessgo-selfplay [options]\n"
           "  --output-dir DIR (required) --games N --workers N --visits N --batch N\n"
           "  --temperature F --temperature-decay F --dirichlet-alpha F --dirichlet-epsilon F\n"
           "  --c-puct F --fpu-reduction F --fpu-value F --max-plies N --seed N\n"
           "  --generation N --game-id-base N --shard-size N --starts-file FILE\n"
           "  --evaluator neural|uniform (default neural)\n"
           "  Neural options: --host HOST --port PORT --model-id N --timeout-ms N\n"
           "    --featureset nohistory20|history56 (must match the served checkpoint)\n"
           "  (uniform is a wiring smoke-test baseline only, never RL training data.)\n";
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
    std::string host = "127.0.0.1";
    int port = 5000;
    int modelId = 0;
    int timeoutMs = 30000;
    chessgo::FeatureSet featureSet = chessgo::FeatureSet::NoHistory20;
    std::string evaluatorKind = "neural";
    int games = 16;
    int workers = 4;
    std::vector<chessgo::StartPosition> starts;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions options;
    options.config.seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            printUsage(std::cout);
            std::exit(0);
        } else if (flag == "--output-dir") {
            options.config.outputDir = requireValue(argc, argv, i, flag);
        } else if (flag == "--games") {
            options.games = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--workers") {
            options.workers = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--visits") {
            options.config.visits = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--batch") {
            options.config.batchSize = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--temperature") {
            options.config.temperature = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--temperature-decay") {
            options.config.temperatureDecay = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--dirichlet-alpha") {
            options.config.dirichletAlpha = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--dirichlet-epsilon") {
            options.config.dirichletEpsilon = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--c-puct") {
            options.config.cPuct = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-reduction") {
            options.config.fpuReduction = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-value") {
            options.config.fpuValue = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--max-plies") {
            options.config.maxPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--seed") {
            options.config.seed = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--generation") {
            const int generation = parseInt(requireValue(argc, argv, i, flag), flag);
            if (generation < 0) {
                throw std::invalid_argument("--generation must be non-negative");
            }
            options.config.generation = static_cast<std::uint32_t>(generation);
        } else if (flag == "--game-id-base") {
            const int gameIdBase = parseInt(requireValue(argc, argv, i, flag), flag);
            if (gameIdBase < 0) {
                throw std::invalid_argument("--game-id-base must be non-negative");
            }
            options.config.gameIdBase = static_cast<std::uint32_t>(gameIdBase);
        } else if (flag == "--shard-size") {
            options.config.shardSize = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--starts-file") {
            options.starts = chessgo::loadStarts(requireValue(argc, argv, i, flag));
        } else if (flag == "--evaluator") {
            options.evaluatorKind = requireValue(argc, argv, i, flag);
        } else if (flag == "--host") {
            options.host = requireValue(argc, argv, i, flag);
        } else if (flag == "--port") {
            options.port = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--model-id") {
            options.modelId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--timeout-ms") {
            options.timeoutMs = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--featureset") {
            if (!chessgo::parseFeatureSet(requireValue(argc, argv, i, flag), options.featureSet)) {
                throw std::invalid_argument("invalid featureset (expected nohistory20 or history56)");
            }
        } else {
            throw std::invalid_argument("unknown option: " + flag);
        }
    }
    if (options.config.outputDir.empty()) {
        throw std::invalid_argument("--output-dir is required");
    }
    if (options.games <= 0 || options.workers <= 0 || options.config.visits <= 0 || options.config.batchSize <= 0 ||
        options.config.maxPlies <= 0 || options.config.shardSize <= 0) {
        throw std::invalid_argument("--games/--workers/--visits/--batch/--max-plies/--shard-size must be positive");
    }
    if (options.evaluatorKind != "neural" && options.evaluatorKind != "uniform") {
        throw std::invalid_argument("--evaluator must be neural or uniform");
    }
    if (!std::isfinite(options.config.temperature) || options.config.temperature < 0.0f) {
        throw std::invalid_argument("--temperature must be finite and non-negative");
    }
    if (!std::isfinite(options.config.temperatureDecay) || options.config.temperatureDecay <= 0.0f ||
        options.config.temperatureDecay > 1.0f) {
        throw std::invalid_argument("--temperature-decay must be finite and in (0, 1]");
    }
    if (!std::isfinite(options.config.dirichletAlpha) || options.config.dirichletAlpha < 0.0f) {
        throw std::invalid_argument("--dirichlet-alpha must be finite and non-negative");
    }
    if (!std::isfinite(options.config.dirichletEpsilon) || options.config.dirichletEpsilon < 0.0f ||
        options.config.dirichletEpsilon > 1.0f) {
        throw std::invalid_argument("--dirichlet-epsilon must be finite and in [0, 1]");
    }
    if (!std::isfinite(options.config.cPuct) || options.config.cPuct < 0.0f) {
        throw std::invalid_argument("--c-puct must be finite and non-negative");
    }
    if (!std::isfinite(options.config.fpuReduction) || !std::isfinite(options.config.fpuValue)) {
        throw std::invalid_argument("--fpu-reduction and --fpu-value must be finite");
    }
    if (options.evaluatorKind == "neural") {
        if (options.port <= 0 || options.port > 65535) {
            throw std::invalid_argument("--port must be in 1..65535");
        }
        if (options.modelId < 0) {
            throw std::invalid_argument("--model-id must be non-negative");
        }
        if (options.timeoutMs <= 0) {
            throw std::invalid_argument("--timeout-ms must be positive");
        }
        if (options.config.batchSize > chessgo::kMaxNeuralBatch) {
            throw std::invalid_argument("--batch exceeds neural protocol limit (" +
                                        std::to_string(chessgo::kMaxNeuralBatch) + ")");
        }
    }
    if (options.workers > options.games) {
        options.workers = options.games;
    }
    return options;
}

// One worker thread owns its whole stack (NeuralClient -> NeuralEvaluator ->
// MCTS per game): a NeuralClient is a single socket and is never shared
// across threads. Workers of one process therefore present many in-flight
// leaf batches that the inference server coalesces into large GPU forwards.
struct WorkerStack {
    std::unique_ptr<chessgo::NeuralClient> client;
    std::unique_ptr<chessgo::NeuralEvaluator> neural;
    std::unique_ptr<chessgo::UniformEvaluator> uniform;
    std::unique_ptr<chessgo::SingleEvaluatorAdapter> adapter;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        CliOptions options = parseArgs(argc, argv);
        std::filesystem::create_directories(options.config.outputDir);

        std::vector<chessgo::SelfPlaySummary> summaries(static_cast<std::size_t>(options.workers));
        std::vector<std::exception_ptr> failures(static_cast<std::size_t>(options.workers));
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(options.workers));
        for (int worker = 0; worker < options.workers; ++worker) {
            const int base = options.games / options.workers;
            const int extra = options.games % options.workers;
            const int firstGame = worker * base + std::min(worker, extra);
            const int gameCount = base + (worker < extra ? 1 : 0);
            threads.emplace_back([&, worker, firstGame, gameCount]() {
                try {
                    WorkerStack stack;
                    const chessgo::BatchedEvaluator* evaluator = nullptr;
                    if (options.evaluatorKind == "neural") {
                        chessgo::NeuralClientConfig clientConfig;
                        clientConfig.host = options.host;
                        clientConfig.port = options.port;
                        clientConfig.modelId = options.modelId;
                        clientConfig.timeoutMs = options.timeoutMs;
                        clientConfig.featureSet = options.featureSet;
                        stack.client = std::make_unique<chessgo::NeuralClient>(clientConfig);
                        stack.neural = std::make_unique<chessgo::NeuralEvaluator>(*stack.client);
                        evaluator = stack.neural.get();
                    } else {
                        stack.uniform = std::make_unique<chessgo::UniformEvaluator>();
                        stack.adapter = std::make_unique<chessgo::SingleEvaluatorAdapter>(*stack.uniform);
                        evaluator = stack.adapter.get();
                    }
                    chessgo::SelfPlayConfig config = options.config;
                    config.workerId = static_cast<std::uint32_t>(worker);
                    config.gameIdBase = options.config.gameIdBase + static_cast<std::uint32_t>(firstGame);
                    summaries[static_cast<std::size_t>(worker)] =
                        chessgo::runSelfPlay(*evaluator, config, gameCount, options.starts);
                } catch (...) {
                    failures[static_cast<std::size_t>(worker)] = std::current_exception();
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        for (const std::exception_ptr& failure : failures) {
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        chessgo::SelfPlaySummary total;
        for (const chessgo::SelfPlaySummary& summary : summaries) {
            total.games += summary.games;
            total.positions += summary.positions;
            total.whiteWins += summary.whiteWins;
            total.blackWins += summary.blackWins;
            total.draws += summary.draws;
            total.adjudicated += summary.adjudicated;
            total.checkmates += summary.checkmates;
            total.stalemates += summary.stalemates;
            total.insufficientMaterial += summary.insufficientMaterial;
            total.fiftyMoveRule += summary.fiftyMoveRule;
            total.threefoldRepetition += summary.threefoldRepetition;
            total.elapsedMs = std::max(total.elapsedMs, summary.elapsedMs);
        }
        std::cout << "{\"games\":" << total.games << ",\"positions\":" << total.positions
                  << ",\"whiteWins\":" << total.whiteWins << ",\"blackWins\":" << total.blackWins
                  << ",\"draws\":" << total.draws << ",\"adjudicated\":" << total.adjudicated
                  << ",\"checkmates\":" << total.checkmates << ",\"stalemates\":" << total.stalemates
                  << ",\"insufficientMaterial\":" << total.insufficientMaterial
                  << ",\"fiftyMoveRule\":" << total.fiftyMoveRule
                  << ",\"threefoldRepetition\":" << total.threefoldRepetition
                  << ",\"elapsedMs\":" << total.elapsedMs << ",\"workers\":" << options.workers
                  << ",\"visits\":" << options.config.visits << ",\"batch\":" << options.config.batchSize
                  << ",\"evaluator\":\"" << options.evaluatorKind << "\"}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-selfplay error: " << error.what() << "\n";
        return 1;
    }
}
