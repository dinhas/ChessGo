#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/match.hpp"
#include "chessgo/neural_client.hpp"
#include "chessgo/starts.hpp"

namespace {

void printUsage(std::ostream& out) {
    out << "Usage: chessgo-match [options]\n"
           "  --games N --visits N --batch N --c-puct F --fpu-reduction F --fpu-value F --mate-discount F(1.0) --max-plies N\n"
           "  --opening-plies N --seed N --no-swap-colors --details-out FILE --starts-file FILE\n"
           "  --candidate KIND --opponent KIND     KIND = random|uniform|material|neural\n"
           "  --candidate-visits N --opponent-visits N\n"
           "  Neural side options (prefix --candidate- or --opponent-):\n"
           "    --candidate-host HOST --candidate-port PORT --candidate-model-id N --candidate-timeout-ms N\n"
           "    --candidate-featureset nohistory20|history56 (must match that side's checkpoint)\n"
           "  (uniform/material MCTS players are development baselines only, never training data.)\n";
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

struct SideCli {
    std::string kind;
    std::string host = "127.0.0.1";
    int port = 5000;
    int modelId = 0;
    int timeoutMs = 30000;
    int visits = -1;
    chessgo::FeatureSet featureSet = chessgo::FeatureSet::NoHistory20;
};

chessgo::FeatureSet parseFeatureSetFlag(const std::string& value, const std::string& flag) {
    chessgo::FeatureSet featureSet = chessgo::FeatureSet::NoHistory20;
    if (!chessgo::parseFeatureSet(value, featureSet)) {
        throw std::invalid_argument("invalid featureset for " + flag + ": " + value +
                                     " (expected nohistory20 or history56)");
    }
    return featureSet;
}

struct CliOptions {
    chessgo::MatchConfig config;
    SideCli candidate;
    SideCli opponent;
    int batchSize = 4;
    float cPuct = 1.5f;
    float fpuReduction = 0.15f;
    float fpuValue = 0.0f;
    std::string detailsOut;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions options;
    options.config.games = 2;
    options.config.seed = 1;
    options.candidate.kind = "neural";
    options.opponent.kind = "random";
    int globalVisits = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            printUsage(std::cout);
            std::exit(0);
        } else if (flag == "--games") {
            options.config.games = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--visits") {
            globalVisits = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--batch") {
            options.batchSize = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--c-puct") {
            options.cPuct = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-reduction") {
            options.fpuReduction = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-value") {
            options.fpuValue = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--mate-discount") {
            const float value = parseFloat(requireValue(argc, argv, i, flag), flag);
            if (value != 1.0f) {
                throw std::invalid_argument(
                    "--mate-discount must be 1.0: scalar mate discount removed, proven-state "
                    "ordering replaces it (docs/rl-v3-design.md §4.4)");
            }
        } else if (flag == "--max-plies") {
            options.config.maxPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opening-plies") {
            options.config.randomOpeningPlies = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--seed") {
            options.config.seed = parseU64(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--no-swap-colors") {
            options.config.swapColors = false;
        } else if (flag == "--details-out") {
            options.detailsOut = requireValue(argc, argv, i, flag);
        } else if (flag == "--starts-file") {
            options.config.starts = chessgo::loadStarts(requireValue(argc, argv, i, flag));
        } else if (flag == "--candidate") {
            options.candidate.kind = requireValue(argc, argv, i, flag);
        } else if (flag == "--opponent") {
            options.opponent.kind = requireValue(argc, argv, i, flag);
        } else if (flag == "--candidate-visits") {
            options.candidate.visits = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opponent-visits") {
            options.opponent.visits = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--candidate-host") {
            options.candidate.host = requireValue(argc, argv, i, flag);
        } else if (flag == "--candidate-port") {
            options.candidate.port = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--candidate-model-id") {
            options.candidate.modelId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--candidate-timeout-ms") {
            options.candidate.timeoutMs = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--candidate-featureset") {
            options.candidate.featureSet = parseFeatureSetFlag(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opponent-host") {
            options.opponent.host = requireValue(argc, argv, i, flag);
        } else if (flag == "--opponent-port") {
            options.opponent.port = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opponent-model-id") {
            options.opponent.modelId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opponent-timeout-ms") {
            options.opponent.timeoutMs = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--opponent-featureset") {
            options.opponent.featureSet = parseFeatureSetFlag(requireValue(argc, argv, i, flag), flag);
        } else {
            throw std::invalid_argument("unknown option: " + flag);
        }
    }

    if (options.config.games <= 0) {
        throw std::invalid_argument("--games must be positive");
    }
    if (globalVisits <= 0) {
        throw std::invalid_argument("--visits must be positive");
    }
    if (options.batchSize <= 0) {
        throw std::invalid_argument("--batch must be positive");
    }
    if (options.config.maxPlies <= 0) {
        throw std::invalid_argument("--max-plies must be positive");
    }
    if (options.config.randomOpeningPlies < 0) {
        throw std::invalid_argument("--opening-plies must be non-negative");
    }
    if (options.candidate.visits < 0) {
        options.candidate.visits = globalVisits;
    }
    if (options.opponent.visits < 0) {
        options.opponent.visits = globalVisits;
    }
    if (options.candidate.visits <= 0 || options.opponent.visits <= 0) {
        throw std::invalid_argument("visit counts must be positive");
    }
    const auto validKind = [](const std::string& kind) {
        return kind == "random" || kind == "uniform" || kind == "material" || kind == "neural";
    };
    if (!validKind(options.candidate.kind) || !validKind(options.opponent.kind)) {
        throw std::invalid_argument("player kind must be random, uniform, material or neural");
    }
    return options;
}

// Evaluators are held through stable heap pointers so the references stored in
// SingleEvaluatorAdapter / NeuralEvaluator stay valid when BuiltSide is moved.
struct BuiltSide {
    std::unique_ptr<chessgo::NeuralClient> client;
    std::unique_ptr<chessgo::NeuralEvaluator> neural;
    std::unique_ptr<chessgo::UniformEvaluator> uniform;
    std::unique_ptr<chessgo::MaterialEvaluator> material;
    std::unique_ptr<chessgo::SingleEvaluatorAdapter> adapter;
    chessgo::MatchSideConfig config;
};

BuiltSide buildSide(const SideCli& cli, int batchSize, float cPuct, float fpuReduction, float fpuValue) {
    BuiltSide side;
    side.config.visits = cli.visits;
    side.config.batchSize = batchSize;
    side.config.cPuct = cPuct;
    side.config.fpuReduction = fpuReduction;
    side.config.fpuValue = fpuValue;
    if (cli.kind == "random") {
        side.config.kind = chessgo::MatchPlayerKind::Random;
        side.config.evaluator = nullptr;
    } else if (cli.kind == "neural") {
        chessgo::NeuralClientConfig clientConfig;
        clientConfig.host = cli.host;
        clientConfig.port = cli.port;
        clientConfig.modelId = cli.modelId;
        clientConfig.timeoutMs = cli.timeoutMs;
        clientConfig.featureSet = cli.featureSet;
        side.client = std::make_unique<chessgo::NeuralClient>(clientConfig);
        side.neural = std::make_unique<chessgo::NeuralEvaluator>(*side.client);
        side.config.kind = chessgo::MatchPlayerKind::Mcts;
        side.config.evaluator = side.neural.get();
    } else if (cli.kind == "uniform") {
        side.uniform = std::make_unique<chessgo::UniformEvaluator>();
        side.adapter = std::make_unique<chessgo::SingleEvaluatorAdapter>(*side.uniform);
        side.config.kind = chessgo::MatchPlayerKind::Mcts;
        side.config.evaluator = side.adapter.get();
    } else {
        side.material = std::make_unique<chessgo::MaterialEvaluator>();
        side.adapter = std::make_unique<chessgo::SingleEvaluatorAdapter>(*side.material);
        side.config.kind = chessgo::MatchPlayerKind::Mcts;
        side.config.evaluator = side.adapter.get();
    }
    return side;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CliOptions options = parseArgs(argc, argv);
        BuiltSide candidate =
            buildSide(options.candidate, options.batchSize, options.cPuct, options.fpuReduction, options.fpuValue);
        BuiltSide opponent =
            buildSide(options.opponent, options.batchSize, options.cPuct, options.fpuReduction, options.fpuValue);

        std::vector<chessgo::MatchGameResult> results;
        const chessgo::MatchSummary summary =
            chessgo::runMatch(candidate.config, opponent.config, options.config, &results);

        if (!options.detailsOut.empty()) {
            std::ofstream out(options.detailsOut, std::ios::trunc);
            if (!out) {
                throw std::runtime_error("cannot open details file for writing: " + options.detailsOut);
            }
            for (const chessgo::MatchGameResult& game : results) {
                out << "{\"game\":" << game.gameIndex
                    << ",\"candidateIsWhite\":" << (game.candidateIsWhite ? "true" : "false")
                    << ",\"candidateResult\":" << game.candidateResult << ",\"whiteResult\":" << game.whiteResult
                    << ",\"plies\":" << game.plies << ",\"openingPlies\":" << game.openingPlies
                    << ",\"reason\":\"" << chessgo::toString(game.reason) << "\""
                    << ",\"adjudicated\":" << (game.adjudicated ? "true" : "false")
                    << ",\"openingSeed\":" << game.openingSeed << ",\"startIndex\":" << game.startIndex << "}\n";
            }
            if (!out) {
                throw std::runtime_error("failed while writing details file: " + options.detailsOut);
            }
        }

        std::cout << std::fixed << std::setprecision(4) << "{\"games\":" << summary.games
                  << ",\"wins\":" << summary.wins << ",\"losses\":" << summary.losses
                  << ",\"draws\":" << summary.draws << ",\"adjudicated\":" << summary.adjudicated
                  << ",\"score\":" << summary.score << ",\"elapsedMs\":" << summary.elapsedMs
                  << ",\"candidateVisits\":" << options.candidate.visits
                  << ",\"opponentVisits\":" << options.opponent.visits
                  << ",\"candidateKind\":\"" << options.candidate.kind << "\""
                  << ",\"opponentKind\":\"" << options.opponent.kind << "\""
                  << ",\"candidateFeatureset\":\"" << chessgo::featureSetName(options.candidate.featureSet) << "\""
                  << ",\"opponentFeatureset\":\"" << chessgo::featureSetName(options.opponent.featureSet) << "\"}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-match error: " << error.what() << "\n";
        return 1;
    }
}
