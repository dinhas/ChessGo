#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "chessgo/mcts.hpp"
#include "chessgo/neural_client.hpp"
#include "chessgo/uci_engine.hpp"

namespace {

void printUsage(std::ostream& out) {
    out << "Usage: chessgo-uci [options]\n"
           "  --evaluator material|neural   evaluator backend (default material)\n"
           "  --host HOST                   neural server host (default 127.0.0.1)\n"
           "  --port PORT                   neural server port (default 5000)\n"
           "  --model-id N                  neural server model id (default 0)\n"
           "  --timeout-ms N                neural RPC timeout in ms (default 30000)\n"
           "  --batch N                     batched MCTS leaves per neural call (default 4)\n"
           "  --c-puct F                    PUCT exploration constant (default 1.5)\n"
           "  --fpu-reduction F             first-play urgency reduction (default 0.15)\n"
           "  --fpu-value F                 absolute unvisited Q when reduction is 0 (default 0.0)\n"
           "  --mate-discount F           deprecated no-op: must be 1.0 (proven-state ordering replaces scalar mate discount)\n"
           "  --featureset FS             neural input featureset: nohistory20 (default) or history56;\n"
           "                              must match the checkpoint registered under --model-id\n";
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

struct CliOptions {
    std::string evaluator = "material";
    chessgo::NeuralClientConfig neural;
    chessgo::MctsConfig mcts;
    int batchSize = 4;
};

CliOptions parseArgs(int argc, char** argv) {
    CliOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            printUsage(std::cout);
            std::exit(0);
        } else if (flag == "--evaluator") {
            options.evaluator = requireValue(argc, argv, i, flag);
        } else if (flag == "--host") {
            options.neural.host = requireValue(argc, argv, i, flag);
        } else if (flag == "--port") {
            options.neural.port = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--model-id") {
            options.neural.modelId = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--timeout-ms") {
            options.neural.timeoutMs = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--batch") {
            options.batchSize = parseInt(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--c-puct") {
            options.mcts.cPuct = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-reduction") {
            options.mcts.fpuReduction = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--fpu-value") {
            options.mcts.fpuValue = parseFloat(requireValue(argc, argv, i, flag), flag);
        } else if (flag == "--mate-discount") {
            const float value = parseFloat(requireValue(argc, argv, i, flag), flag);
            if (value != 1.0f) {
                throw std::invalid_argument(
                    "--mate-discount must be 1.0: scalar mate discount removed, proven-state "
                    "ordering replaces it (docs/rl-v3-design.md §4.4)");
            }
        } else if (flag == "--featureset") {
            const std::string value = requireValue(argc, argv, i, flag);
            if (!chessgo::parseFeatureSet(value, options.neural.featureSet)) {
                throw std::invalid_argument("invalid featureset for --featureset: " + value +
                                             " (expected nohistory20 or history56)");
            }
        } else {
            throw std::invalid_argument("unknown option: " + flag);
        }
    }
    if (options.evaluator != "material" && options.evaluator != "neural") {
        throw std::invalid_argument("--evaluator must be 'material' or 'neural'");
    }
    if (options.batchSize < 1) {
        throw std::invalid_argument("--batch must be >= 1");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    try {
        const CliOptions options = parseArgs(argc, argv);
        if (options.evaluator == "neural") {
            chessgo::NeuralClient client(options.neural);
            chessgo::NeuralEvaluator evaluator(client);
            chessgo::uci::UciEngine engine(std::cin, std::cout, evaluator, options.mcts, options.batchSize);
            engine.run();
        } else {
            chessgo::uci::UciEngine engine(std::cin, std::cout);
            engine.run();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chessgo-uci error: " << error.what() << "\n";
        return 1;
    }
}
