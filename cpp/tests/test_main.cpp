// Unity test entry point.
//
// All production .cpp files and test files are included here so the whole test
// binary can also be bundled into a single translation unit and executed on
// Compiler Explorer via tools/ce_runner.py. CMake builds the real UCI binary from
// the separate source files so each translation unit is still compiled on its own.

#include "../src/game.cpp"
#include "../src/starts.cpp"
#include "../src/evaluator.cpp"
#include "../src/encoding.cpp"
#include "../src/mcts.cpp"
#include "../src/replay.cpp"
#include "../src/slimport.cpp"
#include "../src/selfplay.cpp"
#include "../src/neural_client.cpp"
#include "../src/match.cpp"
#include "../src/uci_engine.cpp"
#include "../src/simulator.cpp"

#include "test_framework.hpp"
#include "test_game.cpp"
#include "test_perft.cpp"
#include "test_invariants.cpp"
#include "test_stress.cpp"
#include "test_mcts.cpp"
#include "test_encoding.cpp"
#include "test_replay.cpp"
#include "test_slimport.cpp"
#include "test_batch_mcts.cpp"
#include "test_selfplay.cpp"
#include "test_match.cpp"
#include "test_uci.cpp"
#include "test_simulator.cpp"

int main(int argc, char** argv) {
    return chessgo::test::runAll(argc, argv);
}
