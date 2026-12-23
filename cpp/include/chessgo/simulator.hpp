#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/game.hpp"

namespace chessgo {

// Hand-written alpha-beta simulator used to LABEL positions with our own
// engine instead of dragging in Stockfish/human labels: for every root move
// it reports the searched centipawn score (value that can be earned/lost),
// from which soft policy targets are built exactly like engine MultiPV labels.
//
// Search: negamax alpha-beta, MVV-LVA capture ordering + killers/history,
// quiescence over captures/promotions. Default depth 12 plies (the user's
// "12 levels" interpreted as 12 half-moves; 12 full rounds = 24 plies is not
// feasible per position). A per-position node budget bounds worst-case cost.

struct SimulatorConfig {
    int depth = 12;                       // plies at the root search
    std::uint64_t maxNodesPerPosition = 60000;
    int topK = 8;                         // soft targets written per position
    double softTempCp = 30.0;             // weight = exp(-cp_loss / temp)
    int quiescenceMaxPly = 64;            // absolute ply cap inside qsearch
};

struct RootMoveScore {
    Move move = Move(Move::NO_MOVE);
    int scoreCp = 0;  // side-to-move perspective at the root
};

struct SimulationResult {
    bool terminal = false;
    bool aborted = false;  // budget stopped search before config.depth
    bool exactComplete = true;  // every written top-K (and played) move was exactly re-searched
    int achievedDepth = 0;  // last completed iterative-deepening depth (checking lines may
                            // extend up to 2 plies beyond nominal in search).
                            // Known residual: quiet (non-checking) mate threats deeper
                            // than the achieved depth are priced by eval terms only.
    int bestScoreCp = 0;
    std::vector<RootMoveScore> rootScores;  // sorted best-first, all from achievedDepth
    std::vector<char> scoreExact;  // parallel to rootScores: 1 = exact value, 0 = bound
    std::uint64_t nodes = 0;
};

// Static evaluation from White's perspective in centipawns:
// material + piece-square tables + bishop pair + pawn structure
// (doubled/isolated/passed) + king pawn shield + rook open files.
// NOTE: not terminal-aware — terminal positions (mate/stalemate/draws) are
// scored by search via terminalCheck before eval is ever consulted.
int evaluateBoard(const Board& board);

// Side-to-move perspective evaluation (negamax leaf value).
int evaluateSideToMove(const Board& board);

// Full root search: one searched score per legal root move. If playedMove is
// legal it is always exactly re-scored alongside the written top-K.
SimulationResult simulatePosition(const Board& board, const SimulatorConfig& config,
                                  Move playedMove = Move(Move::NO_MOVE));

struct SimulateFileConfig {
    SimulatorConfig sim;
    std::string inputPath;   // TSV lines: fen \t game_key [\t played_uci [\t ignored...]]
    std::string outputPath;  // importer-ready: fen \t best_uci \t cp:<cp> \t soft \t game_key
    std::string scoresPath;  // optional; fen \t move:cp,... (per-option value lost/earned)
    std::uint64_t limit = 0;  // 0 = all lines
    int threads = 0;          // 0 = hardware concurrency
    int minAchievedDepth = 1;  // rows below this achieved depth are skipped (counted separately)
};

struct SimulateSummary {
    std::uint64_t positionsSeen = 0;
    std::uint64_t positionsWritten = 0;
    std::uint64_t positionsSkipped = 0;  // invalid FEN / terminal: no legal move to label
    std::uint64_t abortedSearches = 0;
    std::uint64_t playedPresent = 0;  // input rows with a played_uci column value
    std::uint64_t playedLegal = 0;    // played_uci parsed as a legal move
    std::uint64_t playedWritten = 0;  // played move present in emitted soft targets
    std::uint64_t positionsBelowMinDepth = 0;
    std::uint64_t positionsBoundSkipped = 0;  // exact phase aborted: bound scores not written
    std::uint64_t totalAchievedDepth = 0;
    std::uint64_t totalNodes = 0;
    std::uint64_t elapsedMs = 0;
    double positionsPerSecond = 0.0;
};

// Batch-labelling driver. Throws std::invalid_argument on bad config and
// std::runtime_error on I/O failures. Input order is preserved in outputs.
SimulateSummary simulatePositionsFile(const SimulateFileConfig& config);

}  // namespace chessgo
