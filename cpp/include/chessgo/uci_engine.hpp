#pragma once

#include <atomic>
#include <cstdint>
#include <iosfwd>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/mcts.hpp"
#include "chessgo/types.hpp"

namespace chessgo::uci {

// Parsed arguments of the UCI "go" command. Defaults mean "not specified".
struct GoParams {
    int nodes = 0;         // 0 = unlimited
    int movetimeMs = -1;   // -1 = not specified
    int wtimeMs = -1;
    int btimeMs = -1;
    int wincMs = 0;
    int bincMs = 0;
    int movestogo = 0;
    bool infinite = false;
};

// What the search worker actually enforces. 0 means "no limit" for either field;
// if both are set, whichever is hit first stops the search.
struct SearchLimits {
    int maxSimulations = 0;
    int timeMs = 0;
};

std::vector<std::string> splitWhitespace(const std::string& line);

// Parses tokens AFTER the "go" keyword (i.e. tokens[0] is the first argument).
// Unknown tokens and malformed numbers are ignored.
GoParams parseGo(const std::vector<std::string>& tokens);

// Converts UCI go parameters into concrete search limits, including a simple
// clock budget when wtime/btime are provided. Bare "go" defaults to 1 second.
SearchLimits limitsFromGo(const GoParams& params, Color sideToMove);

// Non-standard Chessgo UCI extension replies describing the current position
// (set by "position"). "legalmoves:" lists every legal move in UCI coordinate
// form (including promotion suffixes), "fen:" is the exact FEN, and "status:"
// is one of playing/check/checkmate/stalemate/insufficient_material/
// fifty_move_rule/threefold_repetition. These keep legality and game-end
// classification authoritative in C++ for GUIs (see docs/ui.md).
std::string legalMovesLine(const Game& game);
std::string fenLine(const Game& game);
std::string statusLine(const Game& game);

// Minimal UCI front end ("uci", "isready", "ucinewgame", "position", "go",
// "stop", "quit") plus the "legalmoves"/"fen"/"status" GUI extension queries
// described above. Search runs on a worker thread so "stop" and "isready"
// stay responsive. The evaluator is the placeholder MaterialEvaluator until the
// neural inference bridge replaces it in Phase 2.
class UciEngine {
   public:
    static constexpr const char* kName = "Chessgo 0.1.0-dev";
    static constexpr const char* kAuthor = "Chessgo";

    UciEngine(std::istream& in, std::ostream& out);
    UciEngine(std::istream& in, std::ostream& out, const BatchedEvaluator& evaluator, MctsConfig mctsConfig = {},
              int batchSize = 4);
    ~UciEngine();
    UciEngine(const UciEngine&) = delete;
    UciEngine& operator=(const UciEngine&) = delete;

    // Reads commands until "quit" or end of input. Joins any running search.
    void run();

   private:
    void handleLine(const std::vector<std::string>& tokens);
    bool applyPosition(const std::vector<std::string>& tokens);
    void handleGo(const std::vector<std::string>& tokens);
    void handleSetOption(const std::vector<std::string>& tokens);
    void stopSearch();
    void searchWorker(SearchLimits limits);
    void send(const std::string& text);

    std::istream& in_;
    std::ostream& out_;
    std::mutex outMutex_;
    Game game_;
    PositionHistory history_;
    MaterialEvaluator evaluator_;
    MCTS mcts_;
    bool batched_ = false;
    int batchSize_ = 1;
    std::thread searchThread_;
    std::atomic<bool> stopRequested_{false};
    // "Move Overhead" UCI option (ms): subtracted from every time-based
    // search budget so slow-sync GUIs/bot drivers don't flag the engine.
    int moveOverheadMs_ = 0;
    // True only for "go infinite" (no node/time bound). On EOF a bounded search is
    // allowed to finish so batch/smoke drivers can pipe commands without a timed
    // "stop"; an unbounded search is always stopped.
    bool searchUnbounded_ = false;
};

}  // namespace chessgo::uci
