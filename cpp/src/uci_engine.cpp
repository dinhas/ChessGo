#include "chessgo/uci_engine.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace chessgo::uci {

namespace {

bool parseInt(const std::string& text, int& out) {
    if (text.empty()) {
        return false;
    }
    int value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = value;
    return true;
}

}  // namespace

std::vector<std::string> splitWhitespace(const std::string& line) {
    std::vector<std::string> tokens;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) {
            ++i;
        }
        const std::size_t start = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') {
            ++i;
        }
        if (i > start) {
            tokens.emplace_back(line.substr(start, i - start));
        }
    }
    return tokens;
}

GoParams parseGo(const std::vector<std::string>& tokens) {
    GoParams params;
    const auto readNonNegative = [&](std::size_t& index, int& target) {
        if (index + 1 >= tokens.size()) {
            return;
        }
        int value = 0;
        if (parseInt(tokens[index + 1], value) && value >= 0) {
            target = value;
            ++index;
        }
    };

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        if (token == "nodes") {
            readNonNegative(i, params.nodes);
        } else if (token == "movetime") {
            readNonNegative(i, params.movetimeMs);
        } else if (token == "wtime") {
            readNonNegative(i, params.wtimeMs);
        } else if (token == "btime") {
            readNonNegative(i, params.btimeMs);
        } else if (token == "winc") {
            readNonNegative(i, params.wincMs);
        } else if (token == "binc") {
            readNonNegative(i, params.bincMs);
        } else if (token == "movestogo") {
            readNonNegative(i, params.movestogo);
        } else if (token == "infinite") {
            params.infinite = true;
        }
        // "depth", "mate", "ponder", "searchmoves", ... are accepted but ignored
        // in Phase 1 (their arguments are simply skipped as unknown tokens).
    }
    return params;
}

SearchLimits limitsFromGo(const GoParams& params, Color sideToMove) {
    SearchLimits limits;
    bool hasExplicitLimit = false;

    if (params.nodes > 0) {
        limits.maxSimulations = params.nodes;
        hasExplicitLimit = true;
    }

    if (params.movetimeMs >= 0) {
        limits.timeMs = std::max(1, params.movetimeMs);
        hasExplicitLimit = true;
    } else {
        const int remaining = (sideToMove == Color::WHITE) ? params.wtimeMs : params.btimeMs;
        if (remaining >= 0) {
            const int increment = std::max(0, (sideToMove == Color::WHITE) ? params.wincMs : params.bincMs);
            if (remaining <= 1) {
                limits.timeMs = 1;
            } else {
                const int movesToGo = params.movestogo > 0 ? params.movestogo : 30;
                const long long rawBudget = remaining / movesToGo + (static_cast<long long>(increment) * 3) / 4;
                const long long cap = std::max(1, remaining / 2);
                const long long budget = std::clamp(rawBudget, 1LL, cap);
                limits.timeMs = static_cast<int>(budget);
            }
            hasExplicitLimit = true;
        }
    }

    // Bare "go" (no limits and not "infinite") gets a short default search so a
    // GUI that forgets time controls still receives a bestmove promptly.
    if (!hasExplicitLimit && !params.infinite) {
        limits.timeMs = 1000;
    }
    return limits;
}

std::string legalMovesLine(const Game& game) {
    std::string line = "legalmoves:";
    for (const Move move : game.legalMoves()) {
        line += ' ';
        line += Game::moveToUci(move);
    }
    return line;
}

std::string fenLine(const Game& game) {
    return "fen: " + game.fen();
}

std::string statusLine(const Game& game) {
    const TerminalStatus terminal = game.terminalStatus();
    if (terminal.isTerminal) {
        return std::string("status: ") + toString(terminal.reason);
    }
    if (game.board().inCheck()) {
        return "status: check";
    }
    return "status: playing";
}

UciEngine::UciEngine(std::istream& in, std::ostream& out)
    : in_(in), out_(out), game_(), history_(game_.board()), evaluator_(), mcts_(evaluator_), batched_(false),
      batchSize_(1) {}

UciEngine::UciEngine(std::istream& in, std::ostream& out, const BatchedEvaluator& evaluator, MctsConfig mctsConfig,
                     int batchSize)
    : in_(in),
      out_(out),
      game_(),
      history_(game_.board()),
      evaluator_(),
      mcts_(evaluator, mctsConfig),
      batched_(true),
      batchSize_(std::max(1, batchSize)) {}

UciEngine::~UciEngine() {
    stopSearch();
}

void UciEngine::send(const std::string& text) {
    std::lock_guard<std::mutex> lock(outMutex_);
    out_ << text << '\n' << std::flush;
}

void UciEngine::stopSearch() {
    stopRequested_.store(true, std::memory_order_relaxed);
    if (searchThread_.joinable()) {
        searchThread_.join();
    }
    stopRequested_.store(false, std::memory_order_relaxed);
}

bool UciEngine::applyPosition(const std::vector<std::string>& tokens) {
    try {
        Game next;
        PositionHistory nextHistory;
        std::size_t i = 1;
        if (i >= tokens.size()) {
            send("info string error: missing position argument");
            return false;
        }
        if (tokens[i] == "startpos") {
            next = Game();
            ++i;
        } else if (tokens[i] == "fen") {
            ++i;
            std::string fen;
            while (i < tokens.size() && tokens[i] != "moves") {
                if (!fen.empty()) {
                    fen += ' ';
                }
                fen += tokens[i];
                ++i;
            }
            next = Game(fen);
        } else {
            send("info string error: unknown position type");
            return false;
        }
        nextHistory.push(next.board());

        if (i < tokens.size()) {
            if (tokens[i] != "moves") {
                send("info string error: unexpected token after position");
                return false;
            }
            ++i;
            for (; i < tokens.size(); ++i) {
                if (!next.playUci(tokens[i])) {
                    send("info string error: illegal or malformed move '" + tokens[i] + "'");
                    return false;
                }
                nextHistory.push(next.board());
            }
        }

        game_ = std::move(next);
        history_ = nextHistory;
        mcts_.reset(game_.board(), history_);
        return true;
    } catch (const std::exception& error) {
        send(std::string("info string error: ") + error.what());
        return false;
    }
}

void UciEngine::handleSetOption(const std::vector<std::string>& tokens) {
    // Grammar: setoption name <multi-word name...> value <value...>
    // Only "Move Overhead" (spin, ms) is supported; unknown options are
    // ignored, as UCI requires. GUIs such as python-chess validate options
    // client-side against what the "uci" reply advertises, so anything set
    // here must also be advertised there (and vice versa).
    std::size_t nameIndex = tokens.size();
    std::size_t valueIndex = tokens.size();
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "name" && nameIndex == tokens.size()) {
            nameIndex = i;
        } else if (tokens[i] == "value" && nameIndex != tokens.size()) {
            valueIndex = i;
            break;
        }
    }
    if (nameIndex == tokens.size() || valueIndex == tokens.size() || valueIndex + 1 >= tokens.size()) {
        return;
    }
    std::string name;
    for (std::size_t i = nameIndex + 1; i < valueIndex; ++i) {
        if (!name.empty()) {
            name += ' ';
        }
        name += tokens[i];
    }
    // Case-insensitive compare against "Move Overhead".
    std::string lowered = name;
    for (char& c : lowered) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    if (lowered != "move overhead") {
        return;
    }
    int value = 0;
    if (parseInt(tokens[valueIndex + 1], value)) {
        moveOverheadMs_ = std::clamp(value, 0, 10000);
    }
}

void UciEngine::handleGo(const std::vector<std::string>& tokens) {
    // "go" is tokens[0]; parse the arguments after it.
    const std::vector<std::string> args(tokens.begin() + 1, tokens.end());
    const GoParams params = parseGo(args);
    SearchLimits limits = limitsFromGo(params, game_.sideToMove());
    if (limits.timeMs > 0 && moveOverheadMs_ > 0) {
        limits.timeMs = std::max(1, limits.timeMs - moveOverheadMs_);
    }

    if (searchThread_.joinable()) {
        stopSearch();  // protocol violation guard: never keep two searches alive
    }
    stopRequested_.store(false, std::memory_order_relaxed);
    searchUnbounded_ = limits.maxSimulations <= 0 && limits.timeMs <= 0;
    searchThread_ = std::thread(&UciEngine::searchWorker, this, limits);
}

void UciEngine::searchWorker(SearchLimits limits) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto elapsedMs = [&]() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    };

    mcts_.reset(game_.board(), history_);
    if (mcts_.isRootTerminal()) {
        send("bestmove 0000");
        return;
    }

    int simulations = 0;
    while (limits.maxSimulations <= 0 || simulations < limits.maxSimulations) {
        if (stopRequested_.load(std::memory_order_relaxed)) {
            break;
        }
        if (limits.timeMs > 0 && elapsedMs() >= limits.timeMs) {
            break;
        }
        if (batched_ && batchSize_ > 1) {
            const int remaining = (limits.maxSimulations > 0) ? (limits.maxSimulations - simulations) : batchSize_;
            const int stepBatch = std::max(1, std::min(batchSize_, remaining));
            const int before = mcts_.rootVisits();
            mcts_.simulateBatch(stepBatch);
            const int after = mcts_.rootVisits();
            if (after <= before) {
                break;
            }
            simulations = after;
        } else {
            mcts_.simulate();
            ++simulations;
        }
    }

    const Move best = mcts_.bestMove();
    const long long elapsed = elapsedMs();
    const int centipawns = static_cast<int>(std::lround(mcts_.rootValue() * 400.0));
    const std::string bestText = (best == Move(Move::NO_MOVE)) ? "0000" : Game::moveToUci(best);

    send("info depth 1 nodes " + std::to_string(simulations) + " time " + std::to_string(elapsed) + " score cp " +
         std::to_string(centipawns) + " pv " + bestText);
    send("bestmove " + bestText);
}

void UciEngine::handleLine(const std::vector<std::string>& tokens) {
    const std::string& command = tokens[0];

    if (command == "uci") {
        send(std::string("id name ") + kName + "\nid author " + kAuthor +
             "\noption name Move Overhead type spin default 0 min 0 max 10000\nuciok");
    } else if (command == "isready") {
        send("readyok");
    } else if (command == "ucinewgame") {
        stopSearch();
        game_ = Game();
        history_.clear();
        history_.push(game_.board());
        mcts_.reset(game_.board(), history_);
    } else if (command == "position") {
        stopSearch();
        (void)applyPosition(tokens);
    } else if (command == "go") {
        handleGo(tokens);
    } else if (command == "stop") {
        stopRequested_.store(true, std::memory_order_relaxed);
    } else if (command == "legalmoves") {
        // Read-only query over game_, which only the main thread mutates (and
        // only after stopping any search), so this is safe during a search.
        send(legalMovesLine(game_));
    } else if (command == "fen") {
        send(fenLine(game_));
    } else if (command == "status") {
        send(statusLine(game_));
    } else if (command == "setoption") {
        handleSetOption(tokens);
    }
    // "quit" is handled in run(); unknown commands are ignored as UCI requires.
}

void UciEngine::run() {
    std::string line;
    bool quitRequested = false;
    while (std::getline(in_, line)) {
        const std::vector<std::string> tokens = splitWhitespace(line);
        if (tokens.empty()) {
            continue;
        }
        if (tokens[0] == "quit") {
            quitRequested = true;
            break;
        }
        handleLine(tokens);
    }

    if (!quitRequested && searchThread_.joinable() && !searchUnbounded_) {
        // Input closed while a bounded search was running (batch/smoke driver).
        // Let it finish and print bestmove instead of truncating the search.
        searchThread_.join();
    } else {
        stopSearch();
    }
}

}  // namespace chessgo::uci
