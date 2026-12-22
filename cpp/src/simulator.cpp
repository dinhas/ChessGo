#include "chessgo/simulator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace chessgo {
namespace {

constexpr int kMateScore = 100000;
constexpr int kInfScore = 1000000;
constexpr double kClampCp = 1500.0;

// ---------------------------------------------------------------------------
// Evaluation constants
// ---------------------------------------------------------------------------

int pieceMaterial(chess::PieceType type) noexcept {
    if (type == chess::PieceType::PAWN) {
        return 100;
    }
    if (type == chess::PieceType::KNIGHT) {
        return 320;
    }
    if (type == chess::PieceType::BISHOP) {
        return 330;
    }
    if (type == chess::PieceType::ROOK) {
        return 500;
    }
    if (type == chess::PieceType::QUEEN) {
        return 950;
    }
    return 0;
}

// Piece-square tables, White perspective, written rank 8 -> rank 1
// (index = (7 - rank) * 8 + file). Black mirrors the rank.
constexpr std::array<int, 64> kPawnPst = {
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
};
constexpr std::array<int, 64> kKnightPst = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
};
constexpr std::array<int, 64> kBishopPst = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
};
constexpr std::array<int, 64> kRookPst = {
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
};
constexpr std::array<int, 64> kQueenPst = {
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
};
constexpr std::array<int, 64> kKingPst = {
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
};

const std::array<int, 64>& pstFor(chess::PieceType type) noexcept {
    static constexpr std::array<const std::array<int, 64>*, 7> kTables = {
        &kPawnPst, &kKnightPst, &kBishopPst, &kRookPst, &kQueenPst, &kKingPst, &kPawnPst,
    };
    const int index = static_cast<int>(type.internal());
    if (index < 0 || index >= static_cast<int>(kTables.size())) {
        return kPawnPst;
    }
    return *kTables[static_cast<std::size_t>(index)];
}

int pstValue(chess::PieceType type, chess::Square square, Color color) noexcept {
    const int file = static_cast<int>(square.file());
    const int rank = static_cast<int>(square.rank());  // 0 = rank 1
    const int whiteRank = (color == Color::WHITE) ? rank : 7 - rank;
    return pstFor(type)[static_cast<std::size_t>((7 - whiteRank) * 8 + file)];
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

struct Searcher {
    const SimulatorConfig& config;
    std::uint64_t nodes = 0;
    bool aborted = false;
    // Killers/history are per-position scratch, reset by simulatePosition.
    std::array<std::array<Move, 2>, 128> killers{};
    std::array<std::array<std::array<int, 64>, 64>, 2> history{};

    explicit Searcher(const SimulatorConfig& cfg) : config(cfg) {
        for (auto& pair : killers) {
            pair = {Move(Move::NO_MOVE), Move(Move::NO_MOVE)};
        }
    }

    bool overBudget() {
        if (nodes > config.maxNodesPerPosition) {
            aborted = true;
        }
        return aborted;
    }

    void orderMoves(const Board& board, std::vector<Move>& moves, int ply) {
        std::vector<int> scores(moves.size(), 0);
        for (std::size_t i = 0; i < moves.size(); ++i) {
            const Move move = moves[i];
            int score = 0;
            if (board.isCapture(move)) {
                const chess::PieceType victim = board.getCapturing<chess::PieceType>(move);
                const chess::PieceType attacker = board.at<chess::PieceType>(move.from());
                score += 10000 + pieceMaterial(victim) * 10 - pieceMaterial(attacker) / 10;
            }
            if (move.typeOf() == Move::PROMOTION) {
                score += 9000 + pieceMaterial(move.promotionType());
            }
            if (ply >= 0 && ply < static_cast<int>(killers.size())) {
                if (move == killers[static_cast<std::size_t>(ply)][0]) {
                    score += 5000;
                } else if (move == killers[static_cast<std::size_t>(ply)][1]) {
                    score += 4000;
                }
            }
            const int colorIdx = board.sideToMove() == Color::WHITE ? 0 : 1;
            score += history[static_cast<std::size_t>(colorIdx)][move.from().index()][move.to().index()] / 64;
            scores[i] = score;
        }
        std::vector<std::size_t> order(moves.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
        std::vector<Move> sorted;
        sorted.reserve(moves.size());
        for (const std::size_t idx : order) {
            sorted.push_back(moves[idx]);
        }
        moves = std::move(sorted);
    }

    int terminalScore(const TerminalStatus& status, int ply) const {
        if (status.reason == TerminalReason::Checkmate) {
            return -kMateScore + ply;  // prefer faster mates, delay losses
        }
        return 0;
    }

    int qsearch(Board& board, int alpha, int beta, int ply) {
        ++nodes;
        if (overBudget()) {
            return evaluateSideToMove(board);
        }
        std::vector<Move> moves = legalMoves(board);
        const TerminalStatus status = terminalStatus(board, moves);
        if (status.isTerminal) {
            return terminalScore(status, ply);
        }
        const int standPat = evaluateSideToMove(board);
        if (ply >= config.quiescenceMaxPly) {
            return standPat;
        }
        int best = standPat;
        if (best >= beta) {
            return best;
        }
        if (best > alpha) {
            alpha = best;
        }
        orderMoves(board, moves, ply);
        for (const Move move : moves) {
            const bool isPromo = move.typeOf() == Move::PROMOTION;
            if (!board.isCapture(move) && !isPromo) {
                continue;
            }
            board.makeMove<true>(move);
            const int score = -qsearch(board, -beta, -alpha, ply + 1);
            board.unmakeMove(move);
            if (aborted) {
                return best;
            }
            if (score >= beta) {
                return score;
            }
            if (score > best) {
                best = score;
            }
            if (score > alpha) {
                alpha = score;
            }
        }
        return best;
    }

    int negamax(Board& board, int depth, int alpha, int beta, int ply) {
        ++nodes;
        if (overBudget()) {
            return evaluateSideToMove(board);
        }
        if (depth <= 0) {
            return qsearch(board, alpha, beta, ply);
        }
        std::vector<Move> moves = legalMoves(board);
        const TerminalStatus status = terminalStatus(board, moves);
        if (status.isTerminal) {
            return terminalScore(status, ply);
        }
        orderMoves(board, moves, ply);
        int best = -kInfScore;
        const int colorIdx = board.sideToMove() == Color::WHITE ? 0 : 1;
        for (const Move move : moves) {
            board.makeMove<true>(move);
            const int score = -negamax(board, depth - 1, -beta, -alpha, ply + 1);
            board.unmakeMove(move);
            if (aborted) {
                return best == -kInfScore ? evaluateSideToMove(board) : best;
            }
            if (score >= beta) {
                if (!board.isCapture(move) && ply >= 0 && ply < static_cast<int>(killers.size())) {
                    auto& pair = killers[static_cast<std::size_t>(ply)];
                    if (pair[0] != move) {
                        pair[1] = pair[0];
                        pair[0] = move;
                    }
                    int& hist = history[static_cast<std::size_t>(colorIdx)][move.from().index()][move.to().index()];
                    hist += depth * depth;
                    if (hist > 100000) {
                        hist = 100000;
                    }
                }
                return score;
            }
            if (score > best) {
                best = score;
            }
            if (score > alpha) {
                alpha = score;
            }
        }
        return best;
    }
};

std::string simTrimAscii(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return std::string(text);
}

std::vector<std::string> simSplitTabs(std::string_view text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t pos = text.find('\t', start);
        if (pos == std::string_view::npos) {
            parts.push_back(std::string(text.substr(start)));
            break;
        }
        parts.push_back(std::string(text.substr(start, pos - start)));
        start = pos + 1;
    }
    return parts;
}

std::string formatWeight(double weight) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4) << weight;
    return out.str();
}

int clampCp(int scoreCp) {
    return std::clamp(scoreCp, -1500, 1500);
}

}  // namespace

int evaluateBoard(const Board& board) {
    int whiteScore = 0;
    int blackScore = 0;

    std::array<int, 8> whitePawnFiles{};
    std::array<int, 8> blackPawnFiles{};
    std::array<std::uint64_t, 8> whitePawnMask{};
    std::array<std::uint64_t, 8> blackPawnMask{};
    int whiteBishops = 0;
    int blackBishops = 0;
    int whiteKingSq = -1;
    int blackKingSq = -1;
    struct PawnInfo {
        int file = 0;
        int rank = 0;
    };
    std::array<PawnInfo, 8> whitePawns{};
    std::array<PawnInfo, 8> blackPawns{};
    int whitePawnCount = 0;
    int blackPawnCount = 0;
    std::array<int, 8> whiteRooks{};
    std::array<int, 8> blackRooks{};
    int whiteRookCount = 0;
    int blackRookCount = 0;

    for (int square = 0; square < 64; ++square) {
        const chess::Piece piece = board.at(chess::Square(square));
        if (piece == chess::Piece::NONE) {
            continue;
        }
        const chess::PieceType type = piece.type();
        const Color color = piece.color();
        const int value = pieceMaterial(type) + pstValue(type, chess::Square(square), color);
        const int file = square % 8;
        const int rank = square / 8;
        if (color == Color::WHITE) {
            whiteScore += value;
            if (type == chess::PieceType::PAWN) {
                whitePawnFiles[static_cast<std::size_t>(file)]++;
                whitePawnMask[static_cast<std::size_t>(file)] |= (1ULL << square);
                if (whitePawnCount < 8) {
                    whitePawns[static_cast<std::size_t>(whitePawnCount++)] = {file, rank};
                }
            } else if (type == chess::PieceType::BISHOP) {
                ++whiteBishops;
            } else if (type == chess::PieceType::KING) {
                whiteKingSq = square;
            } else if (type == chess::PieceType::ROOK) {
                if (whiteRookCount < 8) {
                    whiteRooks[static_cast<std::size_t>(whiteRookCount++)] = file;
                }
            }
        } else {
            blackScore += value;
            if (type == chess::PieceType::PAWN) {
                blackPawnFiles[static_cast<std::size_t>(file)]++;
                blackPawnMask[static_cast<std::size_t>(file)] |= (1ULL << square);
                if (blackPawnCount < 8) {
                    blackPawns[static_cast<std::size_t>(blackPawnCount++)] = {file, rank};
                }
            } else if (type == chess::PieceType::BISHOP) {
                ++blackBishops;
            } else if (type == chess::PieceType::KING) {
                blackKingSq = square;
            } else if (type == chess::PieceType::ROOK) {
                if (blackRookCount < 8) {
                    blackRooks[static_cast<std::size_t>(blackRookCount++)] = file;
                }
            }
        }
    }

    // Bishop pair.
    if (whiteBishops >= 2) {
        whiteScore += 30;
    }
    if (blackBishops >= 2) {
        blackScore += 30;
    }

    static constexpr std::array<int, 8> kPassedBonus = {0, 0, 5, 10, 20, 35, 60, 0};
    const auto pawnExtras = [&](const std::array<PawnInfo, 8>& pawns, int count, bool isWhite,
                                const std::array<int, 8>& ownFiles,
                                const std::array<std::uint64_t, 8>& enemyPawnMask) {
        int score = 0;
        for (int i = 0; i < count; ++i) {
            const PawnInfo pawn = pawns[static_cast<std::size_t>(i)];
            const std::size_t file = static_cast<std::size_t>(pawn.file);
            if (ownFiles[file] > 1) {
                score -= 12;  // doubled pawn (per extra pawn)
            }
            const bool neighbourFile = (pawn.file > 0 && ownFiles[static_cast<std::size_t>(pawn.file - 1)] > 0) ||
                                       (pawn.file < 7 && ownFiles[static_cast<std::size_t>(pawn.file + 1)] > 0);
            if (!neighbourFile) {
                score -= 10;  // isolated pawn
            }
            // Passed pawn: no enemy pawn ahead on same/adjacent files.
            bool passed = true;
            for (int f = pawn.file - 1; f <= pawn.file + 1 && passed; ++f) {
                if (f < 0 || f > 7) {
                    continue;
                }
                std::uint64_t ahead = 0;
                if (isWhite) {
                    for (int r = pawn.rank + 1; r < 8; ++r) {
                        ahead |= (1ULL << (r * 8 + f));
                    }
                } else {
                    for (int r = pawn.rank - 1; r >= 0; --r) {
                        ahead |= (1ULL << (r * 8 + f));
                    }
                }
                if ((enemyPawnMask[static_cast<std::size_t>(f)] & ahead) != 0) {
                    passed = false;
                }
            }
            if (passed) {
                const int relRank = isWhite ? pawn.rank : 7 - pawn.rank;
                score += kPassedBonus[static_cast<std::size_t>(relRank)];
            }
        }
        return score;
    };
    whiteScore += pawnExtras(whitePawns, whitePawnCount, true, whitePawnFiles, blackPawnMask);
    blackScore += pawnExtras(blackPawns, blackPawnCount, false, blackPawnFiles, whitePawnMask);

    // Rook open / semi-open files.
    const auto rookExtras = [&](const std::array<int, 8>& rooks, int count,
                                const std::array<int, 8>& ownFiles, const std::array<int, 8>& enemyFiles) {
        int score = 0;
        for (int i = 0; i < count; ++i) {
            const std::size_t file = static_cast<std::size_t>(rooks[static_cast<std::size_t>(i)]);
            if (ownFiles[file] == 0) {
                score += 10;
                if (enemyFiles[file] == 0) {
                    score += 5;
                }
            }
        }
        return score;
    };
    whiteScore += rookExtras(whiteRooks, whiteRookCount, whitePawnFiles, blackPawnFiles);
    blackScore += rookExtras(blackRooks, blackRookCount, blackPawnFiles, whitePawnFiles);

    // King pawn shield: friendly pawns directly in front of the king.
    const auto shield = [&](int kingSq, bool isWhite, const std::array<std::uint64_t, 8>& ownMask) {
        if (kingSq < 0) {
            return 0;
        }
        const int file = kingSq % 8;
        const int rank = kingSq / 8;
        const int frontRank = isWhite ? rank + 1 : rank - 1;
        int score = 0;
        if (frontRank >= 0 && frontRank < 8) {
            for (int f = file - 1; f <= file + 1; ++f) {
                if (f >= 0 && f < 8 && (ownMask[static_cast<std::size_t>(f)] & (1ULL << (frontRank * 8 + f))) != 0) {
                    score += 12;
                }
            }
        }
        return score;
    };
    whiteScore += shield(whiteKingSq, true, whitePawnMask);
    blackScore += shield(blackKingSq, false, blackPawnMask);

    return whiteScore - blackScore;
}

int evaluateSideToMove(const Board& board) {
    const int white = evaluateBoard(board);
    return board.sideToMove() == Color::WHITE ? white : -white;
}

SimulationResult simulatePosition(const Board& rootBoard, const SimulatorConfig& config) {
    SimulationResult result;
    Board board = rootBoard;
    Searcher searcher(config);

    std::vector<Move> moves = legalMoves(board);
    const TerminalStatus status = terminalStatus(board, moves);
    if (status.isTerminal) {
        result.terminal = true;
        result.bestScoreCp = (status.reason == TerminalReason::Checkmate) ? -kMateScore : 0;
        result.nodes = searcher.nodes;
        return result;
    }

    searcher.orderMoves(board, moves, 0);

    // Iterative deepening: every root move is scored at the SAME completed
    // depth. If the node budget aborts an iteration midway, that iteration's
    // partial scores are discarded and the previous depth's uniform scores
    // are kept — so no move ever gets a shallower score than another.
    const auto byScoreDesc = [](const RootMoveScore& a, const RootMoveScore& b) {
        if (a.scoreCp != b.scoreCp) {
            return a.scoreCp > b.scoreCp;
        }
        return a.move.move() < b.move.move();
    };
    std::vector<RootMoveScore> completed;
    int achievedDepth = 0;
    for (int target = 1; target <= config.depth; ++target) {
        std::vector<RootMoveScore> current;
        current.reserve(moves.size());
        bool partial = false;
        for (const Move move : moves) {
            board.makeMove<true>(move);
            const int score = -searcher.negamax(board, std::max(0, target - 1), -kInfScore, kInfScore, 1);
            board.unmakeMove(move);
            if (searcher.aborted) {
                partial = true;
                break;
            }
            current.push_back(RootMoveScore{move, score});
        }
        if (partial) {
            break;
        }
        completed = current;
        achievedDepth = target;
        if (target >= config.depth) {
            break;
        }
        // Next iteration searches best-first (better pruning), same budget pool.
        std::sort(completed.begin(), completed.end(), byScoreDesc);
        moves.clear();
        moves.reserve(completed.size());
        for (const RootMoveScore& entry : completed) {
            moves.push_back(entry.move);
        }
    }

    if (completed.empty()) {
        // Budget exhausted even at the first depth: fall back to 1-ply eval
        // scores for every move (still uniform across moves).
        completed.reserve(moves.size());
        for (const Move move : moves) {
            board.makeMove<true>(move);
            const int score = -evaluateSideToMove(board);
            board.unmakeMove(move);
            completed.push_back(RootMoveScore{move, score});
        }
        achievedDepth = 1;
    }

    std::sort(completed.begin(), completed.end(), byScoreDesc);
    result.rootScores = std::move(completed);
    result.bestScoreCp = result.rootScores.empty() ? 0 : result.rootScores.front().scoreCp;
    result.nodes = searcher.nodes;
    result.achievedDepth = achievedDepth;
    result.aborted = achievedDepth < config.depth;
    return result;
}

SimulateSummary simulatePositionsFile(const SimulateFileConfig& config) {
    if (config.inputPath.empty() || config.outputPath.empty()) {
        throw std::invalid_argument("simulatePositionsFile requires --input and --output paths");
    }
    if (config.sim.depth < 1) {
        throw std::invalid_argument("--depth must be >= 1");
    }
    if (config.sim.topK < 1) {
        throw std::invalid_argument("--topk must be >= 1");
    }
    if (!(config.sim.softTempCp > 0.0)) {
        throw std::invalid_argument("--temp-cp must be > 0");
    }

    struct PositionLine {
        std::string fen;
        std::string gameKey;
    };
    std::vector<PositionLine> lines;
    {
        std::ifstream in(config.inputPath);
        if (!in) {
            throw std::runtime_error("cannot open simulator input file: " + config.inputPath);
        }
        std::string raw;
        while (std::getline(in, raw)) {
            const std::string line = simTrimAscii(raw);
            if (line.empty() || line.front() == '#') {
                continue;
            }
            const std::vector<std::string> cols = simSplitTabs(line);
            PositionLine pos;
            pos.fen = simTrimAscii(cols[0]);
            pos.gameKey = cols.size() >= 2 ? simTrimAscii(cols[1]) : std::string{};
            if (pos.fen.empty()) {
                continue;
            }
            lines.push_back(std::move(pos));
            if (config.limit > 0 && lines.size() >= config.limit) {
                break;
            }
        }
    }

    const std::size_t count = lines.size();
    std::vector<std::string> outLines(count);
    std::vector<std::string> scoreLines;
    if (!config.scoresPath.empty()) {
        scoreLines.assign(count, std::string{});
    }
    std::vector<char> written(count, 0);
    std::atomic<std::uint64_t> skipped{0};
    std::atomic<std::uint64_t> abortedCount{0};
    std::atomic<std::uint64_t> depthTotal{0};
    std::atomic<std::uint64_t> nodeTotal{0};
    std::atomic<std::size_t> nextIndex{0};
    std::atomic<std::uint64_t> doneCount{0};

    const auto started = std::chrono::steady_clock::now();
    int threadCount = config.threads;
    if (threadCount <= 0) {
        threadCount = static_cast<int>(std::thread::hardware_concurrency());
        if (threadCount <= 0) {
            threadCount = 1;
        }
    }
    threadCount = std::max(1, threadCount);

    const auto worker = [&]() {
        while (true) {
            const std::size_t idx = nextIndex.fetch_add(1);
            if (idx >= count) {
                break;
            }
            std::string outLine;
            std::string scoreLine;
            bool ok = false;
            try {
                const Board board = boardFromFen(lines[idx].fen);
                const SimulationResult sim = simulatePosition(board, config.sim);
                nodeTotal.fetch_add(sim.nodes, std::memory_order_relaxed);
                depthTotal.fetch_add(static_cast<std::uint64_t>(std::max(0, sim.achievedDepth)),
                                     std::memory_order_relaxed);
                if (sim.aborted) {
                    abortedCount.fetch_add(1, std::memory_order_relaxed);
                }
                if (!sim.terminal && !sim.rootScores.empty()) {
                    std::ostringstream soft;
                    const int topCount = std::min<std::size_t>(
                        static_cast<std::size_t>(config.sim.topK), sim.rootScores.size());
                    for (int i = 0; i < topCount; ++i) {
                        const RootMoveScore& entry = sim.rootScores[static_cast<std::size_t>(i)];
                        const double loss = static_cast<double>(sim.bestScoreCp - entry.scoreCp);
                        const double weight = std::exp(-loss / config.sim.softTempCp);
                        if (i > 0 && weight < 0.01) {
                            continue;
                        }
                        if (i > 0) {
                            soft << ',';
                        }
                        soft << Game::moveToUci(entry.move) << ':' << formatWeight(weight);
                    }
                    std::ostringstream scores;
                    scores << lines[idx].fen;
                    for (const RootMoveScore& entry : sim.rootScores) {
                        scores << '\t' << Game::moveToUci(entry.move) << ':' << entry.scoreCp;
                    }
                    scoreLine = scores.str();
                    outLine = lines[idx].fen + '\t' + Game::moveToUci(sim.rootScores.front().move) +
                              "\tcp:" + std::to_string(clampCp(sim.bestScoreCp)) + '\t' + soft.str() + '\t' +
                              lines[idx].gameKey;
                    ok = true;
                }
            } catch (...) {
                ok = false;
            }
            if (ok) {
                outLines[idx] = std::move(outLine);
                written[idx] = 1;
                if (!scoreLines.empty()) {
                    scoreLines[idx] = std::move(scoreLine);
                }
            } else {
                skipped.fetch_add(1, std::memory_order_relaxed);
            }
            const std::uint64_t done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (done % 10000 == 0) {
                // Progress goes to stderr so stdout stays machine-readable.
                // (Concurrent workers may interleave this rare line.)
                std::fprintf(stderr, "chessgo-sim: %llu/%zu positions\n",
                             static_cast<unsigned long long>(done), count);
            }
        }
    };

    if (threadCount == 1 || count <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(threadCount));
        for (int i = 0; i < threadCount; ++i) {
            pool.emplace_back(worker);
        }
        for (auto& thread : pool) {
            thread.join();
        }
    }

    const auto writeLines = [&](const std::string& path, const std::vector<std::string>& values) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot open simulator output file: " + path);
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (written[i] && !values[i].empty()) {
                out << values[i] << '\n';
            }
        }
        if (!out) {
            throw std::runtime_error("failed while writing simulator output file: " + path);
        }
    };
    writeLines(config.outputPath, outLines);
    if (!config.scoresPath.empty()) {
        writeLines(config.scoresPath, scoreLines);
    }

    SimulateSummary summary;
    summary.positionsSeen = count;
    summary.positionsSkipped = skipped.load();
    summary.abortedSearches = abortedCount.load();
    summary.totalAchievedDepth = depthTotal.load();
    summary.totalNodes = nodeTotal.load();
    std::uint64_t writtenCount = 0;
    for (const char flag : written) {
        if (flag != 0) {
            ++writtenCount;
        }
    }
    summary.positionsWritten = writtenCount;
    summary.elapsedMs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count());
    summary.positionsPerSecond = summary.elapsedMs > 0
                                     ? static_cast<double>(writtenCount) * 1000.0 / static_cast<double>(summary.elapsedMs)
                                     : 0.0;
    return summary;
}

}  // namespace chessgo
