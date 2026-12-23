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
constexpr int kMateBound = kMateScore - 1000;
constexpr int kInfScore = 1000000;
constexpr double kClampCp = 1500.0;

// ---------------------------------------------------------------------------
// Evaluation constants
// ---------------------------------------------------------------------------

constexpr std::array<int, 7> kMaterialTable = {100, 320, 330, 500, 950, 0, 0};

int pieceMaterial(chess::PieceType type) noexcept {
    const int index = static_cast<int>(type.internal());
    if (index < 0 || index >= static_cast<int>(kMaterialTable.size())) {
        return 0;
    }
    return kMaterialTable[static_cast<std::size_t>(index)];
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

constexpr std::array<int, 64> kKingEndgamePst = {
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -40, -30, -20, -20, -30, -40, -50,
};

// Material + piece-square values precomputed per colour and square so the
// hot evaluation loop needs one table lookup per piece instead of a chain of
// branches, material calls and rank/file index arithmetic.
struct EvalValueTables {
    int value[2][6][64]{};  // [0 = White, 1 = Black][piece type 0..5][square]
    int kingEg[2][64]{};
};

constexpr EvalValueTables makeEvalValueTables() noexcept {
    EvalValueTables tables{};
    const std::array<const std::array<int, 64>*, 6> psts = {
        &kPawnPst, &kKnightPst, &kBishopPst, &kRookPst, &kQueenPst, &kKingPst};
    for (int c = 0; c < 2; ++c) {
        const bool isWhite = c == 0;
        for (int type = 0; type < 6; ++type) {
            const std::array<int, 64>& pst = *psts[static_cast<std::size_t>(type)];
            for (int sq = 0; sq < 64; ++sq) {
                const int file = sq & 7;
                const int rank = sq >> 3;
                const int whiteRank = isWhite ? rank : 7 - rank;
                const std::size_t index = static_cast<std::size_t>((7 - whiteRank) * 8 + file);
                tables.value[c][type][sq] = kMaterialTable[static_cast<std::size_t>(type)] + pst[index];
                if (type == 5) {
                    tables.kingEg[c][sq] = kKingEndgamePst[index];
                }
            }
        }
    }
    return tables;
}
constexpr EvalValueTables kEvalTables = makeEvalValueTables();

// Squares strictly between two aligned squares (0 when not on one rank, file
// or diagonal). Used for bitboard pin detection.
constexpr std::array<std::array<std::uint64_t, 64>, 64> makeBetweenTable() noexcept {
    std::array<std::array<std::uint64_t, 64>, 64> table{};
    for (int a = 0; a < 64; ++a) {
        const int af = a & 7;
        const int ar = a >> 3;
        for (int b = 0; b < 64; ++b) {
            const int bf = b & 7;
            const int br = b >> 3;
            const int df = bf - af;
            const int dr = br - ar;
            if (df == 0 && dr == 0) {
                continue;
            }
            const int adf = df < 0 ? -df : df;
            const int adr = dr < 0 ? -dr : dr;
            int stepF = 0;
            int stepR = 0;
            if (df == 0) {
                stepR = dr > 0 ? 1 : -1;
            } else if (dr == 0) {
                stepF = df > 0 ? 1 : -1;
            } else if (adf == adr) {
                stepF = df > 0 ? 1 : -1;
                stepR = dr > 0 ? 1 : -1;
            } else {
                continue;
            }
            std::uint64_t mask = 0;
            int f = af + stepF;
            int r = ar + stepR;
            while (f != bf || r != br) {
                mask |= (1ULL << (r * 8 + f));
                f += stepF;
                r += stepR;
            }
            table[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = mask;
        }
    }
    return table;
}
constexpr std::array<std::array<std::uint64_t, 64>, 64> kBetweenTable = makeBetweenTable();

// King-zone and passed-pawn masks are recomputed many times per eval
// (zone: twice per escape count, twice per defender scan); precompute both.
constexpr std::array<std::uint64_t, 64> makeKingZoneTable() noexcept {
    std::array<std::uint64_t, 64> table{};
    for (int square = 0; square < 64; ++square) {
        const int file = square % 8;
        const int rank = square / 8;
        std::uint64_t mask = 0;
        for (int f = file - 1; f <= file + 1; ++f) {
            for (int r = rank - 1; r <= rank + 1; ++r) {
                if (f >= 0 && f < 8 && r >= 0 && r < 8) {
                    mask |= (1ULL << (r * 8 + f));
                }
            }
        }
        table[static_cast<std::size_t>(square)] = mask;
    }
    return table;
}
constexpr std::array<std::uint64_t, 64> kKingZoneTable = makeKingZoneTable();

std::uint64_t kingZoneMask(int square) noexcept {
    return kKingZoneTable[static_cast<std::size_t>(square)];
}

// Squares ahead of a pawn on its own + adjacent files (passed-pawn test).
// Index 0 = White (ahead = higher ranks), 1 = Black.
constexpr std::array<std::array<std::uint64_t, 64>, 2> makePassedAheadTable() noexcept {
    std::array<std::array<std::uint64_t, 64>, 2> table{};
    for (int colorIdx = 0; colorIdx < 2; ++colorIdx) {
        const bool isWhite = colorIdx == 0;
        for (int square = 0; square < 64; ++square) {
            const int file = square % 8;
            const int rank = square / 8;
            std::uint64_t mask = 0;
            for (int f = file - 1; f <= file + 1; ++f) {
                if (f < 0 || f > 7) {
                    continue;
                }
                if (isWhite) {
                    for (int r = rank + 1; r < 8; ++r) {
                        mask |= (1ULL << (r * 8 + f));
                    }
                } else {
                    for (int r = rank - 1; r >= 0; --r) {
                        mask |= (1ULL << (r * 8 + f));
                    }
                }
            }
            table[static_cast<std::size_t>(colorIdx)][static_cast<std::size_t>(square)] = mask;
        }
    }
    return table;
}
constexpr std::array<std::array<std::uint64_t, 64>, 2> kPassedAheadTable = makePassedAheadTable();

std::uint64_t passedAheadMask(bool isWhite, int square) noexcept {
    return kPassedAheadTable[isWhite ? 0 : 1][static_cast<std::size_t>(square)];
}

// ---------------------------------------------------------------------------
// Transposition table (thread-local, reused across positions; full Zobrist
// key match makes stale entries from other positions harmless)
// ---------------------------------------------------------------------------

enum class TTFlag : std::uint8_t { Exact = 0, LowerBound = 1, UpperBound = 2 };

struct TTEntry {
    std::uint64_t key = 0;
    int score = 0;
    std::int16_t depth = -1;  // -1 = empty
    TTFlag flag = TTFlag::Exact;
    Move best = Move(Move::NO_MOVE);
    std::uint32_t stamp = UINT32_MAX;  // config stamp (quiescence cap); empty entries never match
};

constexpr std::size_t kTTSize = std::size_t{1} << 20;
constexpr std::uint64_t kTTMask = kTTSize - 1;

std::vector<TTEntry>& transpositionTable() {
    thread_local std::vector<TTEntry> table(kTTSize);
    return table;
}

// Direct-mapped static-evaluation cache (thread-local). The raw White-
// perspective score depends only on the Zobrist-keyed board state (pieces,
// side to move, castling rights; halfmove damping is applied after lookup).
struct EvalCacheEntry {
    std::uint64_t key = 0;
    int value = 0;
};
constexpr std::size_t kEvalCacheSize = std::size_t{1} << 16;
constexpr std::uint64_t kEvalCacheMask = kEvalCacheSize - 1;

std::vector<EvalCacheEntry>& evalCache() {
    thread_local std::vector<EvalCacheEntry> cache(kEvalCacheSize);
    return cache;
}

int ttStoreScore(int score, int ply) noexcept {
    if (score > kMateBound) {
        return score + ply;
    }
    if (score < -kMateBound) {
        return score - ply;
    }
    return score;
}

int ttLoadScore(int score, int ply) noexcept {
    if (score > kMateBound) {
        return score - ply;
    }
    if (score < -kMateBound) {
        return score + ply;
    }
    return score;
}

// ---------------------------------------------------------------------------
// Search (allocation-free move lists: Movelist is a stack array)
// ---------------------------------------------------------------------------

using KillerTable = std::array<std::array<Move, 2>, 128>;
using HistoryTable = std::array<std::array<std::array<int, 64>, 64>, 2>;

KillerTable& threadKillers() {
    thread_local KillerTable table = [] {
        KillerTable t{};
        for (auto& pair : t) {
            pair = {Move(Move::NO_MOVE), Move(Move::NO_MOVE)};
        }
        return t;
    }();
    return table;
}

// Ray tables for the evaluator's own slider attack generation. Small (4 KB)
// and branch-cheap, so evaluation does not depend on the library's large
// magic/PEXT attack tables on every leaf.
constexpr std::array<std::array<std::uint64_t, 8>, 64> makeSliderRayTable() noexcept {
    std::array<std::array<std::uint64_t, 8>, 64> table{};
    constexpr int kDirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int sq = 0; sq < 64; ++sq) {
        const int f0 = sq & 7;
        const int r0 = sq >> 3;
        for (int d = 0; d < 8; ++d) {
            std::uint64_t mask = 0;
            for (int step = 1;; ++step) {
                const int f = f0 + kDirs[d][0] * step;
                const int r = r0 + kDirs[d][1] * step;
                if (f < 0 || f > 7 || r < 0 || r > 7) {
                    break;
                }
                mask |= (1ULL << (r * 8 + f));
            }
            table[static_cast<std::size_t>(sq)][static_cast<std::size_t>(d)] = mask;
        }
    }
    return table;
}
constexpr std::array<std::array<std::uint64_t, 8>, 64> kSliderRays = makeSliderRayTable();

inline std::uint64_t rayAttacks(int sq, int d, bool nearestIsLow, std::uint64_t occ) noexcept {
    const std::uint64_t ray = kSliderRays[static_cast<std::size_t>(sq)][static_cast<std::size_t>(d)];
    const std::uint64_t blocker = ray & occ;
    if (blocker == 0) {
        return ray;
    }
    const int blockerSq = nearestIsLow ? static_cast<int>(__builtin_ctzll(blocker))
                                       : 63 - static_cast<int>(__builtin_clzll(blocker));
    return ray ^ kSliderRays[static_cast<std::size_t>(blockerSq)][static_cast<std::size_t>(d)];
}

inline std::uint64_t evalBishopAttacks(int sq, std::uint64_t occ) noexcept {
    return rayAttacks(sq, 4, true, occ) | rayAttacks(sq, 5, false, occ) | rayAttacks(sq, 6, true, occ) |
           rayAttacks(sq, 7, false, occ);
}

inline std::uint64_t evalRookAttacks(int sq, std::uint64_t occ) noexcept {
    return rayAttacks(sq, 0, true, occ) | rayAttacks(sq, 1, false, occ) | rayAttacks(sq, 2, true, occ) |
           rayAttacks(sq, 3, false, occ);
}

bool inCheckFast(const Board& board) noexcept {
    const Color stm = board.sideToMove();
    const std::uint64_t kingBits = board.pieces(chess::PieceType::KING, stm).getBits();
    if (kingBits == 0) {
        return false;
    }
    const int kingSq = static_cast<int>(__builtin_ctzll(kingBits));
    const Color enemy = stm == Color::WHITE ? Color::BLACK : Color::WHITE;
    if ((board.pieces(chess::PieceType::PAWN, enemy).getBits() &
         chess::attacks::pawn(stm, chess::Square(kingSq)).getBits()) != 0) {
        return true;
    }
    if ((board.pieces(chess::PieceType::KNIGHT, enemy).getBits() &
         chess::attacks::knight(chess::Square(kingSq)).getBits()) != 0) {
        return true;
    }
    if ((board.pieces(chess::PieceType::KING, enemy).getBits() &
         chess::attacks::king(chess::Square(kingSq)).getBits()) != 0) {
        return true;
    }
    const std::uint64_t occ = board.occ().getBits();
    const std::uint64_t enemyQueens = board.pieces(chess::PieceType::QUEEN, enemy).getBits();
    if (((board.pieces(chess::PieceType::BISHOP, enemy).getBits() | enemyQueens) &
         evalBishopAttacks(kingSq, occ)) != 0) {
        return true;
    }
    if (((board.pieces(chess::PieceType::ROOK, enemy).getBits() | enemyQueens) &
         evalRookAttacks(kingSq, occ)) != 0) {
        return true;
    }
    return false;
}

HistoryTable& threadHistory() {
    thread_local HistoryTable table{};
    return table;
}

struct Searcher {
    const SimulatorConfig& config;
    std::uint64_t nodes = 0;
    bool aborted = false;
    std::uint64_t maxNodes;
    int currentIterationDepth = 0;  // target depth of the running ID iteration (extension cap)
    std::uint64_t repetitionHits = 0;  // in-path repetition draws taken in this search
    int qsearchFirstPly = -1;  // ply where qsearch should also try quiet checks
    std::uint32_t configStamp = 0;
    KillerTable& killers;
    HistoryTable& history;
    std::array<std::uint64_t, 128> pathKeys{};  // Zobrist keys along current search path

    explicit Searcher(const SimulatorConfig& cfg)
        : config(cfg),
          maxNodes(cfg.maxNodesPerPosition),
          configStamp(static_cast<std::uint32_t>(std::max(0, cfg.quiescenceMaxPly))),
          killers(threadKillers()),
          history(threadHistory()) {}


    bool overBudget() {
        if (nodes > maxNodes) {
            aborted = true;
        }
        return aborted;
    }

    static void genMoves(const Board& board, chess::Movelist& moves) {
        chess::movegen::legalmoves(moves, board);
    }

    // Repetition against the current search path, matching
    // board.isRepetition() (default count = 2, i.e. the position must have
    // occurred twice before within the halfmove window) without rescanning
    // the board's move-history vector at every node.
    bool pathRepetition(std::uint64_t key, int ply, std::uint32_t halfmoveClock) const noexcept {
        if (ply < 2 || ply >= static_cast<int>(pathKeys.size())) {
            return false;
        }
        const int lowerBound = ply - static_cast<int>(halfmoveClock) - 1;
        int count = 0;
        for (int p = ply - 2; p >= 0 && p >= lowerBound; p -= 2) {
            if (pathKeys[static_cast<std::size_t>(p)] == key) {
                if (++count >= 2) {
                    return true;
                }
            }
        }
        return false;
    }

    // Returns true when the position is terminal; score is side-to-move view.
    bool terminalCheck(const Board& board, const chess::Movelist& moves, int ply, int& scoreOut,
                       bool checkRepetition = true) const {
        if (moves.size() == 0) {
            scoreOut = inCheckFast(board) ? (-kMateScore + ply) : 0;
            return true;
        }
        if (board.isHalfMoveDraw() || board.isInsufficientMaterial() ||
            (checkRepetition && pathRepetition(board.hash(), ply, board.halfMoveClock()))) {
            scoreOut = 0;
            return true;
        }
        return false;
    }

    int scoreMoveForOrdering(const Board& board, Move move, int ply, Move ttMove, int colorIdx) const {
        int score = 0;
        const std::uint16_t moveType = move.typeOf();
        const chess::Square from = move.from();
        const chess::Square to = move.to();
        const chess::Piece target = board.at(to);
        const bool isCapture = (target != chess::Piece::NONE && moveType != Move::CASTLING) ||
                               moveType == Move::ENPASSANT;
        if (isCapture) {
            const int victimValue = moveType == Move::ENPASSANT ? 100 : pieceMaterial(target.type());
            const int attackerValue = pieceMaterial(board.at(from).type());
            // Losing captures (e.g. QxP defended) rank below killers so PVS
            // does not burn its full-window first slot on them.
            score += (victimValue >= attackerValue)
                         ? 10000 + victimValue * 10 - attackerValue / 10
                         : 3000 + victimValue - attackerValue / 10;
        }
        if (moveType == Move::PROMOTION) {
            score += 9000 + pieceMaterial(move.promotionType());
        }
        if (move == ttMove) {
            score += 2000000;
        }
        if (ply >= 0 && ply < static_cast<int>(killers.size())) {
            const auto& killerPair = killers[static_cast<std::size_t>(ply)];
            if (move == killerPair[0]) {
                score += 5000;
            } else if (move == killerPair[1]) {
                score += 4000;
            }
        }
        score += history[static_cast<std::size_t>(colorIdx)][from.index()][to.index()] / 64;
        return score;
    }

    // Lazy move ordering: scores are computed once, but the best remaining
    // move is only picked when the search actually reaches it. Beta cutoffs
    // usually fire after the first few moves, so sorting the whole list at
    // every node (the old orderMoves) paid O(n log n) for moves never
    // searched. The picker borrows the caller's movelist (must outlive it).
    struct MovePicker {
        const chess::Movelist* moves = nullptr;
        // keys[i] = score * 256 + (255 - originalIndex) keeps the exact
        // best-first, lowest-original-index-on-tie order of the old used[]
        // scan while only touching the [taken, count) range and avoiding the
        // per-node 1.25 KB zero-initialisation of the old arrays.
        int keys[256];
        std::uint16_t order[256];
        int count = 0;
        int taken = 0;

        [[nodiscard]] bool hasNext() const noexcept { return taken < count; }

        Move next() noexcept {
            int bestIdx = taken;
            int bestKey = keys[taken];
            for (int i = taken + 1; i < count; ++i) {
                if (keys[i] > bestKey) {
                    bestKey = keys[i];
                    bestIdx = i;
                }
            }
            std::swap(keys[bestIdx], keys[taken]);
            std::swap(order[bestIdx], order[taken]);
            const int moveIndex = order[taken];
            ++taken;
            return (*moves)[static_cast<std::size_t>(moveIndex)];
        }
    };

    MovePicker makePicker(const Board& board, const chess::Movelist& moves, int ply, Move ttMove) const {
        MovePicker picker;
        picker.moves = &moves;
        picker.count = std::min<int>(moves.size(), 256);
        const int colorIdx = board.sideToMove() == Color::WHITE ? 0 : 1;
        for (int i = 0; i < picker.count; ++i) {
            const int score =
                scoreMoveForOrdering(board, moves[static_cast<std::size_t>(i)], ply, ttMove, colorIdx);
            picker.keys[i] = (score << 8) + (255 - i);
            picker.order[i] = static_cast<std::uint16_t>(i);
        }
        return picker;
    }

    // Materialising variant (root driver): drains a picker into the list.
    void orderMoves(const Board& board, chess::Movelist& moves, int ply, Move ttMove) const {
        const int count = moves.size();
        if (count <= 1) {
            return;
        }
        MovePicker picker = makePicker(board, moves, ply, ttMove);
        const chess::Movelist original = moves;
        picker.moves = &original;
        Move* out = moves.begin();
        for (int i = 0; i < count; ++i) {
            out[i] = picker.next();
        }
    }

    int qsearch(Board& board, int alpha, int beta, int ply) {
        ++nodes;
        if (overBudget()) {
            return evaluateSideToMove(board);
        }
        const bool inCheck = inCheckFast(board);
        const bool horizonCheckTests = qsearchFirstPly >= 0 && ply <= qsearchFirstPly + 2;
        chess::Movelist moves;
        // When not in check and no pawn is one step from promoting, only
        // captures are ever searched: generate that short list directly
        // instead of generating (and filtering) every legal move. Capture-
        // only generation keeps the same relative order as filtering the
        // full list, so the searched sequence is unchanged.
        bool captureOnly = false;
        if (!inCheck && !horizonCheckTests) {
            const chess::Color stm = board.sideToMove();
            const std::uint64_t promoRankMask = stm == Color::WHITE ? (0xFFULL << 48) : (0xFFULL << 8);
            if ((board.pieces(chess::PieceType::PAWN, stm).getBits() & promoRankMask) == 0) {
                chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(moves, board);
                captureOnly = true;
            } else {
                genMoves(board, moves);
            }
        } else {
            genMoves(board, moves);
        }
        const std::uint64_t key = board.hash();
        int termScore = 0;
        if (captureOnly) {
            if (moves.size() == 0 &&
                !chess::movegen::anylegalmoves<chess::movegen::MoveGenType::QUIET>(board)) {
                return 0;  // stalemate (not in check)
            }
            if (board.isHalfMoveDraw() || board.isInsufficientMaterial() ||
                pathRepetition(key, ply, board.halfMoveClock())) {
                return 0;
            }
        } else if (terminalCheck(board, moves, ply, termScore)) {
            return termScore;
        }
        if (ply >= 0 && ply < static_cast<int>(pathKeys.size())) {
            pathKeys[static_cast<std::size_t>(ply)] = key;
        }
        const int standPat = evaluateSideToMove(board);
        if (ply >= config.quiescenceMaxPly && !inCheck) {
            return standPat;
        }
        if (ply >= config.quiescenceMaxPly + 4) {
            // Hard stop: a side still in check after this many plies is
            // being mated with overwhelming probability — score it as such
            // rather than stand-pat (which would let it "pass").
            return inCheck ? (-kMateScore + ply) : standPat;
        }
        int best = standPat;
        if (!inCheck) {
            if (best >= beta) {
                return best;
            }
            if (best > alpha) {
                alpha = best;
            }
        } else {
            best = -kInfScore;  // in check: no stand-pat, every evasion counts
        }
        // When horizon quiet-check tests are inactive and we are not in
        // check, only captures/promotions are ever searched: build that
        // short list up front instead of ordering (and skipping over) every
        // quiet legal move. In check, or while the horizon-check test below
        // is active, the full list is searched/filtered as before.
        chess::Movelist filtered;
        const chess::Movelist* searchable = &moves;
        if (!inCheck && !horizonCheckTests && !captureOnly) {
            for (int i = 0; i < moves.size(); ++i) {
                const Move candidate = moves[static_cast<std::size_t>(i)];
                if (board.isCapture(candidate) || candidate.typeOf() == Move::PROMOTION) {
                    filtered.add(candidate);
                }
            }
            searchable = &filtered;
        }
        MovePicker picker = makePicker(board, *searchable, ply, Move(Move::NO_MOVE));
        while (picker.hasNext()) {
            const Move move = picker.next();
            bool include = captureOnly ? true : (board.isCapture(move) || move.typeOf() == Move::PROMOTION);
            if (!inCheck && !include && qsearchFirstPly >= 0 && ply <= qsearchFirstPly + 2) {
                // Horizon quiet checks: mating attacks often start with a
                // non-capturing check. Test via make/unmake; charged to the
                // node budget so checking lines cannot do free work.
                ++nodes;
                board.makeMove<true>(move);
                include = inCheckFast(board);
                board.unmakeMove(move);
                if (overBudget()) {
                    return best;
                }
            }
            if (!inCheck && !include) {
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
            // Check extension: searching evasions one extra ply is where
            // forced mates hide just beyond the horizon. Capped by ply so
            // perpetual-check lines cannot extend forever (repetition draws
            // inside the search also terminate them via terminalCheck).
            if (inCheckFast(board) && ply < currentIterationDepth + 2) {
                depth = 1;
            } else {
                qsearchFirstPly = ply;
                return qsearch(board, alpha, beta, ply);
            }
        }

        const std::uint64_t key = board.hash();
        const std::uint64_t repBefore = repetitionHits;
        // In-path repetition = draw (standard engine practice): if this exact
        // position already occurred on the current search path, score 0 before
        // any TT return — hash alone cannot distinguish history-dependent values.
        if (ply >= 4 && ply < static_cast<int>(pathKeys.size())) {
            for (int p = ply - 4; p >= 0; p -= 2) {
                if (pathKeys[static_cast<std::size_t>(p)] == key) {
                    ++repetitionHits;
                    return 0;
                }
            }
        }
        if (ply >= 0 && ply < static_cast<int>(pathKeys.size())) {
            pathKeys[static_cast<std::size_t>(ply)] = key;
        }

        // TT probe BEFORE movegen: entries are only written after
        // terminalCheck passed for the identical Zobrist key (pieces, side,
        // castling and ep file are all in the hash), in-path repetition was
        // already handled above, and VALUE reuse stays gated on stamp +
        // halfmove < 80 (fifty-move damping is not part of the key) - so an
        // exact/bounds hit need not pay full legal movegen. Entries too
        // shallow to cut still contribute their best move for ordering, and
        // non-cutting nodes fall through to the terminal check below as
        // before.
        TTEntry& entry = transpositionTable()[key & kTTMask];
        Move ttMove = Move(Move::NO_MOVE);
        if (entry.key == key && entry.depth >= 0) {
            ttMove = entry.best;
        }
        if (entry.key == key && entry.depth >= 0 && entry.stamp == configStamp &&
            board.halfMoveClock() < 80) {
            if (entry.depth >= depth) {
                const int ttScore = ttLoadScore(entry.score, ply);
                if (entry.flag == TTFlag::Exact) {
                    ++nodes;
                    return ttScore;
                }
                if (entry.flag == TTFlag::LowerBound && ttScore > alpha) {
                    alpha = ttScore;
                } else if (entry.flag == TTFlag::UpperBound && ttScore < beta) {
                    beta = ttScore;
                }
                if (alpha >= beta) {
                    ++nodes;
                    return ttScore;
                }
            }
        }

        chess::Movelist moves;
        genMoves(board, moves);
        int termScore = 0;
        if (terminalCheck(board, moves, ply, termScore, false)) {
            return termScore;
        }

        const bool inCheckNow = inCheckFast(board);

        MovePicker picker = makePicker(board, moves, ply, ttMove);

        const int alphaOrig = alpha;
        int best = -kInfScore;
        Move bestMove = Move(Move::NO_MOVE);
        const int colorIdx = board.sideToMove() == Color::WHITE ? 0 : 1;
        int moveIndex = 0;
        while (picker.hasNext()) {
            const Move move = picker.next();
            const bool isFirst = moveIndex == 0;
            const bool isCapture = board.isCapture(move);
            const bool isPromotion = move.typeOf() == Move::PROMOTION;
            int score = 0;
            board.makeMove<true>(move);
            if (isFirst) {
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1);
            } else {
                // Late-move reduction: quiet moves late in the order (index
                // >= 3) at depth >= 3, neither side giving/taking check, are
                // probed one ply shallower. A reduced probe that fails low
                // is accepted; one that beats alpha is re-verified at full
                // depth (null window, then the usual PVS full window).
                const bool canReduce = depth >= 3 && moveIndex >= 3 && !inCheckNow && !inCheckFast(board) &&
                                       !isCapture && !isPromotion;
                if (canReduce) {
                    score = -negamax(board, std::max(0, depth - 2), -alpha - 1, -alpha, ply + 1);
                    if (!aborted && score > alpha) {
                        score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1);
                    }
                } else {
                    // Principal-variation search: null-window probe first.
                    score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1);
                }
                if (!aborted && score > alpha && score < beta) {
                    score = -negamax(board, depth - 1, -beta, -alpha, ply + 1);
                }
            }
            board.unmakeMove(move);
            ++moveIndex;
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
                {
                    // Never store scores whose subtree depended on an in-path
                    // repetition draw: they are path-conditioned, not true values.
                    TTEntry& slot = transpositionTable()[key & kTTMask];
                    if (repetitionHits == repBefore && board.halfMoveClock() < 80 &&
                        (slot.key != key || slot.stamp != configStamp || depth >= slot.depth)) {
                        slot.key = key;
                        slot.score = ttStoreScore(score, ply);
                        slot.depth = static_cast<std::int16_t>(std::min(depth, 32767));
                        slot.flag = TTFlag::LowerBound;
                        slot.best = move;
                        slot.stamp = configStamp;
                    }
                }
                return score;
            }
            if (score > best) {
                best = score;
                bestMove = move;
            }
            if (score > alpha) {
                alpha = score;
            }
        }

        {
            TTEntry& slot = transpositionTable()[key & kTTMask];
            if (repetitionHits == repBefore && board.halfMoveClock() < 80 &&
                (slot.key != key || slot.stamp != configStamp || depth >= slot.depth)) {
                slot.key = key;
                slot.score = ttStoreScore(best, ply);
                slot.depth = static_cast<std::int16_t>(std::min(depth, 32767));
                slot.flag = (best <= alphaOrig) ? TTFlag::UpperBound : TTFlag::Exact;
                slot.best = bestMove;
                slot.stamp = configStamp;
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
    // %g-style: tiny (but nonzero) weights survive formatting instead of
    // collapsing to 0.0000 and being dropped by the importer.
    std::ostringstream out;
    out << std::setprecision(6) << weight;
    return out.str();
}

int clampCp(int scoreCp) {
    return std::clamp(scoreCp, -1500, 1500);
}

}  // namespace

int evaluateBoard(const Board& board) {
    const std::uint64_t boardKey = board.hash();
    EvalCacheEntry& cacheSlot = evalCache()[static_cast<std::size_t>(boardKey) & kEvalCacheMask];
    const int halfmove = static_cast<int>(board.halfMoveClock());
    if (cacheSlot.key == boardKey) {
        int diff = cacheSlot.value;
        if (halfmove >= 80) {
            const double factor = std::clamp((100 - halfmove) / 20.0, 0.0, 1.0);
            diff = static_cast<int>(std::lround(static_cast<double>(diff) * factor));
        }
        return diff;
    }
    int whiteScore = 0;
    int blackScore = 0;

    const chess::Bitboard occBB = board.occ();
    const std::uint64_t occBits = occBB.getBits();
    const std::uint64_t whiteOcc = board.us(Color::WHITE).getBits();
    const std::uint64_t blackOcc = board.us(Color::BLACK).getBits();
    const bool whiteToMove = board.sideToMove() == Color::WHITE;

    std::uint64_t pieceBits[2][6];
    for (int type = 0; type < 6; ++type) {
        const chess::PieceType pt = static_cast<chess::PieceType>(static_cast<chess::PieceType::underlying>(type));
        const std::uint64_t typeBits = board.pieces(pt).getBits();
        pieceBits[0][type] = typeBits & whiteOcc;
        pieceBits[1][type] = typeBits & blackOcc;
    }

    const int whitePieceCount = __builtin_popcountll(whiteOcc);
    const int blackPieceCount = __builtin_popcountll(blackOcc);
    const int queenCount = __builtin_popcountll(pieceBits[0][4] | pieceBits[1][4]);
    // Tapered king table: interpolate middlegame->endgame by remaining
    // non-pawn material (4200 = full material), avoiding phase cliffs.
    const int phaseMaterial = __builtin_popcountll(pieceBits[0][1] | pieceBits[1][1]) * 320 +
                              __builtin_popcountll(pieceBits[0][2] | pieceBits[1][2]) * 330 +
                              __builtin_popcountll(pieceBits[0][3] | pieceBits[1][3]) * 500 +
                              queenCount * 950;
    const double endgameFactor = std::clamp(1.0 - static_cast<double>(phaseMaterial) / 4200.0, 0.0, 1.0);

    const int whiteBishops = __builtin_popcountll(pieceBits[0][2]);
    const int blackBishops = __builtin_popcountll(pieceBits[1][2]);
    const bool whiteHasQueen = pieceBits[0][4] != 0;
    const bool blackHasQueen = pieceBits[1][4] != 0;
    const int whiteKingSq = pieceBits[0][5] != 0 ? static_cast<int>(__builtin_ctzll(pieceBits[0][5])) : -1;
    const int blackKingSq = pieceBits[1][5] != 0 ? static_cast<int>(__builtin_ctzll(pieceBits[1][5])) : -1;

    std::array<int, 8> whitePawnFiles{};
    std::array<int, 8> blackPawnFiles{};
    std::array<std::uint64_t, 8> whitePawnMask{};
    std::array<std::uint64_t, 8> blackPawnMask{};
    struct PawnInfo {
        int file;
        int rank;
        int square;
    };
    std::array<PawnInfo, 8> whitePawns;
    std::array<PawnInfo, 8> blackPawns;
    int whitePawnCount = 0;
    int blackPawnCount = 0;
    std::array<int, 10> whiteRooks;
    std::array<int, 10> blackRooks;
    int whiteRookCount = 0;
    int blackRookCount = 0;

    // King-zone pressure (middlegame only) + hanging-piece caution (all
    // phases): pieces attacking the enemy king earn pressure credit, but a
    // piece that is en prise (attacked and undefended — e.g. a queen lunging
    // at the king while a bishop covers her square) is penalised at SEE-lite
    // exchange value even when the capture beyond the horizon. Counterplay
    // is priced in, not just attack.
    const std::uint64_t whiteTargetZone = blackKingSq >= 0 ? kingZoneMask(blackKingSq) : 0ULL;
    const std::uint64_t blackTargetZone = whiteKingSq >= 0 ? kingZoneMask(whiteKingSq) : 0ULL;
    std::uint64_t whiteAttackMask = 0;
    std::uint64_t blackAttackMask = 0;
    int whiteZoneWeighted = 0;
    int blackZoneWeighted = 0;
    struct PieceAttackInfo {
        std::uint8_t square;
        std::uint8_t type;
        std::uint64_t attacks;
    };
    std::array<PieceAttackInfo, 32> sidePieces[2];
    int sidePieceCount[2] = {0, 0};
    struct PieceInfo {
        std::uint8_t square;
        int value;
        std::uint8_t side;  // 0 = White, 1 = Black
    };
    std::array<PieceInfo, 32> hangingCandidates;
    int hangingCount = 0;
    // Absolute pins: a pinned piece only attacks/defends along its pin ray.
    std::uint64_t pinnedSquares = 0;
    std::uint64_t pinMaskBySquare[64];
    const auto collectPins = [&](int kingSq, int kingSide) {
        if (kingSq < 0) {
            return;
        }
        const int enemySide = 1 - kingSide;
        const std::uint64_t ownOcc = kingSide == 0 ? whiteOcc : blackOcc;
        const std::uint64_t enemyBishops = pieceBits[enemySide][2];
        const std::uint64_t enemyRooks = pieceBits[enemySide][3];
        const std::uint64_t enemyQueens = pieceBits[enemySide][4];
        const std::uint64_t diagMask = enemyBishops | enemyQueens;
        const std::uint64_t orthMask = enemyRooks | enemyQueens;
        std::uint64_t sliders = diagMask | orthMask;
        const int kf = kingSq & 7;
        const int kr = kingSq >> 3;
        while (sliders != 0) {
            const int sq = static_cast<int>(__builtin_ctzll(sliders));
            sliders &= sliders - 1;
            const int df = (sq & 7) - kf;
            const int dr = (sq >> 3) - kr;
            const int adf = df < 0 ? -df : df;
            const int adr = dr < 0 ? -dr : dr;
            bool diagonal;
            if (df == 0) {
                if (dr == 0) {
                    continue;
                }
                diagonal = false;
            } else if (dr == 0) {
                diagonal = false;
            } else if (adf == adr) {
                diagonal = true;
            } else {
                continue;
            }
            const std::uint64_t sqBit = 1ULL << sq;
            if (diagonal ? ((diagMask & sqBit) == 0) : ((orthMask & sqBit) == 0)) {
                continue;
            }
            const std::uint64_t between =
                kBetweenTable[static_cast<std::size_t>(kingSq)][static_cast<std::size_t>(sq)];
            if (between == 0) {
                continue;
            }
            const std::uint64_t blockers = between & occBits;
            if (blockers == 0 || (blockers & (blockers - 1)) != 0 || (blockers & ownOcc) == 0) {
                continue;
            }
            const int pinnedSq = static_cast<int>(__builtin_ctzll(blockers));
            pinMaskBySquare[pinnedSq] = between | sqBit;
            pinnedSquares |= 1ULL << pinnedSq;
        }
    };
    collectPins(whiteKingSq, 0);
    collectPins(blackKingSq, 1);
    std::uint64_t attackByType[2][5] = {};
    std::uint64_t whitePressurers = 0;
    std::uint64_t blackPressurers = 0;

    // Single pass over all pieces: material/PST score, pawn/rook structure
    // data and attack maps are all gathered together (one iteration pass
    // instead of separate scoring and attack passes).
    const auto processPieces = [&](int side, auto typeTag) {
        constexpr int Type = decltype(typeTag)::value;
        constexpr int Weight = (Type == 0) ? 1 : (Type == 1) ? 2 : (Type == 2) ? 2 : (Type == 3) ? 3 : (Type == 4) ? 4 : 0;
        const bool isWhite = side == 0;
        const Color color = isWhite ? Color::WHITE : Color::BLACK;
        int& score = isWhite ? whiteScore : blackScore;
        std::uint64_t bb = pieceBits[side][Type];
        while (bb != 0) {
            const int sq = static_cast<int>(__builtin_ctzll(bb));
            bb &= bb - 1;
            const std::uint64_t sqBit = 1ULL << sq;
            if constexpr (Type == 5) {
                const int mid = kEvalTables.value[side][5][sq];
                const int eg = kEvalTables.kingEg[side][sq];
                score += static_cast<int>(std::lround(static_cast<double>(mid) +
                                                       static_cast<double>(eg - mid) * endgameFactor));
            } else {
                score += kEvalTables.value[side][Type][sq];
            }
            if constexpr (Type == 0) {
                const int file = sq & 7;
                const int rank = sq >> 3;
                if (isWhite) {
                    whitePawnFiles[static_cast<std::size_t>(file)]++;
                    whitePawnMask[static_cast<std::size_t>(file)] |= sqBit;
                    if (whitePawnCount < 8) {
                        whitePawns[static_cast<std::size_t>(whitePawnCount++)] = {file, rank, sq};
                    }
                } else {
                    blackPawnFiles[static_cast<std::size_t>(file)]++;
                    blackPawnMask[static_cast<std::size_t>(file)] |= sqBit;
                    if (blackPawnCount < 8) {
                        blackPawns[static_cast<std::size_t>(blackPawnCount++)] = {file, rank, sq};
                    }
                }
            } else if constexpr (Type == 3) {
                if (isWhite) {
                    if (whiteRookCount < 10) {
                        whiteRooks[static_cast<std::size_t>(whiteRookCount++)] = sq & 7;
                    }
                } else if (blackRookCount < 10) {
                    blackRooks[static_cast<std::size_t>(blackRookCount++)] = sq & 7;
                }
            }

            std::uint64_t attacks;
            if constexpr (Type == 0) {
                attacks = chess::attacks::pawn(color, chess::Square(sq)).getBits();
            } else if constexpr (Type == 1) {
                attacks = chess::attacks::knight(chess::Square(sq)).getBits();
            } else if constexpr (Type == 2) {
                attacks = evalBishopAttacks(sq, occBits);
            } else if constexpr (Type == 3) {
                attacks = evalRookAttacks(sq, occBits);
            } else if constexpr (Type == 4) {
                attacks = evalBishopAttacks(sq, occBits) | evalRookAttacks(sq, occBits);
            } else {
                attacks = chess::attacks::king(chess::Square(sq)).getBits();
            }
            if ((pinnedSquares & sqBit) != 0) {
                attacks &= pinMaskBySquare[sq];
            }
            if (isWhite) {
                whiteAttackMask |= attacks;
                if ((attacks & whiteTargetZone) != 0) {
                    whiteZoneWeighted += Weight;
                    if ((sqBit & whiteTargetZone) != 0) {
                        whitePressurers |= sqBit;
                    }
                }
            } else {
                blackAttackMask |= attacks;
                if ((attacks & blackTargetZone) != 0) {
                    blackZoneWeighted += Weight;
                    if ((sqBit & blackTargetZone) != 0) {
                        blackPressurers |= sqBit;
                    }
                }
            }
            if constexpr (Type < 5) {
                attackByType[side][Type] |= attacks;
            }
            if constexpr (Type != 5) {
                if (sidePieceCount[side] < 32) {
                    sidePieces[side][static_cast<std::size_t>(sidePieceCount[side]++)] = {
                        static_cast<std::uint8_t>(sq), static_cast<std::uint8_t>(Type), attacks};
                }
            }
            if constexpr (Type != 0 && Type != 5) {
                if (hangingCount < 32) {
                    hangingCandidates[static_cast<std::size_t>(hangingCount++)] = {
                        static_cast<std::uint8_t>(sq), kMaterialTable[static_cast<std::size_t>(Type)],
                        static_cast<std::uint8_t>(side)};
                }
            }
        }
    };
    const std::integral_constant<int, 0> tag0{};
    const std::integral_constant<int, 1> tag1{};
    const std::integral_constant<int, 2> tag2{};
    const std::integral_constant<int, 3> tag3{};
    const std::integral_constant<int, 4> tag4{};
    const std::integral_constant<int, 5> tag5{};
    for (int side = 0; side < 2; ++side) {
        processPieces(side, tag0);
        processPieces(side, tag1);
        processPieces(side, tag2);
        processPieces(side, tag3);
        processPieces(side, tag4);
        processPieces(side, tag5);
    }

    if (whiteBishops >= 2) {
        whiteScore += 30;
    }
    if (blackBishops >= 2) {
        blackScore += 30;
    }

    static constexpr std::array<int, 8> kPassedBonus = {0, 0, 5, 10, 20, 35, 60, 0};
    const auto pawnExtras = [&](const std::array<PawnInfo, 8>& pawns, int count, bool isWhite,
                                const std::array<int, 8>& ownFiles, std::uint64_t enemyPawns,
                                int enemyKingSq) {
        int score = 0;
        for (int i = 0; i < count; ++i) {
            const PawnInfo pawn = pawns[static_cast<std::size_t>(i)];
            const std::size_t file = static_cast<std::size_t>(pawn.file);
            if (ownFiles[file] > 1) {
                score -= 12;
            }
            const bool neighbourFile = (pawn.file > 0 && ownFiles[static_cast<std::size_t>(pawn.file - 1)] > 0) ||
                                       (pawn.file < 7 && ownFiles[static_cast<std::size_t>(pawn.file + 1)] > 0);
            if (!neighbourFile) {
                score -= 10;
            }
            const std::uint64_t aheadMask = passedAheadMask(isWhite, pawn.square);
            const bool passed = (enemyPawns & aheadMask) == 0;
            if (passed) {
                const int relRank = isWhite ? pawn.rank : 7 - pawn.rank;
                score += kPassedBonus[static_cast<std::size_t>(relRank)];
                if (relRank >= 4 && enemyKingSq >= 0) {
                    // Promotion race: passer queens before the enemy king can
                    // reach the promotion square (5th/6th/7th-rank passers).
                    // Own piece on the promotion square blocks the race; on a
                    // distance tie the side to move queens first.
                    const int promoRank = isWhite ? 7 : 0;
                    const int promoSq = promoRank * 8 + pawn.file;
                    const bool blocked = ((occBits >> promoSq) & 1ULL) != 0;
                    const int pawnMoves = isWhite ? (7 - pawn.rank) : pawn.rank;
                    const int kingDist = std::max(std::abs(pawn.file - (enemyKingSq % 8)),
                                                  std::abs(promoRank - (enemyKingSq / 8)));
                    const bool pawnToMove = whiteToMove == isWhite;
                    if (!blocked && (pawnMoves < kingDist || (pawnMoves == kingDist && pawnToMove))) {
                        score += (relRank == 6 ? 60 : (relRank == 5 ? 35 : 20));
                    }
                }
            }
        }
        return score;
    };
    whiteScore += pawnExtras(whitePawns, whitePawnCount, true, whitePawnFiles, pieceBits[1][0], blackKingSq);
    blackScore += pawnExtras(blackPawns, blackPawnCount, false, blackPawnFiles, pieceBits[0][0], whiteKingSq);

    const auto rookExtras = [&](const std::array<int, 10>& rooks, int count,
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

    // Castling rights have intrinsic value (king safety + rook activation);
    // without a term, forfeiting them for a pawn is mispriced at the horizon.
    {
        const auto rights = board.castlingRights();
        using CastleSide = chess::Board::CastlingRights::Side;
        if (rights.has(Color::WHITE, CastleSide::KING_SIDE)) {
            whiteScore += 25;
        }
        if (rights.has(Color::WHITE, CastleSide::QUEEN_SIDE)) {
            whiteScore += 25;
        }
        if (rights.has(Color::BLACK, CastleSide::KING_SIDE)) {
            blackScore += 25;
        }
        if (rights.has(Color::BLACK, CastleSide::QUEEN_SIDE)) {
            blackScore += 25;
        }
    }

    const auto shield = [&](int kingSq, bool isWhite, const std::array<std::uint64_t, 8>& ownMask) {
        if (kingSq < 0) {
            return 0;
        }
        const int file = kingSq % 8;
        const int rank = kingSq / 8;
        // Shield only counts for a king still on its back rank; an advanced
        // king gains nothing from a pawn directly ahead.
        if ((isWhite && rank != 0) || (!isWhite && rank != 7)) {
            return 0;
        }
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

    const auto zoneCredit = [](int weighted) {
        int credit = std::min(120, weighted * 4);
        if (weighted >= 8) {
            credit += 40;
        } else if (weighted >= 5) {
            credit += 15;
        }
        return std::min(180, credit);
    };
    if (queenCount > 0) {
        whiteScore += zoneCredit(whiteZoneWeighted);
        blackScore += zoneCredit(blackZoneWeighted);
    }
    // Stalemate proximity vs a bare king: few escapes left is worth credit
    // to the attacker — but only while escapes remain (0 = stalemate, a
    // terminal draw the search scores 0 before eval ever sees it).
    // King escape squares, computed once per side and shared by the
    // stalemate-proximity and mate-threat terms below. Escapes: empty
    // squares not attacked, plus attacker-occupied squares that are not
    // defended (legal king captures).
    const auto escapeCount = [&](int kingSq, std::uint64_t attackerMask, std::uint64_t attackerOccMask) {
        if (kingSq < 0) {
            return 9;
        }
        const std::uint64_t zone = kingZoneMask(kingSq);
        const std::uint64_t escapes = (zone & ~occBits & ~attackerMask) | (zone & attackerOccMask & ~attackerMask);
        return __builtin_popcountll(escapes);
    };
    const int blackEscapes = escapeCount(blackKingSq, whiteAttackMask, whiteOcc);
    const int whiteEscapes = escapeCount(whiteKingSq, blackAttackMask, blackOcc);
    // Stalemate proximity vs a bare king (the only case where stalemate
    // can occur next move); mate threat below is excluded there so the
    // same trapped-king feature is never credited twice.
    const auto stalemateCredit = [&](int escapes) {
        return escapes == 0 ? 60 : (escapes == 1 ? 35 : (escapes == 2 ? 15 : 0));
    };
    if (blackPieceCount == 1) {
        whiteScore += stalemateCredit(blackEscapes);
    }
    if (whitePieceCount == 1) {
        blackScore += stalemateCredit(whiteEscapes);
    }
    // Capable defenders: defender pieces that can actually sustain the
    // defense — they attack an enemy pressurer square inside the zone
    // (capture/interpose is possible), or occupy a zone square (blocking
    // an escape line). Zone-touching attacks on empty irrelevant squares
    // do not count.
    const auto capableDefenders = [&](int kingSq, int defenderSide, std::uint64_t pressurerSquares) {
        if (kingSq < 0) {
            return 0;
        }
        const std::uint64_t zone = kingZoneMask(kingSq);
        const bool defenderIsWhite = defenderSide == 0;
        int piecesCount = 0;
        const int count = sidePieceCount[defenderSide];
        for (int j = 0; j < count; ++j) {
            const PieceAttackInfo& ap = sidePieces[defenderSide][static_cast<std::size_t>(j)];
            if (ap.square == kingSq) {
                continue;
            }
            const bool attacksPressurer = (ap.attacks & pressurerSquares) != 0;
            const bool sitsInZone = ((1ULL << ap.square) & zone) != 0;
            // Pawn push defense: a pawn that can LEGALLY push into the zone
            // (empty target, not pinned off the push direction; double-push
            // from the starting rank with a clear intermediate also counts).
            bool pawnPushIntoZone = false;
            if (ap.type == 0) {
                const int dir = defenderIsWhite ? 1 : -1;
                const int file = ap.square & 7;
                const int rank = ap.square >> 3;
                const int oneRank = rank + dir;
                const std::uint64_t pinMask =
                    ((pinnedSquares >> ap.square) & 1ULL) != 0 ? pinMaskBySquare[ap.square] : 0;
                const auto pushLegal = [&](int targetRank) {
                    const int targetSq = targetRank * 8 + file;
                    if (((occBits >> targetSq) & 1ULL) != 0) {
                        return false;
                    }
                    if (pinMask != 0 && ((pinMask >> targetSq) & 1ULL) == 0) {
                        return false;  // pinned pawn may only move along the pin ray
                    }
                    return ((1ULL << targetSq) & zone) != 0;
                };
                if (oneRank >= 0 && oneRank < 8 && pushLegal(oneRank)) {
                    pawnPushIntoZone = true;
                } else if (oneRank >= 0 && oneRank < 8) {
                    const int startRank = defenderIsWhite ? 1 : 6;
                    const int twoRank = rank + 2 * dir;
                    if (rank == startRank && twoRank >= 0 && twoRank < 8 &&
                        ((occBits >> (oneRank * 8 + file)) & 1ULL) == 0 && pushLegal(twoRank)) {
                        pawnPushIntoZone = true;
                    }
                }
            }
            if (attacksPressurer || sitsInZone || pawnPushIntoZone) {
                ++piecesCount;
            }
        }
        return piecesCount;
    };
    // Mate-threat proximity: enemy king with zero/one escape squares under
    // heavy zone pressure is typically mated within a move or two even
    // when the mating move itself is quiet (non-checking primer beyond
    // the horizon). Credit it decisively so such primers are not scored
    // as blunders next to a material grab. The credit tapers with queen
    // presence (no hard gate: capturing the last queen must not flip a
    // 500cp term), scales down with capable defenders (a defender who
    // can interpose/capture the pressurer sustains the defense), and is
    // excluded vs a bare king (stalemate term above owns that case).
    // Scaling is computed in permille to stay monotonic at boundaries.
    // Terminal stalemate/mate positions never reach eval — search scores
    // them before this.
    const auto mateThreatCredit = [&](int escapes, int weighted, int enemyPieceCount, bool attackerHasQueen,
                                      int capableDefendersCount) {
        if (enemyPieceCount == 1) {
            return 0;
        }
        int base = 0;
        if (escapes == 0 && weighted >= 6) {
            base = 500;
        } else if (escapes == 1 && weighted >= 8) {
            base = 250;
        }
        if (base == 0) {
            return 0;
        }
        int permille = 1000;
        if (!attackerHasQueen) {
            permille /= 2;
        }
        if (capableDefendersCount >= 4) {
            permille /= 2;
        } else if (capableDefendersCount >= 2) {
            permille = permille * 3 / 4;
        }
        return base * permille / 1000;
    };
    // Only compute capable defenders when a mate-threat credit could
    // actually be awarded (otherwise the count is unused).
    const bool needBlackDefenders =
        blackPieceCount != 1 &&
        ((blackEscapes == 0 && whiteZoneWeighted >= 6) || (blackEscapes == 1 && whiteZoneWeighted >= 8));
    const bool needWhiteDefenders =
        whitePieceCount != 1 &&
        ((whiteEscapes == 0 && blackZoneWeighted >= 6) || (whiteEscapes == 1 && blackZoneWeighted >= 8));
    const int blackCapable = needBlackDefenders ? capableDefenders(blackKingSq, 1, whitePressurers) : 0;
    const int whiteCapable = needWhiteDefenders ? capableDefenders(whiteKingSq, 0, blackPressurers) : 0;
    whiteScore += mateThreatCredit(blackEscapes, whiteZoneWeighted, blackPieceCount, whiteHasQueen, blackCapable);
    blackScore += mateThreatCredit(whiteEscapes, blackZoneWeighted, whitePieceCount, blackHasQueen, whiteCapable);
    for (int i = 0; i < hangingCount; ++i) {
        const PieceInfo& info = hangingCandidates[static_cast<std::size_t>(i)];
        const bool isWhite = info.side == 0;
        const std::uint64_t enemyMask = isWhite ? blackAttackMask : whiteAttackMask;
        const std::uint64_t ownMask = isWhite ? whiteAttackMask : blackAttackMask;
        const std::uint64_t sqBit = 1ULL << info.square;
        if ((enemyMask & sqBit) == 0) {
            continue;
        }
        const bool defended = (ownMask & sqBit) != 0;
        int cheapestAttacker = 100000;
        const int enemySide = 1 - static_cast<int>(info.side);
        for (int t = 0; t < 5; ++t) {
            if ((attackByType[enemySide][t] & sqBit) != 0) {
                cheapestAttacker = kMaterialTable[static_cast<std::size_t>(t)];
                break;
            }
        }
        // SEE-lite (1-ply exchange): undefended pieces lose full value;
        // defended pieces lose value minus the cheapest attacker's value
        // (the recapture). Attack masks are pin-filtered (see computePins).
        const int penalty = defended ? std::max(0, info.value - cheapestAttacker) : info.value;
        if (isWhite) {
            whiteScore -= penalty;
        } else {
            blackScore -= penalty;
        }
    }

    int diff = whiteScore - blackScore;
    cacheSlot.key = boardKey;
    cacheSlot.value = diff;
    // Fifty-move proximity: as the halfmove clock approaches 100, material
    // advantages become drawish — damp the whole evaluation toward 0.
    if (halfmove >= 80) {
        const double factor = std::clamp((100 - halfmove) / 20.0, 0.0, 1.0);
        diff = static_cast<int>(std::lround(static_cast<double>(diff) * factor));
    }
    return diff;
}



int evaluateSideToMove(const Board& board) {
    const int white = evaluateBoard(board);
    return board.sideToMove() == Color::WHITE ? white : -white;
}

SimulationResult simulatePosition(const Board& rootBoard, const SimulatorConfig& config, Move playedMove) {
    SimulationResult result;
    Board board = rootBoard;
    Searcher searcher(config);
    // Age the persistent history once per position so stale entries from old
    // positions cannot dominate ordering forever (halving keeps recent signal).
    {
        HistoryTable& hist = threadHistory();
        for (auto& byColor : hist) {
            for (auto& row : byColor) {
                for (int& value : row) {
                    value /= 2;
                }
            }
        }
    }

    chess::Movelist rootMoves;
    Searcher::genMoves(board, rootMoves);
    int termScore = 0;
    if (searcher.terminalCheck(board, rootMoves, 0, termScore)) {
        result.terminal = true;
        result.exactComplete = false;  // vacuous: no moves to be exact about
        result.bestScoreCp = termScore;
        result.nodes = searcher.nodes;
        return result;
    }

    std::vector<Move> moves(rootMoves.begin(), rootMoves.end());
    searcher.orderMoves(board, rootMoves, 0, Move(Move::NO_MOVE));
    moves.assign(rootMoves.begin(), rootMoves.end());
    searcher.pathKeys[0] = board.hash();

    // Iterative deepening with root PVS + aspiration window for contenders.
    // Every root move's score comes from the last COMPLETED depth: if the
    // node budget aborts an iteration midway, its partial scores are dropped.
    const auto byScoreDesc = [](const RootMoveScore& a, const RootMoveScore& b) {
        if (a.scoreCp != b.scoreCp) {
            return a.scoreCp > b.scoreCp;
        }
        return a.move.move() < b.move.move();
    };
    std::vector<RootMoveScore> completed;
    int achievedDepth = 0;
    std::uint64_t iterStartNodes = searcher.nodes;
    for (int target = 1; target <= config.depth; ++target) {
        if (target > 1) {
            // Don't start an iteration likely to abort (its work is discarded):
            // estimate from last iteration cost growth x8, and reserve headroom
            // for the exact top-K re-scoring phase below.
            const std::uint64_t lastIterCost = searcher.nodes - iterStartNodes;
            if (searcher.nodes + lastIterCost * 8 > searcher.maxNodes) {
                break;
            }
        }
        iterStartNodes = searcher.nodes;
        searcher.currentIterationDepth = target;
        std::vector<RootMoveScore> current;
        current.reserve(moves.size());
        bool partial = false;
        int alphaRoot = -kInfScore;
        for (std::size_t i = 0; i < moves.size(); ++i) {
            const Move move = moves[i];
            int score = 0;
            board.makeMove<true>(move);
            if (i == 0) {
                score = -searcher.negamax(board, std::max(0, target - 1), -kInfScore, kInfScore, 1);
            } else {
                // Null-window probe: can this move beat the current best?
                score = -searcher.negamax(board, std::max(0, target - 1), -alphaRoot - 1, -alphaRoot, 1);
                if (!searcher.aborted && score > alphaRoot) {
                    // New best: exact re-search with an open window.
                    score = -searcher.negamax(board, std::max(0, target - 1), -kInfScore, -alphaRoot, 1);
                } else if (!searcher.aborted && score > alphaRoot - 250) {
                    // Close contender: aspiration window gives an exact score
                    // when the true value is within 250cp below the best;
                    // worse moves keep a bound <= alpha-250 (soft weight ~0).
                    const int s = -searcher.negamax(board, std::max(0, target - 1), -alphaRoot,
                                                    -alphaRoot + 250, 1);
                    score = s;
                }
            }
            board.unmakeMove(move);
            if (searcher.aborted) {
                partial = true;
                break;
            }
            current.push_back(RootMoveScore{move, score});
            if (score > alphaRoot) {
                alphaRoot = score;
            }
        }
        if (partial) {
            break;
        }
        completed = current;
        achievedDepth = target;
        std::sort(completed.begin(), completed.end(), byScoreDesc);
        moves.clear();
        moves.reserve(completed.size());
        for (const RootMoveScore& entry : completed) {
            moves.push_back(entry.move);
        }
    }

    std::vector<char> exactFlags;
    bool exactComplete = false;
    if (completed.empty()) {
        // Even depth 1 aborted: static-eval fallback, honestly reported as
        // achievedDepth 0 (not a searched depth). Terminal results after the
        // root move (mate/stalemate/draws) are scored exactly, never via eval:
        // a stalemating move must score draw 0, not a material/mate-threat credit.
        completed.reserve(moves.size());
        for (const Move move : moves) {
            board.makeMove<true>(move);
            chess::Movelist afterMoves;
            Searcher::genMoves(board, afterMoves);
            int termScore = 0;
            int score = 0;
            char exact = 0;
            if (searcher.terminalCheck(board, afterMoves, 1, termScore)) {
                score = -termScore;
                exact = 1;  // terminal values are exact, not bounds
            } else {
                score = -evaluateSideToMove(board);
            }
            board.unmakeMove(move);
            completed.push_back(RootMoveScore{move, score});
            exactFlags.push_back(exact);
        }
        achievedDepth = 0;
    } else {
        // Exact re-scoring: iterative scores for non-first moves are PVS/
        // aspiration BOUNDS. Re-search with an open window at the achieved
        // depth until every move that would be WRITTEN (top-K by current
        // scores, plus the played move) is exact — rescored incumbents can
        // drop and pull previously-unscored bound moves into the written set,
        // so the set is recomputed after each batch. The exact phase runs
        // under its own node allowance so a tight ID budget cannot skip it;
        // if it still aborts, exactComplete stays false and rows are flagged.
        struct ExactEntry {
            RootMoveScore score;
            bool exact = false;
        };
        std::vector<ExactEntry> entries;
        entries.reserve(completed.size());
        for (const RootMoveScore& entry : completed) {
            entries.push_back(ExactEntry{entry, false});
        }
        const auto byEntryDesc = [&](const ExactEntry& a, const ExactEntry& b) {
            return byScoreDesc(a.score, b.score);
        };
        searcher.aborted = false;
        searcher.maxNodes = searcher.nodes + std::min<std::uint64_t>(config.maxNodesPerPosition, 1ULL << 61);
        searcher.currentIterationDepth = achievedDepth;
        const std::size_t topN = std::min<std::size_t>(
            static_cast<std::size_t>(std::max(0, config.topK)), entries.size());
        while (true) {
            std::sort(entries.begin(), entries.end(), byEntryDesc);
            std::vector<std::size_t> batch;
            for (std::size_t i = 0; i < topN; ++i) {
                if (!entries[i].exact) {
                    batch.push_back(i);
                }
            }
            if (playedMove != Move(Move::NO_MOVE)) {
                for (std::size_t i = 0; i < entries.size(); ++i) {
                    if (entries[i].score.move == playedMove && !entries[i].exact &&
                        std::find(batch.begin(), batch.end(), i) == batch.end()) {
                        batch.push_back(i);
                    }
                }
            }
            if (batch.empty()) {
                exactComplete = true;
                break;
            }
            bool abortedNow = false;
            for (const std::size_t idx : batch) {
                const Move move = entries[idx].score.move;
                board.makeMove<true>(move);
                const int score = -searcher.negamax(board, std::max(0, achievedDepth - 1), -kInfScore,
                                                    kInfScore, 1);
                board.unmakeMove(move);
                if (searcher.aborted) {
                    abortedNow = true;
                    break;
                }
                entries[idx].score.scoreCp = score;
                entries[idx].exact = true;
            }
            if (abortedNow) {
                break;
            }
        }
        std::sort(entries.begin(), entries.end(), byEntryDesc);
        completed.clear();
        exactFlags.clear();
        for (const ExactEntry& entry : entries) {
            completed.push_back(entry.score);
            exactFlags.push_back(entry.exact ? 1 : 0);
        }
    }

    // Sort (score, exactFlag) pairs together so flags stay attached to moves.
    {
        std::vector<std::pair<RootMoveScore, char>> paired;
        paired.reserve(completed.size());
        for (std::size_t i = 0; i < completed.size(); ++i) {
            paired.emplace_back(completed[i], i < exactFlags.size() ? exactFlags[i] : 0);
        }
        std::sort(paired.begin(), paired.end(),
                  [&](const auto& a, const auto& b) { return byScoreDesc(a.first, b.first); });
        completed.clear();
        exactFlags.clear();
        for (const auto& item : paired) {
            completed.push_back(item.first);
            exactFlags.push_back(item.second);
        }
    }
    result.rootScores = std::move(completed);
    result.scoreExact = std::move(exactFlags);
    result.exactComplete = exactComplete && achievedDepth > 0;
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
    if (config.sim.depth < 1 || config.sim.depth > 32767) {
        throw std::invalid_argument("--depth must be in [1, 32767]");
    }
    if (config.sim.topK < 1) {
        throw std::invalid_argument("--topk must be >= 1");
    }
    if (!(config.sim.softTempCp > 0.0) || !std::isfinite(config.sim.softTempCp)) {
        throw std::invalid_argument("--temp-cp must be finite and > 0");
    }
    if (config.sim.maxNodesPerPosition > (1ULL << 61)) {
        throw std::invalid_argument("--max-nodes must be <= 2^61");
    }

    struct PositionLine {
        std::string fen;
        std::string gameKey;
        std::string playedUci;  // optional 3rd column: human/solution move to include in targets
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
            pos.playedUci = cols.size() >= 3 ? simTrimAscii(cols[2]) : std::string{};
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
    std::atomic<std::uint64_t> boundSkipped{0};
    std::atomic<std::uint64_t> belowMinDepth{0};
    std::atomic<std::uint64_t> playedPresent{0};
    std::atomic<std::uint64_t> playedLegal{0};
    std::atomic<std::uint64_t> playedWritten{0};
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
            bool countedBelowMin = false;
            bool countedBoundSkip = false;
            int writtenDepth = 0;
            try {
                if (!lines[idx].playedUci.empty()) {
                    playedPresent.fetch_add(1, std::memory_order_relaxed);
                }
                const Board board = boardFromFen(lines[idx].fen);
                Move playedMove = Move(Move::NO_MOVE);
                if (!lines[idx].playedUci.empty()) {
                    playedMove = Game::uciToMove(board, lines[idx].playedUci);
                    if (playedMove != Move(Move::NO_MOVE)) {
                        playedLegal.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                const SimulationResult sim = simulatePosition(board, config.sim, playedMove);
                nodeTotal.fetch_add(sim.nodes, std::memory_order_relaxed);
                // depthTotal accumulates only for rows that are actually
                // written (added at ok=true below), so avgAchievedDepth
                // divides written-depth by written rows consistently.
                if (sim.aborted) {
                    abortedCount.fetch_add(1, std::memory_order_relaxed);
                }
                if (!sim.terminal && !sim.rootScores.empty() && sim.achievedDepth < config.minAchievedDepth) {
                    belowMinDepth.fetch_add(1, std::memory_order_relaxed);
                    countedBelowMin = true;
                } else if (!sim.terminal && !sim.rootScores.empty() && !sim.exactComplete) {
                    // Exact phase aborted: written scores would be bounds.
                    // Skip the row rather than emit bound-derived labels.
                    boundSkipped.fetch_add(1, std::memory_order_relaxed);
                    countedBoundSkip = true;
                } else if (!sim.terminal && !sim.rootScores.empty()) {
                    // Soft targets: best-first top-K by searched score, PLUS the
                    // played move (if supplied and legal) with its own searched
                    // weight — the dataset then contains human choices weighted
                    // by verified quality alongside the best move, instead of
                    // best-move-only labels.
                    struct SoftEntry {
                        Move move;
                        double weight;
                    };
                    std::vector<SoftEntry> selected;
                    const int topCount = std::min<std::size_t>(
                        static_cast<std::size_t>(config.sim.topK), sim.rootScores.size());
                    bool playedSelected = false;
                    for (int i = 0; i < topCount; ++i) {
                        const RootMoveScore& entry = sim.rootScores[static_cast<std::size_t>(i)];
                        const double loss = static_cast<double>(sim.bestScoreCp - entry.scoreCp);
                        double weight = std::exp(-loss / config.sim.softTempCp);
                        if (entry.move == playedMove) {
                            playedSelected = true;
                            weight = std::max(weight, 1e-6);  // survive formatting + importer zero-drop
                        }
                        if (i > 0 && weight < 0.01 && entry.move != playedMove) {
                            continue;
                        }
                        selected.push_back(SoftEntry{entry.move, weight});
                    }
                    if (playedMove != Move(Move::NO_MOVE) && !playedSelected) {
                        for (const RootMoveScore& entry : sim.rootScores) {
                            if (entry.move == playedMove) {
                                const double loss = static_cast<double>(sim.bestScoreCp - entry.scoreCp);
                                const double weight = std::max(std::exp(-loss / config.sim.softTempCp), 1e-6);
                                selected.push_back(SoftEntry{entry.move, weight});
                                playedSelected = true;
                                break;
                            }
                        }
                    }
                    std::ostringstream soft;
                    for (std::size_t i = 0; i < selected.size(); ++i) {
                        if (i > 0) {
                            soft << ',';
                        }
                        soft << Game::moveToUci(selected[i].move) << ':' << formatWeight(selected[i].weight);
                    }
                    std::ostringstream scores;
                    scores << lines[idx].fen;
                    for (std::size_t si = 0; si < sim.rootScores.size(); ++si) {
                        const RootMoveScore& entry = sim.rootScores[si];
                        const bool exact = si < sim.scoreExact.size() && sim.scoreExact[si] != 0;
                        scores << '\t' << Game::moveToUci(entry.move) << ':' << entry.scoreCp << (exact ? "" : "*");
                    }
                    scoreLine = scores.str();
                    outLine = lines[idx].fen + '\t' + Game::moveToUci(sim.rootScores.front().move) +
                              "\tcp:" + std::to_string(clampCp(sim.bestScoreCp)) + '\t' + soft.str() + '\t' +
                              lines[idx].gameKey + '\t' + std::to_string(sim.achievedDepth) +
                              (sim.exactComplete ? "" : ":bound");
                    if (playedSelected) {
                        playedWritten.fetch_add(1, std::memory_order_relaxed);
                    }
                    writtenDepth = sim.achievedDepth;
                    ok = true;
                }
            } catch (...) {
                ok = false;
            }
            if (ok) {
                outLines[idx] = std::move(outLine);
                written[idx] = 1;
                depthTotal.fetch_add(static_cast<std::uint64_t>(std::max(0, writtenDepth)), std::memory_order_relaxed);
                if (!scoreLines.empty()) {
                    scoreLines[idx] = std::move(scoreLine);
                }
            } else if (!countedBelowMin && !countedBoundSkip) {
                skipped.fetch_add(1, std::memory_order_relaxed);
            }
            const std::uint64_t done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (done % 10000 == 0) {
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
    summary.positionsBelowMinDepth = belowMinDepth.load();
    summary.positionsBoundSkipped = boundSkipped.load();
    summary.abortedSearches = abortedCount.load();
    summary.playedPresent = playedPresent.load();
    summary.playedLegal = playedLegal.load();
    summary.playedWritten = playedWritten.load();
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
