#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "chessgo/game.hpp"

namespace chessgo {

// Position encoding shared by C++ self-play, the replay format and the Python
// trainer. The layout is intentionally small and fully specified in
// docs/encoding.md:
//
//   20 planes x 64 bits (160 bytes), plane-major, LSB = oriented square 0.
//   (No-history featureset, ADR-011: earlier revisions carried 4 history
//   plies in planes 0..47; the position is now Markov in the current board
//   plus the metadata planes below, and repetition is handled by the rules
//   layer / planes 18..19.)
//   Planes 0..5:   current player's P,N,B,R,Q,K.
//   Planes 6..11:  opponent's P,N,B,R,Q,K.
//   Planes 12..15: castling rights (current K, current Q, opponent K, opponent Q).
//   Plane  16:     en-passant target square.
//   Plane  17:     halfmove clock >= 50.
//   Plane  18:     current position has occurred before (twofold).
//   Plane  19:     clock/repetition metadata: bits 0..62 are a unary
//                  thermometer for the halfmove clock scaled to the 100-ply
//                  fifty-move horizon (bit i set iff i < ceil(63 * clock /
//                  100), so the popcount grows with the clock), and bit 63
//                  is set iff the position has occurred at least twice
//                  before (threefold available).
//
// The board is oriented from the side-to-move perspective. For Black this is a
// rank flip only (square ^ 56), which keeps files stable so kingside remains the
// h-side and castling/promotion indices are uniform for both colours.
inline constexpr int kPiecePlanes = 12;
inline constexpr int kInputPlanes = 20;
inline constexpr int kPlaneBytes = 8;
inline constexpr int kEncodedBytes = kInputPlanes * kPlaneBytes;  // 160
inline constexpr int kPolicySquares = 64;
inline constexpr int kPolicyBaseLogits = kPolicySquares * kPolicySquares;  // 4096
inline constexpr int kPolicyPromoClasses = 4;  // queen, rook, bishop, knight
inline constexpr std::uint16_t kInvalidPolicyIndex = 0xFFFF;
inline constexpr std::uint16_t kMaxPolicyIndex =
    static_cast<std::uint16_t>((kPolicyPromoClasses << 12) | (63 << 6) | 63);  // 20479
inline constexpr int kMaxLegalMoves = 256;

// Two independent input featuresets exist so a legacy checkpoint can be
// matched against a current one through one inference server:
// - NoHistory20: the current 20-plane encoding above (ADR-011), used for
//   training, replay v3 and new-model inference.
// - History56: the pre-ADR-011 layout (4 history plies x 12 piece planes,
//   then castling/ep/clock/repetition at planes 48..55, 448 bytes). Only
//   inference against legacy checkpoints uses it; nothing writes it to replay.
enum class FeatureSet : int {
    NoHistory20 = 20,
    History56 = 56,
};

constexpr int featureSetPlanes(FeatureSet featureSet) noexcept {
    return static_cast<int>(featureSet);
}

constexpr int featureSetEncodedBytes(FeatureSet featureSet) noexcept {
    return featureSetPlanes(featureSet) * kPlaneBytes;
}

constexpr const char* featureSetName(FeatureSet featureSet) noexcept {
    return featureSet == FeatureSet::History56 ? "history56" : "nohistory20";
}

// Accepts "nohistory20"/"20" and "history56"/"56" (case-insensitive).
// Returns false without touching `out` on any other token.
bool parseFeatureSet(std::string_view text, FeatureSet& out) noexcept;

inline constexpr int kLegacyHistoryPlies = 4;
inline constexpr int kLegacyInputPlanes = 56;
inline constexpr int kLegacyEncodedBytes = kLegacyInputPlanes * kPlaneBytes;  // 448

// Compact snapshot of the piece placement, used to build the 4-ply legacy
// history without copying a full chess::Board (which also carries repetition
// state). Restored from the pre-ADR-011 encoder for legacy inference.
struct PositionSnapshot {
    // [color * 6 + pieceType], color 0 = White, 1 = Black, pieceType 0..5 =
    // pawn, knight, bishop, rook, queen, king.
    std::array<std::uint64_t, 12> pieces{};

    static PositionSnapshot fromBoard(const Board& board);
};

// Ring buffer of the last kLegacyHistoryPlies positions. backIndex 0 is the
// current position, 1 is one ply ago, and so on. Missing history is absent.
class PositionHistory {
   public:
    PositionHistory() = default;
    explicit PositionHistory(const Board& board) { push(board); }

    void push(const Board& board);
    void clear() noexcept;
    std::size_t size() const noexcept { return count_; }
    // Returns nullptr when backIndex >= size().
    const PositionSnapshot* at(std::size_t backIndex) const noexcept;

   private:
    std::array<PositionSnapshot, kLegacyHistoryPlies> snapshots_{};
    std::size_t count_ = 0;
};

struct EncodedPosition {
    std::array<std::uint64_t, kInputPlanes> planes{};

    // Little-endian plane-major bytes, matching numpy.unpackbits(bitorder="little").
    std::array<std::uint8_t, kEncodedBytes> bytes() const;
};

// Oriented square index (0..63); rank flip for Black.
int orientedSquareIndex(chess::Square square, Color perspective);

// Canonical 16-bit policy index:
//   bits 0..5  from square (oriented)
//   bits 6..11 to square (oriented; castling uses the king's destination g/c file)
//   bits 12..14 promotion class: 0 none, 1 queen, 2 rook, 3 bishop, 4 knight
std::uint16_t policyIndex(Move move, Color perspective);

struct PolicyIndexParts {
    int from = 0;
    int to = 0;
    int promoClass = 0;
};
PolicyIndexParts decodePolicyIndex(std::uint16_t index);

// Encodes the current position only (20 planes, no history — ADR-011).
// Repetition/clock metadata comes from the board's own move history.
EncodedPosition encodePosition(const Board& board);

// Legacy 56-plane encoding (448 bytes): planes 0..47 are the 4 history plies
// (current ply first; within a ply current player's P,N,B,R,Q,K then the
// opponent's), planes 48..51 castling, 52 en passant, 53 halfmove clock >= 50,
// 54 twofold repetition, 55 clock thermometer bits 0..62 + threefold bit 63.
// Identical to the pre-ADR-011 encoder this code path was restored from.
struct LegacyEncodedPosition {
    std::array<std::uint64_t, kLegacyInputPlanes> planes{};

    std::array<std::uint8_t, kLegacyEncodedBytes> bytes() const;
};

LegacyEncodedPosition encodePositionLegacy(const Board& board, const PositionHistory& history);
LegacyEncodedPosition encodePositionLegacy(const Board& board);

struct MoveVisit {
    Move move = Move(Move::NO_MOVE);
    int visits = 0;
    double prior = 0.0;
    // Proven outcome of playing `move`, from the mover's perspective (see
    // Proven in types.hpp). Unknown for legacy callers (slimport, tests).
    Proven proven = Proven::Unknown;
    // Plies from the root to the proven mate (witness distance), Win/Loss only.
    std::uint16_t provenDist = 0;
};

struct PolicyTargetEntry {
    std::uint16_t index = kInvalidPolicyIndex;
    std::uint16_t probability = 0;
};

// Converts root move statistics into the sparse top-k training target. Visits
// are the primary signal; priors break ties and provide a fallback when no
// visits were recorded. Probabilities are quantized to uint16 and padded with
// kInvalidPolicyIndex / 0.
std::vector<PolicyTargetEntry> makePolicyTarget(const std::vector<MoveVisit>& visits, Color perspective,
                                                int topK = 32);

// Proof-aware target weights aligned with `moves` (docs/rl-v3-design.md §4.2):
// any proven-WINNING move restricts all mass to the shortest proven mates;
// else any proven-DRAW restricts mass to draws; else unproven moves carry
// their visits (prior/equal fallbacks); else (every move provably loses) mass
// goes only to the longest-delaying losses. Within the selected class the
// split is proportional to visits when any exist, else equal (DRAW/UNKNOWN
// unproven fall back to priors first). Non-selected moves get weight 0.
std::vector<double> adjustedWeights(const std::vector<MoveVisit>& moves);

// Same sparse top-k quantization as makePolicyTarget, over adjustedWeights.
// Self-play records proof-aware targets through this; the played move is
// selected from the same adjusted support in MCTS.
std::vector<PolicyTargetEntry> makeAdjustedPolicyTarget(const std::vector<MoveVisit>& visits, Color perspective,
                                                        int topK = 32);

// Returns every legal root move's canonical policy index in ascending order.
// Self-play stores this full legal list (replay v3) alongside the top-k target
// so the trainer can compute cross-entropy over all legal moves without
// re-deriving move legality. Throws std::runtime_error if visits contain more
// than kMaxLegalMoves moves.
std::vector<std::uint16_t> makeLegalMoveIndices(const std::vector<MoveVisit>& visits, Color perspective);

}  // namespace chessgo
