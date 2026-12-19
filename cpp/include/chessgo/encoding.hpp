#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "chessgo/game.hpp"

namespace chessgo {

// Position encoding shared by C++ self-play, the replay format and the Python
// trainer. The layout is intentionally small and fully specified in
// docs/encoding.md:
//
//   56 planes x 64 bits (448 bytes), plane-major, LSB = oriented square 0.
//   Planes  0..47: 4 history plies x 12 piece planes (current ply first).
//                  Within one ply: current player's P,N,B,R,Q,K then the
//                  opponent's P,N,B,R,Q,K.
//   Planes 48..51: castling rights (current K, current Q, opponent K, opponent Q).
//   Plane  52:     en-passant target square.
//   Plane  53:     halfmove clock >= 50.
//   Plane  54:     current position has occurred before (twofold).
//   Plane  55:     clock/repetition metadata (formerly padding): bits
//                  0..62 are a unary thermometer for the halfmove clock
//                  scaled to the 100-ply fifty-move horizon (bit i set iff
//                  i < ceil(63 * clock / 100), so the popcount grows with
//                  the clock), and bit 63 is set iff the position has
//                  occurred at least twice before (threefold available).
//                  The popcount therefore gives a graded clock signal
//                  instead of only the binary >= 50 flag, within the fixed
//                  56-plane bit-packed format (replay size unchanged).
//
// The board is oriented from the side-to-move perspective. For Black this is a
// rank flip only (square ^ 56), which keeps files stable so kingside remains the
// h-side and castling/promotion indices are uniform for both colours.
inline constexpr int kHistoryPlies = 4;
inline constexpr int kPiecePlanes = 12;
inline constexpr int kInputPlanes = 56;
inline constexpr int kPlaneBytes = 8;
inline constexpr int kEncodedBytes = kInputPlanes * kPlaneBytes;  // 448
inline constexpr int kPolicySquares = 64;
inline constexpr int kPolicyBaseLogits = kPolicySquares * kPolicySquares;  // 4096
inline constexpr int kPolicyPromoClasses = 4;  // queen, rook, bishop, knight
inline constexpr std::uint16_t kInvalidPolicyIndex = 0xFFFF;
inline constexpr std::uint16_t kMaxPolicyIndex =
    static_cast<std::uint16_t>((kPolicyPromoClasses << 12) | (63 << 6) | 63);  // 20479
inline constexpr int kMaxLegalMoves = 256;

// Compact snapshot of the piece placement, used to build the 4-ply history
// without copying a full chess::Board (which also carries repetition state).
struct PositionSnapshot {
    // [color * 6 + pieceType], color 0 = White, 1 = Black, pieceType 0..5 =
    // pawn, knight, bishop, rook, queen, king.
    std::array<std::uint64_t, 12> pieces{};

    static PositionSnapshot fromBoard(const Board& board);
};

// Ring buffer of the last kHistoryPlies positions. backIndex 0 is the current
// position, 1 is one ply ago, and so on. Missing history is simply absent.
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
    std::array<PositionSnapshot, kHistoryPlies> snapshots_{};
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

// Encodes a position plus its recent history. If the history is empty the
// current board is used as the only snapshot.
EncodedPosition encodePosition(const Board& board, const PositionHistory& history);
EncodedPosition encodePosition(const Board& board);

struct MoveVisit {
    Move move = Move(Move::NO_MOVE);
    int visits = 0;
    double prior = 0.0;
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

// Returns every legal root move's canonical policy index in ascending order.
// Self-play stores this full legal list (replay v2) alongside the top-k target
// so the trainer can compute cross-entropy over all legal moves without
// re-deriving move legality. Throws std::runtime_error if visits contain more
// than kMaxLegalMoves moves.
std::vector<std::uint16_t> makeLegalMoveIndices(const std::vector<MoveVisit>& visits, Color perspective);

}  // namespace chessgo
