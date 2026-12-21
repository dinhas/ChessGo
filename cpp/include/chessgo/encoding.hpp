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
// Self-play stores this full legal list (replay v3) alongside the top-k target
// so the trainer can compute cross-entropy over all legal moves without
// re-deriving move legality. Throws std::runtime_error if visits contain more
// than kMaxLegalMoves moves.
std::vector<std::uint16_t> makeLegalMoveIndices(const std::vector<MoveVisit>& visits, Color perspective);

}  // namespace chessgo
