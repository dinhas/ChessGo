#pragma once

#include <vector>

#include "chessgo/types.hpp"

namespace chessgo {

// Result of evaluating a position for the side to move.
struct Evaluation {
    // Expected outcome for the side to move in [-1, 1]: +1 win, 0 draw, -1 loss.
    float value = 0.0f;
    // One raw preference weight per legal move (same order as the legal move list).
    // The search normalizes these into priors; they do not need to sum to one.
    std::vector<float> policy;
};

// Interface between MCTS and whatever provides priors/values. Phase 1 ships two
// tiny placeholders (UniformEvaluator, MaterialEvaluator). Phase 2 adds the
// batched neural evaluator; MCTS itself never knows the difference.
class Evaluator {
   public:
    virtual ~Evaluator() = default;
    virtual Evaluation evaluate(const Board& board, const std::vector<Move>& legal) const = 0;
};

// Zero value, uniform policy over all legal moves. Used by search unit tests and
// as a neutral baseline.
class UniformEvaluator final : public Evaluator {
   public:
    Evaluation evaluate(const Board& board, const std::vector<Move>& legal) const override;
};

// Phase-1 placeholder ONLY (clearly not for training data): material-only value
// plus capture/promotion-biased priors. It exists so the MCTS skeleton and the
// UCI shell can be exercised end-to-end before the neural evaluator exists.
class MaterialEvaluator final : public Evaluator {
   public:
    Evaluation evaluate(const Board& board, const std::vector<Move>& legal) const override;
};

// Standard piece values in centipawns, indexed by chess::PieceType order
// (pawn, knight, bishop, rook, queen, king).
int pieceValue(chess::PieceType type) noexcept;

}  // namespace chessgo
