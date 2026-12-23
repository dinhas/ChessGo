#pragma once

#include <vector>

#include "chessgo/types.hpp"

namespace chessgo {

class PositionHistory;

// Result of evaluating a position for the side to move.
struct Evaluation {
    // Expected outcome for the side to move in [-1, 1]: +1 win, 0 draw, -1 loss.
    float value = 0.0f;
    // One raw preference weight per legal move (same order as the legal move list).
    // The search normalizes these into priors; they do not need to sum to one.
    std::vector<float> policy;
};

// One position in a batched evaluation request. The history is optional:
// ignored by the current no-history encoder (ADR-011), used by the legacy
// 56-plane encoder when an evaluator is bound to a legacy checkpoint.
struct EvaluationRequest {
    const Board* board = nullptr;
    const std::vector<Move>* legal = nullptr;
    const PositionHistory* history = nullptr;
};

// Interface between MCTS and whatever provides priors/values. Phase 1 ships two
// tiny placeholders (UniformEvaluator, MaterialEvaluator). Phase 2 adds the
// batched neural evaluator; MCTS itself never knows the difference.
class Evaluator {
   public:
    virtual ~Evaluator() = default;
    virtual Evaluation evaluate(const Board& board, const std::vector<Move>& legal) const = 0;
};

// Batched interface used by self-play and the neural inference client. The
// result order matches the request order. MCTS uses this for virtual-loss leaf
// collection so one GPU call can serve several leaves.
class BatchedEvaluator {
   public:
    virtual ~BatchedEvaluator() = default;
    virtual std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const = 0;
};

// Adapts a single-position Evaluator to the batched interface (tests, UCI and
// the material placeholder).
class SingleEvaluatorAdapter final : public BatchedEvaluator {
   public:
    explicit SingleEvaluatorAdapter(const Evaluator& evaluator) : evaluator_(evaluator) {}
    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override;

   private:
    const Evaluator& evaluator_;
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
