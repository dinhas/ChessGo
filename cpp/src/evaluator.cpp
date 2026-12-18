#include "chessgo/evaluator.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace chessgo {

std::vector<Evaluation> SingleEvaluatorAdapter::evaluateBatch(const std::vector<EvaluationRequest>& requests) const {
    std::vector<Evaluation> results;
    results.reserve(requests.size());
    static const std::vector<Move> kEmptyLegal;
    for (const EvaluationRequest& request : requests) {
        if (request.board == nullptr) {
            throw std::invalid_argument("EvaluationRequest has no board");
        }
        const std::vector<Move>& legal = request.legal != nullptr ? *request.legal : kEmptyLegal;
        results.push_back(evaluator_.evaluate(*request.board, legal));
    }
    return results;
}

int pieceValue(chess::PieceType type) noexcept {
    // Indexed by chess::PieceType::underlying: PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE.
    static constexpr std::array<int, 7> kValues = {100, 320, 330, 500, 900, 0, 0};
    const int index = static_cast<int>(type.internal());
    if (index < 0 || index >= static_cast<int>(kValues.size())) {
        return 0;
    }
    return kValues[static_cast<std::size_t>(index)];
}

Evaluation UniformEvaluator::evaluate(const Board&, const std::vector<Move>& legal) const {
    Evaluation result;
    result.value = 0.0f;
    result.policy.assign(legal.size(), 1.0f);
    return result;
}

Evaluation MaterialEvaluator::evaluate(const Board& board, const std::vector<Move>& legal) const {
    int whiteScore = 0;
    int blackScore = 0;

    // chess::Board squares are 0..63 with a1 = 0; iterate all of them through at().
    for (int square = 0; square < 64; ++square) {
        const chess::Piece piece = board.at(chess::Square(square));
        if (piece == chess::Piece::NONE) {
            continue;
        }
        const chess::PieceType type = piece.type();
        if (type == chess::PieceType::KING) {
            continue;
        }
        if (piece.color() == Color::WHITE) {
            whiteScore += pieceValue(type);
        } else {
            blackScore += pieceValue(type);
        }
    }

    const int whitePerspective = whiteScore - blackScore;
    const int sideToMoveScore = (board.sideToMove() == Color::WHITE) ? whitePerspective : -whitePerspective;

    Evaluation result;
    // 4 pawns of advantage saturates at ~0.76; equal material gives 0.
    result.value = std::tanh(static_cast<float>(sideToMoveScore) / 400.0f);

    result.policy.reserve(legal.size());
    for (const Move move : legal) {
        float weight = 1.0f;
        if (board.isCapture(move)) {
            weight = 8.0f;
        }
        if (move.typeOf() == Move::PROMOTION) {
            weight = board.isCapture(move) ? 24.0f : 16.0f;
        }
        result.policy.push_back(weight);
    }
    return result;
}

}  // namespace chessgo
