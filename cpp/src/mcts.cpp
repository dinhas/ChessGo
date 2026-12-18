#include "chessgo/mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace chessgo {

MCTS::MCTS(const Evaluator& evaluator, MctsConfig config) : evaluator_(&evaluator), config_(config) {}

void MCTS::reset(const Board& board) {
    tree_.clear();
    Node root;
    root.board = board;
    root.parent = -1;
    tree_.push_back(std::move(root));
    root_ = 0;
    // Expand the root eagerly so root children (priors) exist before the first
    // simulation and Dirichlet noise can be applied to them. If the root position
    // is terminal, expand() only flags it as terminal.
    (void)expand(root_);
}

void MCTS::reset(std::string_view fen) {
    reset(boardFromFen(fen));
}

const Board& MCTS::rootBoard() const {
    if (root_ < 0) {
        throw std::logic_error("MCTS::rootBoard() called before reset()");
    }
    return tree_[root_].board;
}

bool MCTS::isRootTerminal() const {
    return root_ >= 0 && tree_[root_].terminal;
}

int MCTS::rootVisits() const {
    return root_ >= 0 ? tree_[root_].visits : 0;
}

double MCTS::rootValue() const {
    return root_ >= 0 ? tree_[root_].meanValue() : 0.0;
}

int MCTS::selectChild(int parent) const {
    const Node& p = tree_[parent];
    const float sqrtN = std::sqrt(static_cast<float>(p.visits) + 1.0f);

    int best = -1;
    double bestScore = -std::numeric_limits<double>::infinity();
    for (const int childIndex : p.children) {
        const Node& c = tree_[childIndex];
        // c.meanValue() is from the child's side to move; negate for the parent's view.
        const double q = -c.meanValue();
        const double u = static_cast<double>(config_.cPuct) * static_cast<double>(c.prior) * sqrtN /
                         (1.0 + static_cast<double>(c.visits));
        const double score = q + u;
        if (score > bestScore) {
            bestScore = score;
            best = childIndex;
        }
    }
    return best;
}

float MCTS::expand(int index) {
    Node& node = tree_[index];
    std::vector<Move> legal = legalMoves(node.board);
    const TerminalStatus status = terminalStatus(node.board, legal);

    if (status.isTerminal) {
        node.terminal = true;
        node.terminalValue = static_cast<float>(status.resultForSideToMove);
        node.expanded = false;
        return node.terminalValue;
    }

    const Evaluation evaluation = evaluator_->evaluate(node.board, legal);
    const std::size_t moveCount = legal.size();

    // Sanitize and normalize the policy into priors over legal moves.
    std::vector<float> priors(moveCount, 0.0f);
    double sum = 0.0;
    for (std::size_t i = 0; i < moveCount; ++i) {
        float p = i < evaluation.policy.size() ? evaluation.policy[i] : 0.0f;
        if (!std::isfinite(p) || p < 0.0f) {
            p = 0.0f;
        }
        priors[i] = p;
        sum += static_cast<double>(p);
    }
    if (!(sum > 0.0)) {
        const float uniform = 1.0f / static_cast<float>(moveCount);
        std::fill(priors.begin(), priors.end(), uniform);
    } else {
        for (float& p : priors) {
            p = static_cast<float>(static_cast<double>(p) / sum);
        }
    }

    float value = evaluation.value;
    if (!std::isfinite(value)) {
        value = 0.0f;
    }
    value = std::clamp(value, -1.0f, 1.0f);

    node.expanded = true;

    // Materialize one child per legal move. Each child owns a copy of the board
    // (including its move history for repetition detection) with its move applied.
    for (std::size_t i = 0; i < moveCount; ++i) {
        Node child;
        child.board = node.board;
        child.board.makeMove<true>(legal[i]);
        child.move = legal[i];
        child.parent = index;
        child.prior = priors[i];
        tree_.push_back(std::move(child));
        const int childIndex = static_cast<int>(tree_.size()) - 1;
        // Deque references stay valid on push_back, but re-index to stay obviously safe.
        tree_[index].children.push_back(childIndex);
    }

    return value;
}

void MCTS::simulate() {
    if (root_ < 0) {
        return;
    }
    int nodeIndex = root_;
    if (tree_[nodeIndex].terminal) {
        return;
    }

    // Descend through expanded, non-terminal nodes until reaching an unexpanded
    // leaf (or a previously discovered terminal node).
    while (tree_[nodeIndex].expanded && !tree_[nodeIndex].terminal) {
        nodeIndex = selectChild(nodeIndex);
    }

    float value = 0.0f;  // from the leaf's side-to-move perspective
    if (tree_[nodeIndex].terminal) {
        value = tree_[nodeIndex].terminalValue;
    } else {
        value = expand(nodeIndex);
    }

    // Back up to the root, flipping perspective at every edge.
    int current = nodeIndex;
    float backedUp = value;
    while (current != -1) {
        Node& node = tree_[current];
        node.visits += 1;
        node.valueSum += static_cast<double>(backedUp);
        backedUp = -backedUp;
        current = node.parent;
    }
}

void MCTS::search(int simulations) {
    for (int i = 0; i < simulations; ++i) {
        simulate();
    }
}

std::vector<RootChildStats> MCTS::rootStats() const {
    std::vector<RootChildStats> stats;
    if (root_ < 0) {
        return stats;
    }
    const Node& root = tree_[root_];
    stats.reserve(root.children.size());
    for (const int childIndex : root.children) {
        const Node& child = tree_[childIndex];
        RootChildStats s;
        s.move = child.move;
        s.visits = child.visits;
        s.prior = static_cast<double>(child.prior);
        s.q = -child.meanValue();  // root perspective
        stats.push_back(s);
    }
    return stats;
}

Move MCTS::bestMove() const {
    if (root_ < 0) {
        return Move(Move::NO_MOVE);
    }
    const Node& root = tree_[root_];
    int bestChild = -1;
    for (const int childIndex : root.children) {
        if (bestChild < 0) {
            bestChild = childIndex;
            continue;
        }
        const Node& candidate = tree_[childIndex];
        const Node& currentBest = tree_[bestChild];
        if (candidate.visits > currentBest.visits ||
            (candidate.visits == currentBest.visits && candidate.prior > currentBest.prior)) {
            bestChild = childIndex;
        }
    }
    return bestChild < 0 ? Move(Move::NO_MOVE) : tree_[bestChild].move;
}

Move MCTS::sampleMove(float temperature, std::mt19937_64& rng) const {
    if (root_ < 0) {
        return Move(Move::NO_MOVE);
    }
    const Node& root = tree_[root_];
    if (root.children.empty()) {
        return Move(Move::NO_MOVE);
    }
    if (!(temperature > 1e-3f)) {
        return bestMove();
    }

    const double inverseTemperature = 1.0 / static_cast<double>(temperature);
    std::vector<double> weights;
    weights.reserve(root.children.size());
    double total = 0.0;
    for (const int childIndex : root.children) {
        const Node& child = tree_[childIndex];
        double w = std::pow(static_cast<double>(child.visits), inverseTemperature);
        if (!std::isfinite(w) || w < 0.0) {
            w = 0.0;
        }
        weights.push_back(w);
        total += w;
    }

    if (!(total > 0.0)) {
        // No simulations yet: sample from the (normalized) priors.
        total = 0.0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            double w = static_cast<double>(tree_[root.children[i]].prior);
            if (!std::isfinite(w) || w < 0.0) {
                w = 0.0;
            }
            weights[i] = w;
            total += w;
        }
    }
    if (!(total > 0.0)) {
        return bestMove();
    }

    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    return tree_[root.children[distribution(rng)]].move;
}

void MCTS::addDirichletNoise() {
    if (root_ < 0) {
        return;
    }
    const std::size_t count = tree_[root_].children.size();
    if (count == 0) {
        return;
    }

    std::vector<double> noise(count, 0.0);
    double noiseSum = 0.0;
    const float alpha = config_.dirichletAlpha;
    if (alpha > 0.0f && std::isfinite(alpha)) {
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        for (std::size_t i = 0; i < count; ++i) {
            const float g = gamma(rng_);
            const double sample = (std::isfinite(g) && g > 0.0f) ? static_cast<double>(g) : 0.0;
            noise[i] = sample;
            noiseSum += sample;
        }
    }
    if (!(noiseSum > 0.0)) {
        std::fill(noise.begin(), noise.end(), 1.0 / static_cast<double>(count));
        noiseSum = 1.0;
    }

    const double epsilon = std::clamp(static_cast<double>(config_.dirichletEpsilon), 0.0, 1.0);
    const std::vector<int> children = tree_[root_].children;
    for (std::size_t i = 0; i < count; ++i) {
        Node& child = tree_[children[i]];
        const double mixed = (1.0 - epsilon) * static_cast<double>(child.prior) + epsilon * (noise[i] / noiseSum);
        child.prior = static_cast<float>(mixed);
    }
}

bool MCTS::advanceRoot(Move move) {
    if (root_ < 0) {
        return false;
    }
    for (const int childIndex : tree_[root_].children) {
        if (tree_[childIndex].move == move) {
            tree_[childIndex].parent = -1;
            root_ = childIndex;
            return true;
        }
    }
    return false;
}

}  // namespace chessgo
