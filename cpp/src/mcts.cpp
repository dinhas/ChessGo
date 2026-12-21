#include "chessgo/mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace chessgo {

namespace {

float sanitizedValue(float value) {
    if (!std::isfinite(value)) {
        return 0.0f;
    }
    return std::clamp(value, -1.0f, 1.0f);
}

// Scales a terminal value by mateDiscount^depth-from-root. Draws (0) are
// unaffected; only decisive terminals (checkmate) change magnitude, so the
// search prefers the fastest forced mate and, when losing, the slowest one.
// Invalid discounts (non-finite, <= 0, or > 1) disable shaping.
float discountedTerminalValue(float terminalValue, float mateDiscount, int depthFromRoot) {
    if (!std::isfinite(mateDiscount) || mateDiscount <= 0.0f || mateDiscount >= 1.0f || depthFromRoot <= 0) {
        return terminalValue;
    }
    return terminalValue * std::pow(mateDiscount, static_cast<float>(depthFromRoot));
}

}  // namespace

MCTS::MCTS(const Evaluator& evaluator, MctsConfig config)
    : adapter_(std::in_place, evaluator), config_(config) {
    evaluator_ = &*adapter_;
}

MCTS::MCTS(const BatchedEvaluator& evaluator, MctsConfig config)
    : evaluator_(&evaluator), config_(config) {}

void MCTS::reset(const Board& board) {
    PositionHistory history;
    history.push(board);
    reset(board, history);
}

void MCTS::reset(const Board& board, const PositionHistory& history) {
    tree_.clear();
    Node root;
    root.board = board;
    root.history = history;
    if (root.history.size() == 0) {
        root.history.push(board);
    }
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
    const int parentVisits = p.visits + p.virtualLoss;
    const float sqrtN = std::sqrt(static_cast<float>(parentVisits) + 1.0f);
    // Parent mean value (parent perspective) for first-play urgency.
    const double parentQ = p.visits > 0 ? p.valueSum / static_cast<double>(p.visits) : 0.0;
    const double fpuReduction =
        std::isfinite(config_.fpuReduction) && config_.fpuReduction > 0.0f ? config_.fpuReduction : 0.0;
    const double fpuValue = std::isfinite(config_.fpuValue) ? config_.fpuValue : 0.0;

    int best = -1;
    double bestScore = -std::numeric_limits<double>::infinity();
    for (const int childIndex : p.children) {
        const Node& c = tree_[childIndex];
        const int childVisits = c.visits + c.virtualLoss;
        double q = 0.0;
        if (childVisits == 0) {
            // First-play urgency: never-played children are not neutral.
            q = fpuReduction > 0.0 ? std::clamp(parentQ - fpuReduction, -1.0, 1.0) : fpuValue;
        } else {
            // c.meanValue() is from the child's side to move; negate for the
            // parent's view. Virtual loss makes an in-flight child worse.
            q = -c.meanValue() - static_cast<double>(c.virtualLoss);
        }
        const double u = static_cast<double>(config_.cPuct) * static_cast<double>(c.prior) * sqrtN /
                         (1.0 + static_cast<double>(childVisits));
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
    if (node.terminal) {
        return node.terminalValue;
    }
    if (node.expanded) {
        // Already expanded (e.g. re-expanding a reused root): never evaluate
        // or materialise children twice.
        return static_cast<float>(node.meanValue());
    }
    std::vector<Move> legal = legalMoves(node.board);
    const TerminalStatus status = terminalStatus(node.board, legal);

    if (status.isTerminal) {
        node.terminal = true;
        node.terminalValue = static_cast<float>(status.resultForSideToMove);
        node.expanded = false;
        return node.terminalValue;
    }

    EvaluationRequest request;
    request.board = &node.board;
    request.legal = &legal;
    request.history = &node.history;
    std::vector<EvaluationRequest> requests{request};
    std::vector<Evaluation> evaluations = evaluator_->evaluateBatch(requests);
    if (evaluations.size() != 1) {
        throw std::runtime_error("batched evaluator returned the wrong number of evaluations");
    }

    expandNode(index, evaluations[0], legal);
    return sanitizedValue(evaluations[0].value);
}

void MCTS::expandNode(int index, const Evaluation& evaluation, const std::vector<Move>& legal) {
    Node& node = tree_[index];
    if (node.expanded || node.terminal) {
        // Guard: a node expands at most once. Duplicate leaves in a batched
        // pass are deduped before this point, but never double-expand (which
        // would duplicate children) even if a caller bypasses the dedupe.
        return;
    }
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
    if (moveCount == 0) {
        node.expanded = true;
        return;
    }
    if (!(sum > 0.0)) {
        const float uniform = 1.0f / static_cast<float>(moveCount);
        std::fill(priors.begin(), priors.end(), uniform);
    } else {
        for (float& p : priors) {
            p = static_cast<float>(static_cast<double>(p) / sum);
        }
    }

    node.expanded = true;

    // Materialize one child per legal move. Each child owns a copy of the board
    // (including its move history for repetition detection) and a compact
    // position history for the legacy neural encoder.
    for (std::size_t i = 0; i < moveCount; ++i) {
        Node child;
        child.board = node.board;
        child.board.makeMove<true>(legal[i]);
        child.history = node.history;
        child.history.push(child.board);
        child.move = legal[i];
        child.parent = index;
        child.prior = priors[i];
        tree_.push_back(std::move(child));
        const int childIndex = static_cast<int>(tree_.size()) - 1;
        tree_[index].children.push_back(childIndex);
    }
}

void MCTS::simulate() {
    simulateBatch(1);
}

void MCTS::simulateBatch(int batchSize) {
    if (root_ < 0 || batchSize <= 0 || tree_[root_].terminal) {
        return;
    }

    struct Leaf {
        int node = -1;
        std::vector<int> path;
        bool terminal = false;
        float terminalValue = 0.0f;
        std::vector<Move> legal;
    };

    std::vector<Leaf> leaves;
    leaves.reserve(static_cast<std::size_t>(batchSize));

    for (int i = 0; i < batchSize; ++i) {
        int node = root_;
        std::vector<int> path;
        path.push_back(root_);

        while (tree_[node].expanded && !tree_[node].terminal) {
            const int child = selectChild(node);
            if (child < 0) {
                break;
            }
            node = child;
            path.push_back(node);
        }

        Leaf leaf;
        leaf.node = node;
        leaf.path = std::move(path);

        if (tree_[node].terminal) {
            leaf.terminal = true;
            leaf.terminalValue = tree_[node].terminalValue;
        } else {
            leaf.legal = legalMoves(tree_[node].board);
            const TerminalStatus status = terminalStatus(tree_[node].board, leaf.legal);
            if (status.isTerminal) {
                tree_[node].terminal = true;
                tree_[node].terminalValue = static_cast<float>(status.resultForSideToMove);
                leaf.terminal = true;
                leaf.terminalValue = tree_[node].terminalValue;
            }
        }

        // Virtual loss on every node on the path except the root.
        for (std::size_t p = 1; p < leaf.path.size(); ++p) {
            ++tree_[leaf.path[p]].virtualLoss;
        }
        leaves.push_back(std::move(leaf));
    }

    if (leaves.empty()) {
        return;
    }

    // Evaluate each distinct unexpanded leaf once, even if several paths hit it.
    std::unordered_map<int, std::size_t> nodeToEvaluation;
    std::vector<int> evaluationNodes;
    std::vector<std::vector<Move>> evaluationLegal;
    std::vector<EvaluationRequest> requests;
    nodeToEvaluation.reserve(leaves.size());
    evaluationNodes.reserve(leaves.size());
    evaluationLegal.reserve(leaves.size());
    requests.reserve(leaves.size());

    for (const Leaf& leaf : leaves) {
        if (leaf.terminal || nodeToEvaluation.find(leaf.node) != nodeToEvaluation.end()) {
            continue;
        }
        const std::size_t index = evaluationNodes.size();
        nodeToEvaluation.emplace(leaf.node, index);
        evaluationNodes.push_back(leaf.node);
        evaluationLegal.push_back(leaf.legal);
        EvaluationRequest request;
        request.board = &tree_[leaf.node].board;
        request.legal = &evaluationLegal.back();
        request.history = &tree_[leaf.node].history;
        requests.push_back(request);
    }

    std::vector<Evaluation> evaluations;
    if (!requests.empty()) {
        evaluations = evaluator_->evaluateBatch(requests);
        if (evaluations.size() != requests.size()) {
            throw std::runtime_error("batched evaluator returned the wrong number of evaluations");
        }
    }

    for (std::size_t i = 0; i < evaluationNodes.size(); ++i) {
        expandNode(evaluationNodes[i], evaluations[i], evaluationLegal[i]);
    }

    // Back up each distinct leaf at most once per pass. A leaf collected
    // twice (virtual loss discourages but cannot always prevent this, e.g.
    // forced moves) shares one evaluation; backing it up twice would count
    // that single evaluation twice and inflate visits within the pass before
    // any of its information could influence selection. Duplicate paths
    // still have their virtual loss removed below.
    std::unordered_map<int, bool> backedUp;
    backedUp.reserve(leaves.size() * 2);
    for (const Leaf& leaf : leaves) {
        if (backedUp.find(leaf.node) != backedUp.end()) {
            for (std::size_t p = 1; p < leaf.path.size(); ++p) {
                Node& pendingNode = tree_[leaf.path[p]];
                if (pendingNode.virtualLoss > 0) {
                    --pendingNode.virtualLoss;
                }
            }
            continue;
        }
        float value = 0.0f;
        if (leaf.terminal) {
            const int depthFromRoot = static_cast<int>(leaf.path.size()) - 1;
            value = discountedTerminalValue(leaf.terminalValue, config_.mateDiscount, depthFromRoot);
        } else {
            const auto it = nodeToEvaluation.find(leaf.node);
            if (it == nodeToEvaluation.end()) {
                continue;
            }
            value = sanitizedValue(evaluations[it->second].value);
        }
        backedUp.emplace(leaf.node, true);

        int current = leaf.node;
        float backedUpValue = value;
        while (current != -1) {
            Node& node = tree_[current];
            if (current != root_ && node.virtualLoss > 0) {
                --node.virtualLoss;
            }
            node.visits += 1;
            node.valueSum += static_cast<double>(backedUpValue);
            backedUpValue = -backedUpValue;
            current = node.parent;
        }
    }
}

void MCTS::search(int simulations) {
    for (int i = 0; i < simulations; ++i) {
        simulate();
    }
}

void MCTS::searchBatched(int simulations, int batchSize) {
    if (batchSize <= 0) {
        batchSize = 1;
    }
    // Loop on actual backed-up visits, not requested leaves: a pass whose
    // leaves were deduped (see simulateBatch) contributes fewer visits, so
    // counting requested leaves would silently under-search. Simulations are
    // *additional* visits on top of the root's current count (tree reuse).
    const int targetVisits = root_ >= 0 ? rootVisits() + std::max(0, simulations) : 0;
    while (root_ >= 0 && !tree_[root_].terminal && rootVisits() < targetVisits) {
        const int batch = std::min(batchSize, targetVisits - rootVisits());
        const int before = rootVisits();
        simulateBatch(batch);
        if (rootVisits() == before) {
            break;  // no progress possible (e.g. terminal root)
        }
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
