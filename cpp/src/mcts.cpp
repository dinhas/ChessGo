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

// Terminal values back up undiscounted: the reward is pure ±1/0
// (docs/rl-v3-design.md §3.1/§4.4). Mate ordering is lexicographic via the
// proven-state recurrence in MCTS::recomputeProven, never via scalar shaping.

std::uint16_t cappedDist(std::uint32_t dist) noexcept {
    return dist > 0xFFFFU ? static_cast<std::uint16_t>(0xFFFFU) : static_cast<std::uint16_t>(dist);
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
    root.board.emplace(board);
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
    return boardOf(root_);
}

void MCTS::ensureBoard(int index) {
    if (tree_[index].board.has_value()) {
        return;
    }
    const int parent = tree_[index].parent;
    if (parent < 0) {
        throw std::logic_error("MCTS node without a materialized board has no parent");
    }
    ensureBoard(parent);
    Node& node = tree_[index];
    node.board.emplace(tree_[parent].board.value());
    node.board.value().makeMove<true>(node.move);
    // History snapshot is pushed at materialization time (children copy the
    // parent's ring at creation; the current position joins it here), which
    // yields exactly the ring the eager version built at expansion.
    node.history.push(node.board.value());
}

Board& MCTS::boardOf(int index) {
    ensureBoard(index);
    return tree_[index].board.value();
}

const Board& MCTS::boardOf(int index) const {
    // Const access is only for nodes the caller has already materialized
    // (invariant: the root and every ancestor of a visitable node).
    if (!tree_[index].board.has_value()) {
        throw std::logic_error("MCTS board accessed before materialization");
    }
    return tree_[index].board.value();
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

void MCTS::markTerminalProven(int index, const TerminalStatus& status) {
    Node& node = tree_[index];
    if (status.reason == TerminalReason::Checkmate) {
        node.proven = Proven::Loss;  // side to move is checkmated
        node.provenDist = 0;
    } else {
        node.proven = Proven::Draw;
        node.provenDist = 0;
    }
}

void MCTS::recomputeProven(int index) {
    Node& node = tree_[index];
    if (node.terminal) {
        return;  // proven state was fixed at terminal classification
    }
    if (!node.expanded || node.children.empty()) {
        node.proven = Proven::Unknown;
        node.provenDist = 0;
        return;
    }
    bool anyLosingChild = false;  // child Loss => this move wins for us
    std::uint32_t minLosingDist = 0xFFFFFFFFU;
    bool allChildrenWin = true;   // every move loses for us
    std::uint32_t maxWinDist = 0;
    bool allWinOrDraw = true;
    bool anyDrawChild = false;
    for (const int childIndex : node.children) {
        const Node& child = tree_[childIndex];
        switch (child.proven) {
            case Proven::Loss:
                anyLosingChild = true;
                minLosingDist = std::min(minLosingDist, static_cast<std::uint32_t>(child.provenDist));
                allChildrenWin = false;
                allWinOrDraw = false;
                break;
            case Proven::Win:
                maxWinDist = std::max(maxWinDist, static_cast<std::uint32_t>(child.provenDist));
                break;
            case Proven::Draw:
                anyDrawChild = true;
                allChildrenWin = false;
                break;
            case Proven::Unknown:
                allChildrenWin = false;
                allWinOrDraw = false;
                break;
        }
    }
    if (anyLosingChild) {
        node.proven = Proven::Win;
        node.provenDist = cappedDist(minLosingDist + 1);
    } else if (allChildrenWin) {
        node.proven = Proven::Loss;
        node.provenDist = cappedDist(maxWinDist + 1);
    } else if (allWinOrDraw && anyDrawChild) {
        node.proven = Proven::Draw;
        node.provenDist = 0;
    } else {
        node.proven = Proven::Unknown;
        node.provenDist = 0;
    }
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

    // PUCT score as historically defined. Virtual loss participates ONLY
    // here (among DRAW+UNKNOWN children); it never feeds recomputeProven.
    const auto puctScore = [&](const Node& c) {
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
        return q + u;
    };

    // Lexicographic proven ordering (docs/rl-v3-design.md §4.1): child Loss
    // is a WINNING move for the parent, child Win is a LOSING move.
    bool anyWinningChild = false;
    bool allChildrenLosing = !p.children.empty();
    for (const int childIndex : p.children) {
        const Proven cp = tree_[childIndex].proven;
        if (cp == Proven::Loss) {
            anyWinningChild = true;
        }
        if (cp != Proven::Win) {
            allChildrenLosing = false;
        }
    }

    int best = -1;
    if (anyWinningChild) {
        // Restrict to winning moves; shortest mate, PUCT breaks distance ties.
        std::uint32_t bestDist = 0xFFFFFFFFU;
        double bestScore = -std::numeric_limits<double>::infinity();
        for (const int childIndex : p.children) {
            const Node& c = tree_[childIndex];
            if (c.proven != Proven::Loss) {
                continue;
            }
            const std::uint32_t dist = static_cast<std::uint32_t>(c.provenDist) + 1;
            const double score = puctScore(c);
            if (dist < bestDist || (dist == bestDist && score > bestScore)) {
                bestDist = dist;
                bestScore = score;
                best = childIndex;
            }
        }
        return best;
    }
    if (allChildrenLosing) {
        // Every move is mated; delay the mate longest (tie: visits, prior).
        std::uint32_t bestDist = 0;
        for (const int childIndex : p.children) {
            const Node& c = tree_[childIndex];
            const std::uint32_t dist = static_cast<std::uint32_t>(c.provenDist) + 1;
            if (best < 0 || dist > bestDist || (dist == bestDist && (c.visits > tree_[best].visits ||
                (c.visits == tree_[best].visits && c.prior > tree_[best].prior)))) {
                bestDist = dist;
                best = childIndex;
            }
        }
        return best;
    }

    // PUCT over DRAW+UNKNOWN children only: proven-LOSING moves are excluded
    // so the budget goes into discovering WINNING/DRAW proofs instead.
    double bestScore = -std::numeric_limits<double>::infinity();
    for (const int childIndex : p.children) {
        const Node& c = tree_[childIndex];
        if (c.proven == Proven::Win) {
            continue;
        }
        const double score = puctScore(c);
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
    std::vector<Move> legal = legalMoves(boardOf(index));
    const TerminalStatus status = terminalStatus(boardOf(index), legal);

    if (status.isTerminal) {
        node.terminal = true;
        node.terminalValue = static_cast<float>(status.resultForSideToMove);
        node.expanded = false;
        markTerminalProven(index, status);
        return node.terminalValue;
    }

    EvaluationRequest request;
    request.board = &boardOf(index);
    request.legal = &legal;
    request.history = &tree_[index].history;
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

    // Create one child per legal move WITHOUT copying the board into it:
    // the overwhelming majority of children are never visited, so paying a
    // Board copy (heap-allocated repetition history) plus makeMove per child
    // dominated self-play CPU. The board (and the matching history snapshot)
    // is materialized lazily by ensureBoard() on first descent/leaf/root use.
    // The parent history ring is copied now (plain array, no allocation) so
    // the pushed snapshot sequence matches the old eager construction.
    const PositionHistory parentHistory = tree_[index].history;
    for (std::size_t i = 0; i < moveCount; ++i) {
        Node child;
        child.history = parentHistory;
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
            // First touch of this node's board: materialize it (copy parent
            // board + play the move) before movegen/terminal/encoding use.
            Board& leafBoard = boardOf(node);
            leaf.legal = legalMoves(leafBoard);
            const TerminalStatus status = terminalStatus(leafBoard, leaf.legal);
            if (status.isTerminal) {
                tree_[node].terminal = true;
                tree_[node].terminalValue = static_cast<float>(status.resultForSideToMove);
                markTerminalProven(node, status);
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
        request.board = &boardOf(leaf.node);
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
            value = leaf.terminalValue;  // undiscounted ±1/0 reward (§4.4)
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
            // Bottom-up proof recomputation along the backed-up path: the
            // walk visits the leaf first, so children are always recomputed
            // before their parents. Pure function of completed backups.
            recomputeProven(current);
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
        // Move projection of the child node's proven state (child Loss <=>
        // the move wins for the root mover), distance in plies from the root.
        switch (child.proven) {
            case Proven::Loss:
                s.proven = Proven::Win;
                s.provenDist = cappedDist(static_cast<std::uint32_t>(child.provenDist) + 1);
                break;
            case Proven::Win:
                s.proven = Proven::Loss;
                s.provenDist = cappedDist(static_cast<std::uint32_t>(child.provenDist) + 1);
                break;
            case Proven::Draw:
                s.proven = Proven::Draw;
                s.provenDist = 0;
                break;
            case Proven::Unknown:
                s.proven = Proven::Unknown;
                s.provenDist = 0;
                break;
        }
        stats.push_back(s);
    }
    return stats;
}

Move MCTS::bestMove() const {
    if (root_ < 0) {
        return Move(Move::NO_MOVE);
    }
    const Node& root = tree_[root_];
    // Lexicographic proven ordering on the root-move projection (child Loss
    // is a WINNING move, child Win a LOSING move, child Draw a DRAW move):
    // WINNING min-dist > DRAW most-visits > UNKNOWN most-visits >
    // LOSING max-dist. Ties: visits, then prior, then child order.
    const auto moveClass = [](const Node& child) {
        switch (child.proven) {
            case Proven::Loss:
                return 0;  // winning move
            case Proven::Draw:
                return 1;
            case Proven::Unknown:
                return 2;
            case Proven::Win:
                return 3;  // losing move
        }
        return 2;
    };
    const auto isBetter = [&](const Node& candidate, const Node& currentBest) {
        const int candidateClass = moveClass(candidate);
        const int bestClass = moveClass(currentBest);
        if (candidateClass != bestClass) {
            return candidateClass < bestClass;
        }
        if (candidateClass == 0 &&
            candidate.provenDist != currentBest.provenDist) {
            return candidate.provenDist < currentBest.provenDist;  // faster mate
        }
        if (candidateClass == 3 &&
            candidate.provenDist != currentBest.provenDist) {
            return candidate.provenDist > currentBest.provenDist;  // delay the mate
        }
        if (candidate.visits != currentBest.visits) {
            return candidate.visits > currentBest.visits;
        }
        return candidate.prior > currentBest.prior;
    };

    int bestChild = -1;
    for (const int childIndex : root.children) {
        if (bestChild < 0) {
            bestChild = childIndex;
            continue;
        }
        if (isBetter(tree_[childIndex], tree_[bestChild])) {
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

    // Proof-adjusted support (shared with the recorded policy target via
    // adjustedWeights in encoding.cpp): sampling happens only inside the
    // selected proven class. With visits present the weights are
    // visits^(1/T); a visit-less class falls back to its priors/equal split.
    const std::vector<RootChildStats> stats = rootStats();
    std::vector<MoveVisit> moveVisits;
    moveVisits.reserve(stats.size());
    for (const RootChildStats& s : stats) {
        MoveVisit mv;
        mv.move = s.move;
        mv.visits = s.visits;
        mv.prior = s.prior;
        mv.proven = s.proven;
        mv.provenDist = s.provenDist;
        moveVisits.push_back(mv);
    }
    const std::vector<double> adjusted = adjustedWeights(moveVisits);
    double supportVisits = 0.0;
    for (std::size_t i = 0; i < adjusted.size(); ++i) {
        if (adjusted[i] > 0.0) {
            supportVisits += static_cast<double>(stats[i].visits);
        }
    }

    const double inverseTemperature = 1.0 / static_cast<double>(temperature);
    std::vector<double> weights;
    weights.reserve(root.children.size());
    double total = 0.0;
    for (std::size_t i = 0; i < stats.size(); ++i) {
        double w = 0.0;
        if (adjusted[i] > 0.0) {
            if (supportVisits > 0.0) {
                w = std::pow(static_cast<double>(stats[i].visits), inverseTemperature);
            } else {
                w = adjusted[i];  // priors among UNKNOWN, else equal split
            }
        }
        if (!std::isfinite(w) || w < 0.0) {
            w = 0.0;
        }
        weights.push_back(w);
        total += w;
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

void MCTS::compactTree() {
    if (root_ < 0 || tree_.empty()) {
        return;
    }
    // Collect the live subtree (root first so it lands at index 0).
    std::vector<int> order;
    order.reserve(tree_.size());
    std::vector<int> remap(tree_.size(), -1);
    std::vector<int> stack{root_};
    while (!stack.empty()) {
        const int index = stack.back();
        stack.pop_back();
        if (remap[index] != -1) {
            continue;
        }
        remap[index] = static_cast<int>(order.size());
        order.push_back(index);
        for (const int child : tree_[index].children) {
            stack.push_back(child);
        }
    }
    if (order.size() == tree_.size()) {
        return;  // nothing dead to reclaim
    }
    std::deque<Node> compacted;
    for (const int oldIndex : order) {
        Node node = std::move(tree_[oldIndex]);
        node.parent = node.parent >= 0 ? remap[node.parent] : -1;
        for (int& child : node.children) {
            child = remap[child];
        }
        compacted.push_back(std::move(node));
    }
    tree_ = std::move(compacted);
    root_ = 0;
}

bool MCTS::advanceRoot(Move move) {
    if (root_ < 0) {
        return false;
    }
    for (const int childIndex : tree_[root_].children) {
        if (tree_[childIndex].move == move) {
            // The new root must own a real board (its descendants materialize
            // from it); do this before severing the parent link.
            ensureBoard(childIndex);
            tree_[childIndex].parent = -1;
            root_ = childIndex;
            // Reclaim dead branches periodically: without this the deque
            // grows by ~visits*children nodes every ply for the whole game
            // (hundreds of MB per long game thread at 256 visits).
            if (tree_.size() > 200000) {
                compactTree();
            }
            return true;
        }
    }
    return false;
}

}  // namespace chessgo
