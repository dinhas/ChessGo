#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <string_view>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"

namespace chessgo {

struct MctsConfig {
    // PUCT exploration constant: score = Q(s,a) + c * P(s,a) * sqrt(N(s)+1) / (1 + N(s,a)).
    float cPuct = 1.5f;
    // First-play urgency for unvisited children. When fpuReduction > 0 an
    // unvisited child's Q (parent perspective) is parentMeanQ - fpuReduction
    // (clamped to [-1, 1]); otherwise fpuValue is its absolute Q. The default
    // reduction (0.15) treats never-played children as slightly worse than
    // the parent estimate instead of neutral.
    float fpuReduction = 0.15f;
    float fpuValue = 0.0f;
    // NOTE (docs/rl-v3-design.md §4.4): there is deliberately no scalar mate
    // discount. Terminal values back up undiscounted (pure ±1/0 reward) and
    // mate ordering is lexicographic via proven states (see Node/Proven):
    // fastest proven mate wins, slowest proven loss is delayed, proven draws
    // beat unproven lines, and provably-losing moves are never selected while
    // any DRAW/UNKNOWN alternative exists.
    // Dirichlet root noise for self-play exploration (used by addDirichletNoise()).
    float dirichletAlpha = 0.3f;
    float dirichletEpsilon = 0.25f;
};

// Statistics for one root move, safe to read from outside the tree.
struct RootChildStats {
    Move move = Move(Move::NO_MOVE);
    int visits = 0;
    double prior = 0.0;  // normalized policy prior, including any root Dirichlet noise
    double q = 0.0;      // mean backed-up value from the ROOT side-to-move perspective (0 if unvisited)
    // Proven outcome of this move from the ROOT mover's perspective (the move
    // projection of the child node's proven state): Win = this move forces
    // mate for the mover, Loss = mated against best defence, Draw = proven
    // drawn, Unknown = unproven within the current search.
    Proven proven = Proven::Unknown;
    // Plies from the root to the proven mate (witness distance: the distance
    // of the proof actually discovered, not necessarily optimal DTM in the
    // winning case). 0 unless proven is Win/Loss.
    std::uint16_t provenDist = 0;
};

// PUCT Monte-Carlo tree search (AlphaZero-style).
//
// Conventions:
//  * Every node stores visits (N) and value_sum (W) from the perspective of the
//    side to move at that node. Its mean value is W/N.
//  * Selecting among children negates the child's mean value (the opponent moves
//    next) and adds the PUCT exploration term.
//  * Terminal nodes store +1 (checkmate for the opponent / side to move wins),
//    0 (draw), or -1 (side to move is checkmated) and are never expanded.
//  * A node is evaluated once when first reached ("expanded"): the evaluator's
//    value is backed up through the path and its policy becomes the children's
//    priors. Unvisited children use first-play urgency (see MctsConfig)
//    instead of a neutral Q = 0. Within one batched pass duplicate leaf
//    paths share a single evaluation collected via a node->request map;
//    each distinct node is expanded and backed up at most once.
//  * Root is expanded on reset(); its own evaluation value is represented by its
//    children's priors and is not stored as a visit (root.visits == 0 initially).
//
// The tree is a std::deque<Node>; nodes are referenced by index, so references
// into the deque stay valid when new children are appended.
//
// simulateBatch() collects several leaves per inference call using virtual loss
// and a batched evaluator. simulate() is the batch-of-one special case, so the
// Phase 1 behaviour and tests remain valid.
class MCTS {
   public:
    explicit MCTS(const Evaluator& evaluator, MctsConfig config = {});
    explicit MCTS(const BatchedEvaluator& evaluator, MctsConfig config = {});

    // Discards the tree and starts from the given position. The board's move
    // history (for repetition detection) is preserved when a Board is passed.
    void reset(const Board& board);
    // Same, but with an explicit 4-ply history for the legacy encoder. The
    // history is expected to contain the current board as its newest snapshot;
    // an empty history is filled with the board. Current-featureset evaluators
    // ignore it, so callers may always pass the real game history.
    void reset(const Board& board, const PositionHistory& history);
    void reset(std::string_view fen = kStartFen);

    void seed(std::uint64_t seed) noexcept { rng_.seed(seed); }

    // Runs one PUCT simulation (no-op if the root is terminal).
    void simulate();
    // Runs `simulations` PUCT simulations (no-op if the root is terminal).
    void search(int simulations);
    // Collects up to `batchSize` leaves, evaluates them in one call and backs
    // them up. Virtual loss keeps the collected leaves diverse.
    void simulateBatch(int batchSize);
    // Convenience loop around simulateBatch().
    void searchBatched(int simulations, int batchSize);

    const Board& rootBoard() const;
    bool isRootTerminal() const;
    int rootVisits() const;
    // Mean backed-up value at the root from the root side-to-move perspective.
    double rootValue() const;

    std::vector<RootChildStats> rootStats() const;
    // Lexicographic proven ordering (docs/rl-v3-design.md §4.1): shortest
    // proven-WINNING mate > proven-DRAW (most visits, tie prior) > UNKNOWN
    // (most visits, tie prior) > longest-delaying proven-LOSING move.
    // Returns Move::NO_MOVE if the root is terminal or has no children.
    Move bestMove() const;
    // Samples a root move from the same proof-adjusted support as the policy
    // target: with probability proportional to visits^(1/temperature) inside
    // the selected proven class (prior/equal fallback when the class has no
    // visits). temperature <= 1e-3 plays bestMove().
    // Uses the caller-provided RNG so sampling streams are independently reproducible.
    Move sampleMove(float temperature, std::mt19937_64& rng) const;

    // Adds Dirichlet noise to the root children's priors (AlphaZero self-play):
    // P'(a) = (1 - eps) * P(a) + eps * Dirichlet(alpha).
    void addDirichletNoise();

    // Re-roots the tree at the child reached by `move` (tree reuse between moves of
    // a game). Existing statistics in the subtree are preserved. Returns false if
    // `move` is not one of the root children. Note: the new root's visit count
    // includes the historical simulation that first expanded it as a leaf, which was
    // not attributed to any of its children, so child visits may sum to rootVisits-1.
    bool advanceRoot(Move move);

   private:
    struct Node {
        // Lazily materialized: a node only owns a real Board after
        // ensureBoard() runs (when the node is first descended into, becomes
        // a leaf, or becomes the root). Expanding a node creates ~35 child
        // nodes, almost all never visited; eagerly copying a Board (with its
        // heap-allocated repetition history) into every child cost an
        // allocation + deep copy per child for no benefit. Unmaterialized
        // children carry only their move/prior/history snapshot ring.
        std::optional<Board> board;
        PositionHistory history;
        Move move = Move(Move::NO_MOVE);  // move that led to this node from its parent
        int parent = -1;
        std::vector<int> children;  // indices into tree_
        float prior = 0.0f;         // P(parent -> this)
        double valueSum = 0.0;      // from this node's side-to-move perspective
        int visits = 0;
        int virtualLoss = 0;        // in-flight simulations during batched collection
        bool expanded = false;      // children materialized
        bool terminal = false;
        float terminalValue = 0.0f; // this node's side-to-move perspective
        // Proven outcome from THIS node's side-to-move perspective and the
        // witness mate distance in plies from this node (Win/Loss only).
        // Recomputed bottom-up from children after every backup; a pure
        // function of completed backups, never of virtual loss.
        Proven proven = Proven::Unknown;
        std::uint16_t provenDist = 0;

        double meanValue() const noexcept { return visits > 0 ? valueSum / static_cast<double>(visits) : 0.0; }
    };

    // Marks a terminal node proven from its TerminalStatus: checkmate is a
    // Loss (distance 0) for the side to move; every other terminal (priority
    // per game.cpp: stalemate, fifty-move, insufficient material, threefold)
    // is a proven Draw.
    void markTerminalProven(int index, const TerminalStatus& status);
    // Recomputes `index`'s proven state from its children's proven states
    // (docs/rl-v3-design.md §4.1 recurrence). Unexpanded/childless nodes and
    // nodes with any unproven child that is not covered by a winning child
    // stay Unknown. Idempotent; only ever strengthens within one search.
    void recomputeProven(int index);

    int selectChild(int parent) const;
    // Materializes node's board (recursively materializing ancestors first)
    // by copying the parent board and playing node's move, then pushes the
    // resulting snapshot onto node's history ring. No-op when already done.
    // Invariant: the root is always materialized (reset/advanceRoot).
    void ensureBoard(int index);
    Board& boardOf(int index);
    const Board& boardOf(int index) const;
    // Rebuilds tree_ keeping only the current root's subtree (dead branches
    // abandoned by advanceRoot otherwise accumulate for the whole game:
    // at 256 visits a long game retains ~10^5-10^6 nodes). Exact subtree
    // preservation — statistics, priors, proven states and boards carry
    // over unchanged; only indices are remapped.
    void compactTree();
    // Expands `index` (or marks it terminal) and returns the position's value from
    // its side-to-move perspective.
    float expand(int index);
    void expandNode(int index, const Evaluation& evaluation, const std::vector<Move>& legal);

    const BatchedEvaluator* evaluator_ = nullptr;
    std::optional<SingleEvaluatorAdapter> adapter_;
    MctsConfig config_;
    std::deque<Node> tree_;
    int root_ = -1;
    std::mt19937_64 rng_{0xC0FFEEULL};
};

}  // namespace chessgo
