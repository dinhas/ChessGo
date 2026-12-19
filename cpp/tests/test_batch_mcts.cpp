#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/mcts.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace batch_detail {

class RecordingBatchEvaluator final : public BatchedEvaluator {
   public:
    explicit RecordingBatchEvaluator(float value = 0.0f) : value_(value) {}

    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override {
        batchSizes.push_back(requests.size());
        totalRequests += static_cast<int>(requests.size());
        std::vector<Evaluation> evaluations;
        evaluations.reserve(requests.size());
        for (const EvaluationRequest& request : requests) {
            Evaluation evaluation;
            evaluation.value = value_;
            const std::size_t moveCount = request.legal != nullptr ? request.legal->size() : 0;
            evaluation.policy.assign(moveCount, 1.0f);
            evaluations.push_back(std::move(evaluation));
        }
        return evaluations;
    }

    void resetCounters() const {
        batchSizes.clear();
        totalRequests = 0;
    }

    mutable std::vector<std::size_t> batchSizes;
    mutable int totalRequests = 0;

   private:
    float value_;
};

class WrongCountEvaluator final : public BatchedEvaluator {
   public:
    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>&) const override { return {}; }
};

const RootChildStats* findStat(const std::vector<RootChildStats>& stats, Move move) {
    for (const RootChildStats& stat : stats) {
        if (stat.move == move) {
            return &stat;
        }
    }
    return nullptr;
}

double sumVisits(const std::vector<RootChildStats>& stats) {
    double total = 0.0;
    for (const RootChildStats& stat : stats) {
        total += stat.visits;
    }
    return total;
}

double sumPriors(const std::vector<RootChildStats>& stats) {
    double total = 0.0;
    for (const RootChildStats& stat : stats) {
        total += stat.prior;
    }
    return total;
}

bool sameStats(const std::vector<RootChildStats>& a, const std::vector<RootChildStats>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].move != b[i].move || a[i].visits != b[i].visits) {
            return false;
        }
        if (std::fabs(a[i].prior - b[i].prior) > 1e-9 || std::fabs(a[i].q - b[i].q) > 1e-9) {
            return false;
        }
    }
    return true;
}

}  // namespace batch_detail

TEST(batched_mcts_startpos_visits_batches_and_reproducibility) {
    batch_detail::RecordingBatchEvaluator evaluator(0.0f);
    MCTS a(evaluator);
    MCTS b(evaluator);
    a.seed(42);
    b.seed(42);
    // Root expansion is one single-position evaluation per MCTS instance.
    evaluator.resetCounters();
    a.reset();
    REQUIRE(evaluator.batchSizes.size() == 1);
    CHECK_EQ(evaluator.batchSizes[0], static_cast<std::size_t>(1));
    CHECK_EQ(evaluator.totalRequests, 1);
    evaluator.resetCounters();
    b.reset();
    REQUIRE(evaluator.batchSizes.size() == 1);
    CHECK_EQ(evaluator.batchSizes[0], static_cast<std::size_t>(1));
    evaluator.resetCounters();

    a.searchBatched(100, 8);
    CHECK_EQ(a.rootVisits(), 100);
    auto stats = a.rootStats();
    REQUIRE(stats.size() == 20);
    CHECK_NEAR(batch_detail::sumVisits(stats), 100.0, 0.0);
    CHECK_NEAR(batch_detail::sumPriors(stats), 1.0, 1e-5);
    for (const RootChildStats& stat : stats) {
        CHECK(stat.visits >= 0);
        CHECK(stat.q >= -1.0 - 1e-9 && stat.q <= 1.0 + 1e-9);
    }

    // ceil(100 / 8) = 13 batched calls, the first full at size 8, the last at size 4.
    REQUIRE(evaluator.batchSizes.size() == 13);
    CHECK_EQ(evaluator.batchSizes.front(), static_cast<std::size_t>(8));
    CHECK_EQ(evaluator.batchSizes.back(), static_cast<std::size_t>(4));
    for (const std::size_t size : evaluator.batchSizes) {
        CHECK(size >= 1 && size <= 8);
    }
    CHECK(evaluator.totalRequests >= 13);
    CHECK(evaluator.totalRequests <= 100);

    // Batched search is deterministic without RNG use (no noise / sampling).
    evaluator.resetCounters();
    b.searchBatched(100, 8);
    CHECK_EQ(b.rootVisits(), 100);
    CHECK(batch_detail::sameStats(stats, b.rootStats()));
    REQUIRE(evaluator.batchSizes.size() == 13);
    CHECK_EQ(evaluator.batchSizes.front(), static_cast<std::size_t>(8));
    CHECK_EQ(evaluator.batchSizes.back(), static_cast<std::size_t>(4));

    // Multiple small batches accumulate correctly.
    a.searchBatched(17, 5);
    CHECK_EQ(a.rootVisits(), 117);
    CHECK_NEAR(batch_detail::sumVisits(a.rootStats()), 117.0, 0.0);
}

TEST(batched_mcts_matches_synchronous_batch_of_one) {
    batch_detail::RecordingBatchEvaluator evaluator(0.0f);
    MCTS sync(evaluator);
    MCTS one(evaluator);
    sync.seed(7);
    one.seed(7);
    sync.reset();
    one.reset();
    sync.search(60);
    one.searchBatched(60, 1);
    CHECK_EQ(sync.rootVisits(), 60);
    CHECK_EQ(one.rootVisits(), 60);
    CHECK(batch_detail::sameStats(sync.rootStats(), one.rootStats()));
    CHECK(sync.bestMove() == one.bestMove());
    CHECK_NEAR(sync.rootValue(), one.rootValue(), 1e-12);
}

TEST(batched_mcts_forced_move_dedupes_with_virtual_loss_and_flips_perspective) {
    // Exactly one legal move (Kxg2) and a value of +0.25 for the side to move there.
    Board board = boardFromFen("7k/8/8/8/8/8/P5q1/7K w - - 0 1");
    const std::vector<Move> legal = legalMoves(board);
    REQUIRE(legal.size() == 1);
    const Move onlyMove = legal[0];

    batch_detail::RecordingBatchEvaluator evaluator(0.25f);
    MCTS mcts(evaluator);
    mcts.reset(board);
    REQUIRE(evaluator.batchSizes.size() == 1);  // root expansion
    evaluator.resetCounters();

    // All eight collected leaves hit the same unexpanded child; it is evaluated
    // once and backed up once (duplicate leaves in one pass are deduped, so
    // their virtual loss is removed without a second backup of the same
    // evaluation). searchBatched() loops until the requested visit count is
    // actually reached.
    mcts.simulateBatch(8);
    CHECK_EQ(mcts.rootVisits(), 1);
    REQUIRE(evaluator.batchSizes.size() == 1);
    CHECK_EQ(evaluator.batchSizes[0], static_cast<std::size_t>(1));
    auto stats = mcts.rootStats();
    REQUIRE(stats.size() == 1);
    CHECK_EQ(stats[0].visits, 1);
    CHECK_NEAR(stats[0].prior, 1.0, 1e-6);
    CHECK_NEAR(stats[0].q, -0.25, 1e-9);
    CHECK_NEAR(mcts.rootValue(), -0.25, 1e-9);
    CHECK(mcts.bestMove() == onlyMove);

    // Re-rooting at the forced child makes +0.25 the root value and exposes the
    // opponent's three king moves from the expansion already performed.
    REQUIRE(mcts.advanceRoot(onlyMove));
    CHECK_EQ(mcts.rootVisits(), 1);
    CHECK_NEAR(mcts.rootValue(), 0.25, 1e-9);
    const auto reused = mcts.rootStats();
    CHECK_EQ(reused.size(), static_cast<std::size_t>(3));
    for (const RootChildStats& stat : reused) {
        CHECK_EQ(stat.visits, 0);
    }
}

TEST(batched_mcts_terminal_mate_leaf_and_value_bounds) {
    batch_detail::RecordingBatchEvaluator evaluator(0.0f);
    MCTS mcts(evaluator);
    mcts.seed(1234);
    mcts.reset("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1");
    const Move mate = Game::uciToMove(mcts.rootBoard(), "a1a8");
    REQUIRE(mate != Move(Move::NO_MOVE));
    evaluator.resetCounters();

    mcts.searchBatched(200, 8);
    CHECK_EQ(mcts.rootVisits(), 200);
    const auto stats = mcts.rootStats();
    CHECK_NEAR(batch_detail::sumVisits(stats), 200.0, 0.0);
    CHECK_NEAR(batch_detail::sumPriors(stats), 1.0, 1e-5);
    REQUIRE(!evaluator.batchSizes.empty());
    bool sawMultiRequestBatch = false;
    for (const std::size_t size : evaluator.batchSizes) {
        CHECK(size >= 1 && size <= 8);
        if (size >= 2) {
            sawMultiRequestBatch = true;
        }
    }
    CHECK(sawMultiRequestBatch);

    const RootChildStats* mateStat = batch_detail::findStat(stats, mate);
    REQUIRE(mateStat != nullptr);
    // Virtual loss deliberately spreads the 8 in-flight leaves of a batch across
    // different root moves, so the mate is selected about once per batch rather
    // than monopolising every simulation (batch-of-one is covered by test_mcts).
    CHECK(mateStat->visits > 10);
    CHECK_NEAR(mateStat->q, 1.0, 1e-9);  // terminal child is -1 for Black, negated for White
    for (const RootChildStats& stat : stats) {
        if (stat.move != mate) {
            CHECK(stat.visits < mateStat->visits);
        }
        CHECK(stat.q >= -1.0 - 1e-9 && stat.q <= 1.0 + 1e-9);
    }
    CHECK(mcts.bestMove() == mate);
    CHECK(mcts.rootValue() > 0.05);
    CHECK(mcts.rootValue() <= 1.0 + 1e-9);
}

TEST(batched_mcts_argument_edge_cases_and_errors) {
    batch_detail::RecordingBatchEvaluator evaluator(0.0f);
    MCTS mcts(evaluator);
    mcts.seed(9);
    mcts.reset();

    mcts.simulateBatch(0);
    mcts.simulateBatch(-4);
    mcts.searchBatched(0, 8);
    CHECK_EQ(mcts.rootVisits(), 0);

    // Non-positive batch size falls back to batch-of-one in searchBatched().
    mcts.searchBatched(17, 0);
    CHECK_EQ(mcts.rootVisits(), 17);
    CHECK_NEAR(batch_detail::sumVisits(mcts.rootStats()), 17.0, 0.0);

    // More requested batch leaves than remaining simulations are clamped.
    MCTS capped(evaluator);
    capped.seed(10);
    capped.reset();
    capped.searchBatched(3, 64);
    CHECK_EQ(capped.rootVisits(), 3);
    CHECK_NEAR(batch_detail::sumVisits(capped.rootStats()), 3.0, 0.0);

    // Terminal roots never evaluate or accrue visits through the batched API.
    batch_detail::RecordingBatchEvaluator terminalEvaluator(0.0f);
    MCTS terminal(terminalEvaluator);
    terminal.reset("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(terminal.isRootTerminal());
    CHECK_EQ(terminalEvaluator.batchSizes.size(), static_cast<std::size_t>(0));
    terminal.searchBatched(64, 8);
    CHECK_EQ(terminal.rootVisits(), 0);
    CHECK_EQ(terminalEvaluator.batchSizes.size(), static_cast<std::size_t>(0));

    // An evaluator returning the wrong batch cardinality is rejected.
    batch_detail::WrongCountEvaluator wrong;
    MCTS broken(wrong);
    CHECK_THROWS_AS(broken.reset(), std::runtime_error);
}

TEST(batched_mcts_reroot_reuses_subtree_then_continues_batched_search) {
    batch_detail::RecordingBatchEvaluator evaluator(0.0f);
    MCTS mcts(evaluator);
    mcts.seed(31415);
    mcts.reset();
    mcts.searchBatched(120, 8);

    const Move best = mcts.bestMove();
    const auto before = mcts.rootStats();
    const RootChildStats* bestBefore = batch_detail::findStat(before, best);
    REQUIRE(bestBefore != nullptr);
    REQUIRE(bestBefore->visits > 0);
    const int expectedVisits = bestBefore->visits;
    const double expectedQ = bestBefore->q;

    Board expectedBoard = mcts.rootBoard();
    expectedBoard.makeMove<true>(best);
    REQUIRE(mcts.advanceRoot(best));
    CHECK_EQ(mcts.rootBoard().getFen(), expectedBoard.getFen());
    CHECK_EQ(mcts.rootVisits(), expectedVisits);
    CHECK_NEAR(mcts.rootValue(), -expectedQ, 1e-9);
    auto reused = mcts.rootStats();
    CHECK_EQ(reused.size(), legalMoves(expectedBoard).size());
    CHECK_NEAR(batch_detail::sumPriors(reused), 1.0, 1e-5);
    CHECK_NEAR(batch_detail::sumVisits(reused), static_cast<double>(expectedVisits - 1), 0.0);

    mcts.searchBatched(50, 8);
    CHECK_EQ(mcts.rootVisits(), expectedVisits + 50);
    reused = mcts.rootStats();
    CHECK_NEAR(batch_detail::sumVisits(reused), static_cast<double>(expectedVisits + 50 - 1), 0.0);
    CHECK_NEAR(batch_detail::sumPriors(reused), 1.0, 1e-5);
    for (const RootChildStats& stat : reused) {
        CHECK(stat.visits >= 0);
        CHECK(stat.q >= -1.0 - 1e-9 && stat.q <= 1.0 + 1e-9);
    }
    std::mt19937_64 rng(3);
    CHECK(mcts.sampleMove(0.5f, rng) != Move(Move::NO_MOVE));
}

}  // namespace chessgo::test
