#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chessgo/evaluator.hpp"
#include "chessgo/game.hpp"
#include "chessgo/mcts.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace mcts_detail {

class ScriptedEvaluator final : public Evaluator {
   public:
    ScriptedEvaluator(float value, std::vector<float> policy) : value_(value), policy_(std::move(policy)) {}

    Evaluation evaluate(const Board&, const std::vector<Move>&) const override {
        Evaluation result;
        result.value = value_;
        result.policy = policy_;
        return result;
    }

   private:
    float value_;
    std::vector<float> policy_;
};

// Stub evaluator that spots mate-in-1: value +0.5 for the side to move when
// a mating move exists, and a policy that strongly favours the mating move.
// The moderate value keeps PUCT revisiting "mated threat" children (instead
// of starving them after one visit), so the mate proof is actually reached.
// Deterministic guidance lets tests prove lines without huge visit counts.
class MateInOneEvaluator final : public Evaluator {
   public:
    Evaluation evaluate(const Board& board, const std::vector<Move>& legal) const override {
        Evaluation result;
        result.policy.assign(legal.size(), 1.0f);
        for (std::size_t i = 0; i < legal.size(); ++i) {
            Board child = board;
            child.makeMove<true>(legal[i]);
            if (legalMoves(child).empty() && child.inCheck()) {
                result.policy[i] = 100.0f;
                result.value = 0.5f;
            }
        }
        return result;
    }
};

double sumVisits(const std::vector<RootChildStats>& stats) {
    double total = 0.0;
    for (const RootChildStats& s : stats) {
        total += s.visits;
    }
    return total;
}

double sumPriors(const std::vector<RootChildStats>& stats) {
    double total = 0.0;
    for (const RootChildStats& s : stats) {
        total += s.prior;
    }
    return total;
}

const RootChildStats* findStat(const std::vector<RootChildStats>& stats, Move move) {
    for (const RootChildStats& s : stats) {
        if (s.move == move) {
            return &s;
        }
    }
    return nullptr;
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

}  // namespace mcts_detail

TEST(mcts_uninitialized_is_safe) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    CHECK_EQ(mcts.rootVisits(), 0);
    CHECK_EQ(mcts.rootValue(), 0.0);
    CHECK(!mcts.isRootTerminal());
    CHECK(mcts.rootStats().empty());
    CHECK(mcts.bestMove() == Move(Move::NO_MOVE));
    std::mt19937_64 rng(1);
    CHECK(mcts.sampleMove(1.0f, rng) == Move(Move::NO_MOVE));
    CHECK(!mcts.advanceRoot(Move(Move::NO_MOVE)));
    CHECK_NOTHROW(mcts.addDirichletNoise());
    CHECK_NOTHROW(mcts.search(10));  // no-op without a position
    CHECK_THROWS_AS(mcts.rootBoard(), std::logic_error);
}

TEST(mcts_mate_in_one_found_by_uniform_search) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(1234);
    mcts.reset("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1");
    const Board& root = mcts.rootBoard();
    const Move mate = Game::uciToMove(root, "a1a8");
    REQUIRE(mate != Move(Move::NO_MOVE));

    CHECK(!mcts.isRootTerminal());
    CHECK_EQ(mcts.rootVisits(), 0);
    auto initial = mcts.rootStats();
    CHECK_EQ(initial.size(), legalMoves(root).size());
    CHECK_NEAR(mcts_detail::sumPriors(initial), 1.0, 1e-5);
    for (const RootChildStats& s : initial) {
        CHECK_EQ(s.visits, 0);
        CHECK_NEAR(s.prior, 1.0 / static_cast<double>(initial.size()), 1e-6);
    }

    mcts.search(300);
    CHECK_EQ(mcts.rootVisits(), 300);
    const auto stats = mcts.rootStats();
    CHECK_NEAR(mcts_detail::sumVisits(stats), 300.0, 0.0);
    CHECK_NEAR(mcts_detail::sumPriors(stats), 1.0, 1e-5);

    const RootChildStats* mateStat = mcts_detail::findStat(stats, mate);
    REQUIRE(mateStat != nullptr);
    CHECK(mateStat->visits > 100);
    for (const RootChildStats& s : stats) {
        if (s.move != mate) {
            CHECK(s.visits < mateStat->visits);
        }
        CHECK(s.q >= -1.0 - 1e-9 && s.q <= 1.0 + 1e-9);
    }
    CHECK(mcts.bestMove() == mate);
    CHECK(mcts.rootValue() > 0.25);
    CHECK(mcts.rootValue() <= 1.0 + 1e-9);

    std::mt19937_64 rng(99);
    CHECK(mcts.sampleMove(0.0f, rng) == mate);
    CHECK(mcts.sampleMove(0.0009f, rng) == mate);

    // Advancing into the mating move yields a terminal root with value -1 for the
    // checkmated side and no searchable moves.
    const int mateVisits = mateStat->visits;
    REQUIRE(mcts.advanceRoot(mate));
    CHECK(mcts.isRootTerminal());
    CHECK_EQ(mcts.rootVisits(), mateVisits);
    CHECK_NEAR(mcts.rootValue(), -1.0, 1e-9);
    CHECK(mcts.rootStats().empty());
    CHECK(mcts.bestMove() == Move(Move::NO_MOVE));
    CHECK(mcts.sampleMove(1.0f, rng) == Move(Move::NO_MOVE));
    mcts.simulate();
    mcts.search(20);
    CHECK_EQ(mcts.rootVisits(), mateVisits);
}

TEST(mcts_proven_mate_in_one_undiscounted_and_beats_stub_value) {
    // Mate-in-one position from mcts_mate_in_one_found_by_uniform_search.
    // The reward is pure ±1/0 (no mate discount, §4.4): the mating child's
    // backed-up Q (root perspective) is ~+1, the child is proven WINNING at
    // distance 1, and a proven mate beats every unproven line even when the
    // stub evaluator claims +0.999 for non-terminal positions.
    UniformEvaluator evaluator;
    const std::string fen = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1";
    {
        MCTS mcts(evaluator);
        mcts.seed(1234);
        mcts.reset(fen);
        const Move mate = Game::uciToMove(mcts.rootBoard(), "a1a8");
        REQUIRE(mate != Move(Move::NO_MOVE));
        mcts.search(300);
        CHECK(mcts.bestMove() == mate);
        const auto stats = mcts.rootStats();
        const RootChildStats* mateStat = mcts_detail::findStat(stats, mate);
        REQUIRE(mateStat != nullptr);
        CHECK(mateStat->proven == Proven::Win);
        CHECK_EQ(mateStat->provenDist, static_cast<std::uint16_t>(1));
        CHECK(mateStat->q > 0.9);
    }
    {
        // Every non-terminal leaf claims +0.999 for the side to move there,
        // which would outbid a discounted mate; lexicographic proven ordering
        // must still pick (and target) the mate move exclusively.
        mcts_detail::ScriptedEvaluator optimistic(0.999f, {});
        MCTS mcts(optimistic);
        mcts.seed(7);
        mcts.reset(fen);
        const Move mate = Game::uciToMove(mcts.rootBoard(), "a1a8");
        REQUIRE(mate != Move(Move::NO_MOVE));
        mcts.searchBatched(300, 4);
        CHECK(mcts.bestMove() == mate);
        const auto stats = mcts.rootStats();
        const RootChildStats* mateStat = mcts_detail::findStat(stats, mate);
        REQUIRE(mateStat != nullptr);
        CHECK(mateStat->proven == Proven::Win);
        std::vector<MoveVisit> visits;
        for (const RootChildStats& s : stats) {
            MoveVisit mv;
            mv.move = s.move;
            mv.visits = s.visits;
            mv.prior = s.prior;
            mv.proven = s.proven;
            mv.provenDist = s.provenDist;
            visits.push_back(mv);
        }
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 4);
        REQUIRE(target.size() == 4);
        CHECK_EQ(target[0].index, policyIndex(mate, Color::WHITE));
        CHECK_EQ(target[0].probability, static_cast<std::uint16_t>(65535));
        for (std::size_t i = 1; i < target.size(); ++i) {
            CHECK_EQ(target[i].probability, static_cast<std::uint16_t>(0));
        }
        std::mt19937_64 rng(3);
        for (int i = 0; i < 50; ++i) {
            CHECK(mcts.sampleMove(1.0f, rng) == mate);
        }
    }
}

TEST(mcts_proven_unknown_beats_proven_losing) {
    // Scholar's-mate threat: Black to move must defend f7 (e.g. ...Qe7);
    // every undefended move is provably mated by Qxf7#. With a mate-spotting
    // stub evaluator as Black's opponent model, search proves several root
    // children LOSING. The root must never choose/target/sample them while
    // unproven defences exist — however they were visited.
    mcts_detail::MateInOneEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(42);
    mcts.reset("r1bqkb1r/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3");
    const Move defence = Game::uciToMove(mcts.rootBoard(), "d8e7");
    REQUIRE(defence != Move(Move::NO_MOVE));

    mcts.search(600);
    const auto stats = mcts.rootStats();
    int provenLosing = 0;
    std::set<uint16_t> losingMoves;
    for (const RootChildStats& s : stats) {
        if (s.proven == Proven::Loss) {
            ++provenLosing;
            losingMoves.insert(s.move.move());
        }
    }
    CHECK(provenLosing >= 1);
    const RootChildStats* defenceStat = mcts_detail::findStat(stats, defence);
    REQUIRE(defenceStat != nullptr);
    CHECK(defenceStat->proven != Proven::Loss);
    CHECK(losingMoves.count(mcts.bestMove().move()) == 0);

    std::vector<MoveVisit> visits;
    for (const RootChildStats& s : stats) {
        MoveVisit mv;
        mv.move = s.move;
        mv.visits = s.visits;
        mv.prior = s.prior;
        mv.proven = s.proven;
        mv.provenDist = s.provenDist;
        visits.push_back(mv);
    }
    const std::vector<double> weights = adjustedWeights(visits);
    for (std::size_t i = 0; i < stats.size(); ++i) {
        if (stats[i].proven == Proven::Loss) {
            CHECK_EQ(weights[i], 0.0);
        }
    }
    std::mt19937_64 rng(9);
    for (int i = 0; i < 200; ++i) {
        CHECK(losingMoves.count(mcts.sampleMove(1.0f, rng).move()) == 0);
    }
}

TEST(mcts_proven_history_precondition_and_clock_priority) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(5);

    // Knight-shuffle cycle twice: the third occurrence of the start position
    // is a threefold terminal. A board copied out of the Game (and into the
    // search root) must retain its repetition history (§4.1 precondition).
    Game game;
    for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"}) {
        REQUIRE(game.playUci(uci));
    }
    CHECK(game.terminalStatus().reason == TerminalReason::ThreefoldRepetition);
    mcts.reset(game.board());
    CHECK(mcts.isRootTerminal());

    // One cycle (twofold only) is not terminal, and tree reuse along a move
    // in that history-carrying root stays consistent.
    Game twofold;
    for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
        REQUIRE(twofold.playUci(uci));
    }
    mcts.reset(twofold.board());
    CHECK(!mcts.isRootTerminal());
    mcts.search(30);
    const Move next = mcts.bestMove();
    REQUIRE(next != Move(Move::NO_MOVE));
    REQUIRE(mcts.advanceRoot(next));
    REQUIRE(twofold.play(next));
    CHECK_EQ(mcts.rootBoard().getFen(), twofold.fen());

    // Clock priority: a mate delivered on the 100th halfmove is a win, not a
    // fifty-move draw; a root already at halfmove 100 is a terminal draw.
    mcts.reset("6k1/5ppp/8/8/8/8/8/R6K w - - 99 1");
    const Move mate = Game::uciToMove(mcts.rootBoard(), "a1a8");
    REQUIRE(mate != Move(Move::NO_MOVE));
    mcts.search(150);
    const auto stats = mcts.rootStats();
    const RootChildStats* mateStat = mcts_detail::findStat(stats, mate);
    REQUIRE(mateStat != nullptr);
    CHECK(mateStat->proven == Proven::Win);
    CHECK_EQ(mateStat->provenDist, static_cast<std::uint16_t>(1));

    mcts.reset("6k1/5ppp/8/8/8/8/8/R6K w - - 100 1");
    CHECK(mcts.isRootTerminal());
    CHECK(mcts.bestMove() == Move(Move::NO_MOVE));
}

TEST(mcts_proven_batched_search_is_monotonic) {
    // Once the root child is proven WINNING inside one search it never
    // reverts while the root history is fixed (§4.1.9).
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(11);
    mcts.reset("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1");
    const Move mate = Game::uciToMove(mcts.rootBoard(), "a1a8");
    REQUIRE(mate != Move(Move::NO_MOVE));
    bool proven = false;
    for (int chunk = 0; chunk < 12; ++chunk) {
        mcts.searchBatched(25, 4);
        const auto stats = mcts.rootStats();
        const RootChildStats* mateStat = mcts_detail::findStat(stats, mate);
        REQUIRE(mateStat != nullptr);
        if (mateStat->proven == Proven::Win) {
            proven = true;
        }
        CHECK(!proven || mateStat->proven == Proven::Win);
    }
    CHECK(proven);
    CHECK(mcts.bestMove() == mate);
}

TEST(mcts_terminal_roots_are_noops) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);

    // Stalemate.
    mcts.reset("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    CHECK(mcts.isRootTerminal());
    CHECK_EQ(mcts.rootVisits(), 0);
    mcts.search(50);
    CHECK_EQ(mcts.rootVisits(), 0);
    CHECK_EQ(mcts.rootValue(), 0.0);
    CHECK(mcts.bestMove() == Move(Move::NO_MOVE));
    CHECK(mcts.rootStats().empty());
    std::mt19937_64 rng(7);
    CHECK(mcts.sampleMove(1.0f, rng) == Move(Move::NO_MOVE));
    CHECK(!mcts.advanceRoot(Move(Move::NO_MOVE)));

    // Checkmate that also has a 100 half-move clock: checkmate wins.
    mcts.reset("7k/6Q1/5K2/8/8/8/8/8 b - - 100 60");
    CHECK(mcts.isRootTerminal());
    CHECK_EQ(mcts.rootVisits(), 0);
    mcts.simulate();
    CHECK_EQ(mcts.rootVisits(), 0);
    CHECK(mcts.bestMove() == Move(Move::NO_MOVE));
    CHECK(mcts.rootStats().empty());
}

TEST(mcts_value_perspective_flips_each_ply) {
    // Exactly one legal move (Kxg2, capturing the checking queen); a white pawn on a2
    // keeps the resulting position non-terminal and therefore evaluable.
    const std::string fen = "7k/8/8/8/8/8/P5q1/7K w - - 0 1";
    Board board = boardFromFen(fen);
    const std::vector<Move> legal = legalMoves(board);
    REQUIRE(legal.size() == 1);
    const Move onlyMove = legal[0];
    CHECK_EQ(Game::moveToUci(onlyMove), std::string("h1g2"));

    mcts_detail::ScriptedEvaluator evaluator(+0.25f, {});
    MCTS mcts(evaluator);
    mcts.reset(board);
    auto stats = mcts.rootStats();
    REQUIRE(stats.size() == 1);
    CHECK_NEAR(stats[0].prior, 1.0, 1e-6);
    CHECK_EQ(stats[0].visits, 0);
    CHECK_NEAR(stats[0].q, 0.0, 1e-12);

    mcts.search(1);
    // The child was evaluated at +0.25 for the side to move there (Black), so from the
    // root's perspective the backed-up value is -0.25.
    CHECK_EQ(mcts.rootVisits(), 1);
    CHECK_NEAR(mcts.rootValue(), -0.25, 1e-6);
    stats = mcts.rootStats();
    REQUIRE(stats.size() == 1);
    CHECK_EQ(stats[0].visits, 1);
    CHECK_NEAR(stats[0].q, -0.25, 1e-6);

    // Re-rooting at the only move makes +0.25 the root value.
    REQUIRE(mcts.advanceRoot(onlyMove));
    CHECK_EQ(mcts.rootVisits(), 1);
    CHECK_NEAR(mcts.rootValue(), +0.25, 1e-6);
    const auto reusedStats = mcts.rootStats();
    CHECK_EQ(reusedStats.size(), static_cast<std::size_t>(3));  // black king has three moves
    CHECK_NEAR(mcts_detail::sumPriors(reusedStats), 1.0, 1e-5);
    CHECK_EQ(reusedStats[0].visits, 0);  // the expansion visit stopped at the old child
}

TEST(mcts_visit_and_prior_invariants_on_startpos) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(42);
    mcts.reset();
    CHECK_EQ(mcts.rootBoard().getFen(), std::string(kStartFen));
    CHECK_EQ(mcts.rootVisits(), 0);
    CHECK_EQ(mcts.rootValue(), 0.0);

    // Zero or negative search counts are no-ops.
    mcts.search(0);
    mcts.search(-5);
    CHECK_EQ(mcts.rootVisits(), 0);

    mcts.search(150);
    CHECK_EQ(mcts.rootVisits(), 150);
    auto stats = mcts.rootStats();
    REQUIRE(stats.size() == 20);
    CHECK_NEAR(mcts_detail::sumVisits(stats), 150.0, 0.0);
    CHECK_NEAR(mcts_detail::sumPriors(stats), 1.0, 1e-5);

    int maxVisits = -1;
    uint16_t bestMoveCode = 0;
    bool first = true;
    for (const RootChildStats& s : stats) {
        CHECK(s.visits >= 0);
        CHECK_NEAR(s.prior, 0.05, 1e-6);
        CHECK(std::isfinite(s.q));
        CHECK(s.q >= -1.0 - 1e-9 && s.q <= 1.0 + 1e-9);
        if (first || s.visits > maxVisits) {
            first = false;
            maxVisits = s.visits;
            bestMoveCode = s.move.move();
        }
    }
    CHECK(mcts.bestMove().move() == bestMoveCode);
    CHECK(mcts.rootValue() >= -1.0 - 1e-9 && mcts.rootValue() <= 1.0 + 1e-9);

    // bestMove must be one of the legal start moves and every sample must be a root child.
    const std::vector<Move> legal = legalMoves(mcts.rootBoard());
    bool bestIsLegal = false;
    std::set<uint16_t> legalCodes;
    for (const Move move : legal) {
        legalCodes.insert(move.move());
        if (move == mcts.bestMove()) {
            bestIsLegal = true;
        }
    }
    CHECK(bestIsLegal);

    std::mt19937_64 rng(2024);
    std::set<uint16_t> sampled;
    for (int i = 0; i < 1000; ++i) {
        const Move sample = mcts.sampleMove(1.0f, rng);
        CHECK(legalCodes.count(sample.move()) == 1);
        sampled.insert(sample.move());
    }
    CHECK(sampled.size() >= 2);

    mcts.search(50);
    CHECK_EQ(mcts.rootVisits(), 200);
    stats = mcts.rootStats();
    CHECK_NEAR(mcts_detail::sumVisits(stats), 200.0, 0.0);
}

TEST(mcts_prior_policy_bestmove_tiebreak_and_sampling) {
    // King a1, pawn a2, black king a8: exactly four legal white moves (Kb1, Kb2,
    // a3, a4) and enough material to avoid an insufficient-material terminal root.
    const std::string fen = "k7/8/8/8/8/8/P7/K7 w - - 0 1";
    Board board = boardFromFen(fen);
    const std::vector<Move> legal = legalMoves(board);
    REQUIRE(legal.size() == 4);

    // Legal move indices 1 and 2 get 2:1 priors; indices 0 and 3 get zero.
    mcts_detail::ScriptedEvaluator evaluator(0.0f, {0.0f, 2.0f, 1.0f, 0.0f});
    MCTS mcts(evaluator);
    mcts.reset(board);

    const auto stats = mcts.rootStats();
    REQUIRE(stats.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(stats[i].move == legal[i]);
        CHECK_EQ(stats[i].visits, 0);
    }
    CHECK_NEAR(stats[0].prior, 0.0, 1e-9);
    CHECK_NEAR(stats[1].prior, 2.0 / 3.0, 1e-6);
    CHECK_NEAR(stats[2].prior, 1.0 / 3.0, 1e-6);
    CHECK_NEAR(stats[3].prior, 0.0, 1e-9);
    CHECK_NEAR(mcts_detail::sumPriors(stats), 1.0, 1e-6);

    // With zero visits, bestMove breaks ties by prior.
    CHECK(mcts.bestMove() == legal[1]);
    std::mt19937_64 rng(55);
    CHECK(mcts.sampleMove(0.0f, rng) == legal[1]);
    CHECK(mcts.sampleMove(-1.0f, rng) == legal[1]);

    // Before any simulations, positive temperature samples from the priors.
    std::vector<int> counts(4, 0);
    constexpr int kSamples = 3000;
    for (int i = 0; i < kSamples; ++i) {
        const Move sample = mcts.sampleMove(1.0f, rng);
        int index = -1;
        for (std::size_t j = 0; j < legal.size(); ++j) {
            if (sample == legal[j]) {
                index = static_cast<int>(j);
                break;
            }
        }
        REQUIRE(index >= 0);
        counts[static_cast<std::size_t>(index)] += 1;
    }
    CHECK_EQ(counts[0], 0);  // zero prior is never sampled
    CHECK_EQ(counts[3], 0);
    CHECK(counts[1] > 0 && counts[2] > 0);
    CHECK(counts[1] > 1800 && counts[1] < 2200);  // expected 2000 +/- generous 5.8 sigma
    CHECK_EQ(counts[0] + counts[1] + counts[2] + counts[3], kSamples);
}

TEST(mcts_dirichlet_noise_properties) {
    const MctsConfig defaults;
    CHECK_NEAR(defaults.cPuct, 1.5, 1e-6);
    CHECK_NEAR(defaults.dirichletAlpha, 0.3, 1e-6);
    CHECK_NEAR(defaults.dirichletEpsilon, 0.25, 1e-6);

    UniformEvaluator evaluator;
    MCTS a(evaluator);
    MCTS b(evaluator);
    MCTS c(evaluator);
    a.seed(111);
    b.seed(111);
    c.seed(222);
    a.reset();
    b.reset();
    c.reset();
    const auto before = a.rootStats();
    REQUIRE(before.size() == 20);

    a.addDirichletNoise();
    b.addDirichletNoise();
    c.addDirichletNoise();
    const auto afterA = a.rootStats();
    const auto afterB = b.rootStats();
    const auto afterC = c.rootStats();
    CHECK_NEAR(mcts_detail::sumPriors(afterA), 1.0, 1e-5);
    CHECK_NEAR(mcts_detail::sumPriors(afterC), 1.0, 1e-5);

    bool changedA = false;
    bool differsC = false;
    for (std::size_t i = 0; i < before.size(); ++i) {
        CHECK(afterA[i].prior >= 0.0);
        CHECK(afterA[i].prior <= 1.0 + 1e-6);
        CHECK(std::fabs(afterA[i].prior - afterB[i].prior) < 1e-9);
        if (std::fabs(afterA[i].prior - before[i].prior) > 1e-6) {
            changedA = true;
        }
        if (std::fabs(afterA[i].prior - afterC[i].prior) > 1e-6) {
            differsC = true;
        }
    }
    CHECK(changedA);
    CHECK(differsC);

    // Epsilon = 0 leaves the priors untouched.
    MctsConfig noNoise;
    noNoise.dirichletEpsilon = 0.0f;
    MCTS quiet(evaluator, noNoise);
    quiet.seed(111);
    quiet.reset();
    const auto quietBefore = quiet.rootStats();
    quiet.addDirichletNoise();
    const auto quietAfter = quiet.rootStats();
    for (std::size_t i = 0; i < quietBefore.size(); ++i) {
        CHECK_NEAR(quietBefore[i].prior, quietAfter[i].prior, 1e-9);
    }

    // Invalid alpha with positive epsilon falls back to uniform Dirichlet noise, so for
    // the uniform startpos priors the mixed result remains uniform.
    MctsConfig badAlpha;
    badAlpha.dirichletAlpha = 0.0f;
    MCTS fallback(evaluator, badAlpha);
    fallback.seed(111);
    fallback.reset();
    fallback.addDirichletNoise();
    for (const RootChildStats& s : fallback.rootStats()) {
        CHECK_NEAR(s.prior, 0.05, 1e-6);
    }
}

TEST(mcts_advance_root_preserves_subtree_and_rejects_non_children) {
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(31415);
    mcts.reset();
    mcts.search(200);

    const auto beforeStats = mcts.rootStats();
    const Move best = mcts.bestMove();
    const RootChildStats* bestBefore = mcts_detail::findStat(beforeStats, best);
    REQUIRE(bestBefore != nullptr);
    REQUIRE(bestBefore->visits > 0);
    const int expectedVisits = bestBefore->visits;
    const double expectedOldRootQ = bestBefore->q;

    Board expectedBoard = mcts.rootBoard();
    expectedBoard.makeMove<true>(best);

    // Move::NO_MOVE is not a root child.
    CHECK(!mcts.advanceRoot(Move(Move::NO_MOVE)));
    CHECK_EQ(mcts.rootBoard().getFen(), std::string(kStartFen));

    REQUIRE(mcts.advanceRoot(best));
    CHECK_EQ(mcts.rootBoard().getFen(), expectedBoard.getFen());
    CHECK_EQ(mcts.rootBoard().hash(), expectedBoard.hash());
    CHECK_EQ(mcts.rootVisits(), expectedVisits);
    CHECK_NEAR(mcts.rootValue(), -expectedOldRootQ, 1e-9);  // child mean == -(old root q)

    auto reusedStats = mcts.rootStats();
    CHECK_EQ(reusedStats.size(), legalMoves(expectedBoard).size());
    CHECK_NEAR(mcts_detail::sumPriors(reusedStats), 1.0, 1e-5);
    const double childVisitsBefore = mcts_detail::sumVisits(reusedStats);
    // The historical visit that first expanded this node stopped at the node itself,
    // so its children's visits sum to node.visits - 1 after re-rooting.
    CHECK_EQ(childVisitsBefore, static_cast<double>(expectedVisits - 1));

    // Rejects moves that are not children of the new root.
    CHECK(!mcts.advanceRoot(Move(Move::NO_MOVE)));

    mcts.search(100);
    CHECK_EQ(mcts.rootVisits(), expectedVisits + 100);
    reusedStats = mcts.rootStats();
    CHECK_EQ(mcts_detail::sumVisits(reusedStats), static_cast<double>(expectedVisits + 100 - 1));
    CHECK_NEAR(mcts_detail::sumPriors(reusedStats), 1.0, 1e-5);
}

TEST(mcts_tree_compaction_preserves_state_across_long_game) {
    // Regression: advanceRoot compacts the tree once it exceeds 200k nodes
    // (dead branches from earlier plies). Drive a long game with big searches
    // so compaction triggers repeatedly, checking after every re-root that
    // the preserved subtree still describes the played position exactly and
    // that search continues to work from the compacted tree.
    UniformEvaluator evaluator;
    MCTS mcts(evaluator);
    mcts.seed(424242);
    Game game;
    mcts.reset(game.board());
    int pliesPlayed = 0;
    for (int ply = 0; ply < 40; ++ply) {
        if (game.terminalStatus().isTerminal) {
            break;
        }
        mcts.searchBatched(800, 8);
        CHECK_EQ(mcts.rootBoard().hash(), game.board().hash());
        const Move move = mcts.bestMove();
        REQUIRE(move != Move(Move::NO_MOVE));
        Board expected = game.board();
        expected.makeMove<true>(move);
        REQUIRE(mcts.advanceRoot(move));
        CHECK_EQ(mcts.rootBoard().hash(), expected.hash());
        CHECK_EQ(mcts.rootBoard().getFen(), expected.getFen());
        REQUIRE(game.play(move));
        ++pliesPlayed;
    }
    CHECK(pliesPlayed >= 30);  // game really went long enough to compact
    if (!game.terminalStatus().isTerminal) {
        mcts.searchBatched(200, 8);
        CHECK(mcts.rootVisits() >= 200);
        CHECK_EQ(mcts.rootBoard().hash(), game.board().hash());
    }
}

TEST(mcts_seeded_search_with_noise_is_reproducible) {
    UniformEvaluator evaluator;
    MCTS a(evaluator);
    MCTS b(evaluator);
    MCTS c(evaluator);
    a.seed(777);
    b.seed(777);
    c.seed(778);
    a.reset();
    b.reset();
    c.reset();
    a.addDirichletNoise();
    b.addDirichletNoise();
    c.addDirichletNoise();
    a.search(120);
    b.search(120);
    c.search(120);

    CHECK(a.bestMove() == b.bestMove());
    CHECK_EQ(a.rootVisits(), b.rootVisits());
    const auto statsA = a.rootStats();
    const auto statsB = b.rootStats();
    const auto statsC = c.rootStats();
    CHECK(mcts_detail::sameStats(statsA, statsB));
    CHECK_NEAR(a.rootValue(), b.rootValue(), 1e-12);
    CHECK(!mcts_detail::sameStats(statsA, statsC));
}

TEST(mcts_invalid_evaluator_outputs_are_sanitized) {
    // Non-finite / out-of-range value with an empty policy: value clamps to +1 and
    // policy falls back to uniform. The first simulation at root backs up -1.
    {
        mcts_detail::ScriptedEvaluator evaluator(2.5f, {});
        MCTS mcts(evaluator);
        mcts.reset();
        auto stats = mcts.rootStats();
        REQUIRE(stats.size() == 20);
        for (const RootChildStats& s : stats) {
            CHECK_NEAR(s.prior, 0.05, 1e-6);
        }
        mcts.search(1);
        stats = mcts.rootStats();
        CHECK_NEAR(mcts.rootValue(), -1.0, 1e-6);
        CHECK_EQ(stats[0].visits, 1);
        CHECK_NEAR(stats[0].q, -1.0, 1e-6);
    }

    // NaN value, NaN/negative/infinite policy weights and a short policy vector:
    // non-finite and negative weights contribute zero, missing weights are zero, and
    // the one positive weight becomes the sole prior. NaN value collapses to 0.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        mcts_detail::ScriptedEvaluator evaluator(nan, {nan, -5.0f, inf, 2.0f});
        MCTS mcts(evaluator);
        mcts.reset();
        auto stats = mcts.rootStats();
        REQUIRE(stats.size() == 20);
        CHECK_NEAR(stats[3].prior, 1.0, 1e-6);
        for (std::size_t i = 0; i < stats.size(); ++i) {
            if (i != 3) {
                CHECK_NEAR(stats[i].prior, 0.0, 1e-9);
            }
        }
        CHECK(mcts.bestMove() == stats[3].move);
        mcts.search(50);
        CHECK(std::isfinite(mcts.rootValue()));
        CHECK(mcts.rootValue() >= -1.0 - 1e-9 && mcts.rootValue() <= 1.0 + 1e-9);
        for (const RootChildStats& s : mcts.rootStats()) {
            CHECK(std::isfinite(s.q));
            CHECK(s.q >= -1.0 - 1e-9 && s.q <= 1.0 + 1e-9);
        }
    }

    // Negative-only policy and -infinity value: uniform priors and a zero value.
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        mcts_detail::ScriptedEvaluator evaluator(ninf, {-1.0f, -2.0f});
        MCTS mcts(evaluator);
        mcts.reset();
        const auto stats = mcts.rootStats();
        REQUIRE(stats.size() == 20);
        for (const RootChildStats& s : stats) {
            CHECK_NEAR(s.prior, 0.05, 1e-6);
        }
        mcts.search(1);
        CHECK_NEAR(mcts.rootValue(), 0.0, 1e-9);
    }
}

TEST(mcts_fpu_reduction_discourages_unvisited_children) {
    const MctsConfig defaults;
    CHECK_NEAR(defaults.fpuReduction, 0.15, 1e-6);
    CHECK_NEAR(defaults.fpuValue, 0.0, 1e-9);

    UniformEvaluator evaluator;

    // With FPU disabled (historical neutral Q), PUCT's exploration bonus
    // spreads the first simulations over many distinct root children.
    MctsConfig noFpu;
    noFpu.fpuReduction = 0.0f;
    noFpu.fpuValue = 0.0f;
    MCTS neutral(evaluator, noFpu);
    neutral.seed(42);
    neutral.reset();
    neutral.search(20);
    int neutralVisited = 0;
    for (const RootChildStats& s : neutral.rootStats()) {
        if (s.visits > 0) {
            ++neutralVisited;
        }
    }
    CHECK(neutralVisited > 1);

    // With a large FPU reduction every unvisited child looks worse than the
    // already-visited child (whose backed-up value is 0 here), so search
    // concentrates on a single root child instead of opening new ones.
    MctsConfig strongFpu;
    strongFpu.fpuReduction = 2.0f;
    MCTS focused(evaluator, strongFpu);
    focused.seed(42);
    focused.reset();
    focused.search(20);
    CHECK_EQ(focused.rootVisits(), 20);
    int focusedVisited = 0;
    for (const RootChildStats& s : focused.rootStats()) {
        if (s.visits > 0) {
            ++focusedVisited;
        }
    }
    CHECK_EQ(focusedVisited, 1);

    // Absolute-value mode (reduction 0, fpuValue set) also works: a very
    // negative absolute Q for unvisited children concentrates search too.
    MctsConfig absoluteFpu;
    absoluteFpu.fpuReduction = 0.0f;
    absoluteFpu.fpuValue = -2.0f;
    MCTS absolute(evaluator, absoluteFpu);
    absolute.seed(42);
    absolute.reset();
    absolute.search(20);
    int absoluteVisited = 0;
    for (const RootChildStats& s : absolute.rootStats()) {
        if (s.visits > 0) {
            ++absoluteVisited;
        }
    }
    CHECK_EQ(absoluteVisited, 1);
}

}  // namespace chessgo::test
