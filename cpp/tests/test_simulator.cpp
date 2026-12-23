#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "chessgo/game.hpp"
#include "chessgo/simulator.hpp"
#include "test_framework.hpp"

namespace chessgo::test {

TEST(simulator_eval_startpos_near_zero) {
    const Board board = boardFromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const int score = evaluateSideToMove(board);
    CHECK(score > -60 && score < 60);
}

TEST(simulator_mate_in_1_found) {
    const Board board = boardFromFen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
    SimulatorConfig config;
    config.depth = 4;
    config.maxNodesPerPosition = 100000;
    const SimulationResult result = simulatePosition(board, config);
    REQUIRE(!result.terminal);
    REQUIRE(!result.rootScores.empty());
    CHECK_EQ(Game::moveToUci(result.rootScores.front().move), std::string("e1e8"));
    CHECK(result.bestScoreCp > 90000);
}

TEST(simulator_wins_hanging_queen) {
    // Black queen on d5 attacks White's queen on d1 down the file; Qxd5 wins it.
    const Board board = boardFromFen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1");
    SimulatorConfig config;
    config.depth = 4;
    config.maxNodesPerPosition = 300000;
    const SimulationResult result = simulatePosition(board, config);
    REQUIRE(!result.rootScores.empty());
    CHECK_EQ(Game::moveToUci(result.rootScores.front().move), std::string("d1d5"));
    CHECK(result.bestScoreCp > 300);
    // Exact re-scoring: the runner-up must be far behind the free queen, not
    // an aspiration bound masquerading as a near-equal alternative.
    REQUIRE(result.rootScores.size() >= 2);
    CHECK(result.rootScores[1].scoreCp < 400);
    CHECK(result.exactComplete);
}

TEST(simulator_root_scores_sorted_and_complete) {
    const Board board = boardFromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    SimulatorConfig config;
    config.depth = 2;
    config.maxNodesPerPosition = 1000000;
    const SimulationResult result = simulatePosition(board, config);
    CHECK_EQ(result.rootScores.size(), static_cast<std::size_t>(20));
    for (std::size_t i = 1; i < result.rootScores.size(); ++i) {
        CHECK(result.rootScores[i - 1].scoreCp >= result.rootScores[i].scoreCp);
    }
    CHECK_EQ(result.bestScoreCp, result.rootScores.front().scoreCp);
}

TEST(simulator_tiny_budget_keeps_uniform_depth_scores) {
    // Budget too small for depth 12: iterative deepening must still return a
    // complete, uniformly-scored move list from the last completed depth.
    const Board board = boardFromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    SimulatorConfig config;
    config.depth = 12;
    config.maxNodesPerPosition = 3000;
    const SimulationResult result = simulatePosition(board, config);
    CHECK_EQ(result.rootScores.size(), static_cast<std::size_t>(20));
    CHECK(result.achievedDepth >= 1);
    CHECK(result.achievedDepth < 12);
    CHECK(result.aborted);
    for (std::size_t i = 1; i < result.rootScores.size(); ++i) {
        CHECK(result.rootScores[i - 1].scoreCp >= result.rootScores[i].scoreCp);
    }
}

TEST(simulator_endgame_king_prefers_cornered_enemy_king) {
    // K+Q vs K: endgame king table scores a cornered black king worse for
    // Black (better for White) than a central black king.
    const Board cornered = boardFromFen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const Board central = boardFromFen("8/8/8/8/4k3/8/8/3QK3 w - - 0 1");
    CHECK(evaluateBoard(cornered) > evaluateBoard(central));
}

TEST(simulator_fools_mate_in_1_at_depth_1) {
    const Board board = boardFromFen("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2");
    SimulatorConfig config;
    config.depth = 1;
    config.maxNodesPerPosition = 100000;
    const SimulationResult result = simulatePosition(board, config);
    REQUIRE(!result.rootScores.empty());
    CHECK_EQ(Game::moveToUci(result.rootScores.front().move), std::string("d8h4"));
    CHECK(result.bestScoreCp > 90000);
}

TEST(simulator_terminal_position_has_no_moves) {
    // Black to move is checkmated by the rook on e8 (king g8, own pawns f7/g7/h7).
    const Board board = boardFromFen("4R1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
    const SimulationResult result = simulatePosition(board, SimulatorConfig{});
    CHECK(result.terminal);
    CHECK(result.rootScores.empty());
}

TEST(simulator_file_roundtrip_importer_ready) {
    const auto dir = std::filesystem::temp_directory_path() / "chessgo_simulator_test";
    std::filesystem::create_directories(dir);
    const std::string inputPath = (dir / "positions.tsv").string();
    const std::string outputPath = (dir / "labels.tsv").string();
    const std::string scoresPath = (dir / "scores.tsv").string();
    {
        std::ofstream out(inputPath);
        out << "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1\tmate-game\n";
        out << "not a fen\tbad-game\n";
        out << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\tstart-game\n";
    }

    SimulateFileConfig config;
    config.sim.depth = 3;
    config.sim.maxNodesPerPosition = 100000;
    config.inputPath = inputPath;
    config.outputPath = outputPath;
    config.scoresPath = scoresPath;
    config.threads = 2;
    const SimulateSummary summary = simulatePositionsFile(config);
    CHECK_EQ(summary.positionsSeen, static_cast<std::uint64_t>(3));
    CHECK_EQ(summary.positionsWritten, static_cast<std::uint64_t>(2));
    CHECK_EQ(summary.positionsSkipped, static_cast<std::uint64_t>(1));

    std::ifstream in(outputPath);
    REQUIRE(in.good());
    std::string line1;
    std::string line2;
    REQUIRE(static_cast<bool>(std::getline(in, line1)));
    REQUIRE(static_cast<bool>(std::getline(in, line2)));
    // Input order preserved: mate position first.
    CHECK(line1.find("e1e8") != std::string::npos);
    CHECK(line1.find("\tcp:1500\t") != std::string::npos);
    CHECK(line1.find("\tmate-game") != std::string::npos);
    // Startpos line has a legal-looking soft-target column.
    CHECK(line2.find("\tcp:") != std::string::npos);
    CHECK(line2.find("start-game") != std::string::npos);

    std::ifstream scoresIn(scoresPath);
    REQUIRE(scoresIn.good());
    std::string scoresLine;
    REQUIRE(static_cast<bool>(std::getline(scoresIn, scoresLine)));
    CHECK(scoresLine.find("e1e8:9") != std::string::npos);  // mate score 99999 etc.
}

TEST(simulator_hanging_queen_penalized_see_lite) {
    // Bishop on e5 attacks the queen on d4. Undefended: lose the queen.
    const Board undefended = boardFromFen("4k3/8/8/4b3/3Q4/8/8/6K1 w - - 0 1");
    const Board noBishop = boardFromFen("4k3/8/8/8/3Q4/8/8/6K1 w - - 0 1");
    const int swing = evaluateBoard(noBishop) - evaluateBoard(undefended);
    CHECK(swing > 800);
    // Defended by pawn e3: exchange B for Q still loses ~620 net, less than undefended.
    const Board defended = boardFromFen("4k3/8/8/4b3/3Q4/4P3/8/6K1 w - - 0 1");
    const Board defendedNoBishop = boardFromFen("4k3/8/8/8/3Q4/4P3/8/6K1 w - - 0 1");
    const int swingDefended = evaluateBoard(defendedNoBishop) - evaluateBoard(defended);
    CHECK(swingDefended > 400);
    CHECK(swingDefended < swing);
}

TEST(simulator_file_includes_played_move_and_depth_column) {
    const auto dir = std::filesystem::temp_directory_path() / "chessgo_simulator_played_test";
    std::filesystem::create_directories(dir);
    const std::string inputPath = (dir / "positions.tsv").string();
    const std::string outputPath = (dir / "labels.tsv").string();
    {
        std::ofstream out(inputPath);
        out << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\tstart-key\ta2a3\n";
        out << "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\tno-played-key\n";
    }
    SimulateFileConfig config;
    config.sim.depth = 2;
    config.sim.maxNodesPerPosition = 1000000;
    config.inputPath = inputPath;
    config.outputPath = outputPath;
    config.threads = 1;
    const SimulateSummary summary = simulatePositionsFile(config);
    CHECK_EQ(summary.playedPresent, static_cast<std::uint64_t>(1));
    CHECK_EQ(summary.playedLegal, static_cast<std::uint64_t>(1));
    CHECK_EQ(summary.playedWritten, static_cast<std::uint64_t>(1));

    std::ifstream in(outputPath);
    REQUIRE(in.good());
    std::string line;
    REQUIRE(static_cast<bool>(std::getline(in, line)));
    CHECK(line.find("a2a3:") != std::string::npos);
    // 6th column carries achieved depth (2 for this config on startpos).
    CHECK(line.size() >= 2 && line.substr(line.size() - 2) == "\t2");
}

TEST(simulator_pinned_defender_does_not_defend_queen) {
    // Bishop e3 appears to defend Qd4 against Bc5, but Be3 is absolutely
    // pinned by Re8 against Ke1: the queen is in fact hanging (full loss).
    const Board pinned = boardFromFen("4r1k1/8/8/2b5/3Q4/4B3/8/4K3 w - - 0 1");
    const Board pinnedNoBishop = boardFromFen("4r1k1/8/8/8/3Q4/4B3/8/4K3 w - - 0 1");
    const int swing = evaluateBoard(pinnedNoBishop) - evaluateBoard(pinned);
    CHECK(swing > 800);
}

TEST(simulator_fifty_move_clock_damps_eval) {
    const Board fresh = boardFromFen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const Board lateClock = boardFromFen("4k3/8/8/8/8/8/8/3QK3 w - - 90 60");
    const int freshScore = evaluateBoard(fresh);
    const int lateScore = evaluateBoard(lateClock);
    CHECK(freshScore > 500);
    CHECK(lateScore < freshScore * 3 / 4);
    CHECK(lateScore > 0);
}

TEST(simulator_promotion_race_bonus_for_distant_king) {
    // Passed pawn on e6: far black king (a8) cannot reach the promotion
    // square e8 in time; near black king (e8) can. Far must score higher.
    const Board farKing = boardFromFen("k7/8/4P3/8/8/8/8/4K3 w - - 0 1");
    const Board nearKing = boardFromFen("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1");
    CHECK(evaluateBoard(farKing) > evaluateBoard(nearKing) + 40);
}

TEST(simulator_mate_threat_credit_for_trapped_king) {
    // Bc3 covers h8 and the g7 escape; Qg5 covers g8/g7: black king has zero
    // escapes under heavy pressure. Ba3 leaves h8 open.
    const Board threat = boardFromFen("7k/7p/8/6Q1/8/2B5/8/6K1 b - - 0 1");
    const Board control = boardFromFen("7k/7p/8/6Q1/8/B7/8/6K1 b - - 0 1");
    CHECK(evaluateBoard(threat) > evaluateBoard(control) + 300);
}

TEST(simulator_depth0_fallback_scores_stalemate_move_as_draw) {
    // Qe6-f7 stalemates the bare king on h8. With a tiny budget the depth-1
    // iteration aborts and the static-eval fallback must still score that
    // move 0 (terminal), not a material/mate-threat credit.
    const Board board = boardFromFen("7k/8/4QN2/8/8/8/8/6K1 w - - 0 1");
    SimulatorConfig config;
    config.depth = 12;
    config.maxNodesPerPosition = 5;
    const SimulationResult result = simulatePosition(board, config);
    CHECK_EQ(result.achievedDepth, 0);
    bool found = false;
    for (const RootMoveScore& entry : result.rootScores) {
        if (Game::moveToUci(entry.move) == "e6f7") {
            found = true;
            CHECK_EQ(entry.scoreCp, 0);
        }
    }
    CHECK(found);
}

TEST(simulator_mate_threat_tapered_without_queen) {
    // Taper check: the queenless trapped-king pair must score strictly less
    // than the equivalent queen pair (mate threat at half rate), and the
    // queen pair must itself exceed its control (credit present).
    const Board queenThreat = boardFromFen("7k/7p/8/6Q1/8/2B5/8/6K1 b - - 0 1");
    const Board queenControl = boardFromFen("7k/7p/8/6Q1/8/B7/8/6K1 b - - 0 1");
    const Board rookThreat = boardFromFen("7k/7p/8/6R1/8/2B5/8/6K1 b - - 0 1");
    const Board rookControl = boardFromFen("7k/7p/8/6R1/8/B7/8/6K1 b - - 0 1");
    const int queenDiff = evaluateBoard(queenThreat) - evaluateBoard(queenControl);
    const int rookDiff = evaluateBoard(rookThreat) - evaluateBoard(rookControl);
    std::printf("    [info] mate-threat queenDiff=%d rookDiff=%d\n", queenDiff, rookDiff);
    CHECK(queenDiff > 300);
    CHECK(rookDiff > 0 && rookDiff < queenDiff);
}

TEST(simulator_hanging_queen_at_tight_budget) {
    // Budget-regression guard at the original tight budget: best move must
    // still be the queen capture even when the exact phase cannot complete.
    const Board board = boardFromFen("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1");
    SimulatorConfig config;
    config.depth = 4;
    config.maxNodesPerPosition = 20000;
    const SimulationResult result = simulatePosition(board, config);
    REQUIRE(!result.rootScores.empty());
    CHECK_EQ(Game::moveToUci(result.rootScores.front().move), std::string("d1d5"));
    CHECK(result.bestScoreCp > 300);
}

}  // namespace chessgo::test
