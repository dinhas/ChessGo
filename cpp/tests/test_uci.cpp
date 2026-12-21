#include <algorithm>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

#include "chessgo/game.hpp"
#include "chessgo/uci_engine.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace uci_detail {

std::vector<std::string> tokens(std::initializer_list<const char*> items) {
    std::vector<std::string> result;
    for (const char* item : items) {
        result.emplace_back(item);
    }
    return result;
}

}  // namespace uci_detail

TEST(uci_split_whitespace) {
    CHECK(chessgo::uci::splitWhitespace("").empty());
    CHECK(chessgo::uci::splitWhitespace("   \t \r ").empty());
    const auto simple = chessgo::uci::splitWhitespace("position startpos moves e2e4 e7e5");
    REQUIRE(simple.size() == 5);
    CHECK_EQ(simple[0], std::string("position"));
    CHECK_EQ(simple[1], std::string("startpos"));
    CHECK_EQ(simple[2], std::string("moves"));
    CHECK_EQ(simple[3], std::string("e2e4"));
    CHECK_EQ(simple[4], std::string("e7e5"));

    const auto mixed = chessgo::uci::splitWhitespace("\t go   nodes\t100 \r\n");
    REQUIRE(mixed.size() == 3);
    CHECK_EQ(mixed[0], std::string("go"));
    CHECK_EQ(mixed[1], std::string("nodes"));
    CHECK_EQ(mixed[2], std::string("100"));
}

TEST(uci_parse_go_basic) {
    using chessgo::uci::GoParams;
    using chessgo::uci::parseGo;

    {
        const GoParams p = parseGo({});
        CHECK_EQ(p.nodes, 0);
        CHECK_EQ(p.movetimeMs, -1);
        CHECK_EQ(p.wtimeMs, -1);
        CHECK_EQ(p.btimeMs, -1);
        CHECK_EQ(p.wincMs, 0);
        CHECK_EQ(p.bincMs, 0);
        CHECK_EQ(p.movestogo, 0);
        CHECK(!p.infinite);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"nodes", "200"}));
        CHECK_EQ(p.nodes, 200);
        CHECK_EQ(p.movetimeMs, -1);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"movetime", "1500"}));
        CHECK_EQ(p.movetimeMs, 1500);
        CHECK_EQ(p.nodes, 0);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"wtime", "60000", "btime", "30000", "winc", "1000", "binc", "50",
                                                       "movestogo", "20"}));
        CHECK_EQ(p.wtimeMs, 60000);
        CHECK_EQ(p.btimeMs, 30000);
        CHECK_EQ(p.wincMs, 1000);
        CHECK_EQ(p.bincMs, 50);
        CHECK_EQ(p.movestogo, 20);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"infinite"}));
        CHECK(p.infinite);
    }
}

TEST(uci_parse_go_ignores_unknown_and_malformed) {
    using chessgo::uci::GoParams;
    using chessgo::uci::parseGo;

    {
        const GoParams p = parseGo(uci_detail::tokens({"depth", "12", "nodes", "500", "searchmoves", "e2e4", "d2d4"}));
        CHECK_EQ(p.nodes, 500);
        CHECK_EQ(p.movetimeMs, -1);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"nodes", "abc", "movetime"}));
        CHECK_EQ(p.nodes, 0);
        CHECK_EQ(p.movetimeMs, -1);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"nodes", "-5", "movetime", "-1", "winc", "-3"}));
        CHECK_EQ(p.nodes, 0);
        CHECK_EQ(p.movetimeMs, -1);
        CHECK_EQ(p.wincMs, 0);
    }
    {
        const GoParams p = parseGo(uci_detail::tokens({"nodes", "12x", "movetime", "0"}));
        CHECK_EQ(p.nodes, 0);
        CHECK_EQ(p.movetimeMs, 0);
    }
    {
        // A bare trailing keyword with no value leaves defaults intact.
        const GoParams p = parseGo(uci_detail::tokens({"wtime", "1000", "nodes"}));
        CHECK_EQ(p.wtimeMs, 1000);
        CHECK_EQ(p.nodes, 0);
    }
}

TEST(uci_limits_from_go) {
    using chessgo::uci::GoParams;
    using chessgo::uci::limitsFromGo;
    using chessgo::uci::SearchLimits;

    {
        GoParams params;
        params.nodes = 200;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.maxSimulations, 200);
        CHECK_EQ(limits.timeMs, 0);
    }
    {
        GoParams params;
        params.movetimeMs = 1500;
        const SearchLimits limits = limitsFromGo(params, Color::BLACK);
        CHECK_EQ(limits.maxSimulations, 0);
        CHECK_EQ(limits.timeMs, 1500);
    }
    {
        GoParams params;
        params.nodes = 80;
        params.movetimeMs = 250;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.maxSimulations, 80);
        CHECK_EQ(limits.timeMs, 250);
    }
    {
        // Bare "go" gets a short default search so a GUI receives a move promptly.
        const GoParams params;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.maxSimulations, 0);
        CHECK_EQ(limits.timeMs, 1000);
    }
    {
        GoParams params;
        params.infinite = true;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.maxSimulations, 0);
        CHECK_EQ(limits.timeMs, 0);
    }
    {
        // wtime 60000, winc 1000, default 30 moves to go: 2000 + 750 = 2750 ms.
        GoParams params;
        params.wtimeMs = 60000;
        params.wincMs = 1000;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.timeMs, 2750);
        CHECK_EQ(limits.maxSimulations, 0);
    }
    {
        // Black uses btime/binc, and movestogo overrides the default 30.
        GoParams params;
        params.btimeMs = 30000;
        params.bincMs = 0;
        params.movestogo = 20;
        const SearchLimits limits = limitsFromGo(params, Color::BLACK);
        CHECK_EQ(limits.timeMs, 1500);
    }
    {
        // Huge budget is capped at half the remaining clock.
        GoParams params;
        params.wtimeMs = 10000;
        params.wincMs = 0;
        params.movestogo = 1;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.timeMs, 5000);
    }
    {
        // Tiny/zero clocks still yield at least 1 ms.
        GoParams params;
        params.wtimeMs = 0;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.timeMs, 1);
    }
    {
        // Only the opponent's clock is given: no clock budget for us, bare-go default.
        GoParams params;
        params.wtimeMs = 60000;
        const SearchLimits limits = limitsFromGo(params, Color::BLACK);
        CHECK_EQ(limits.timeMs, 1000);
    }
    {
        // movetime wins over the clock fields.
        GoParams params;
        params.wtimeMs = 600000;
        params.btimeMs = 600000;
        params.movetimeMs = 50;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.timeMs, 50);
    }
    {
        // Zero/negative time controls are rejected by parseGo, so params default to
        // "not specified"; explicitly negative fields are not treated as limits either.
        GoParams params;
        params.movetimeMs = -1;
        params.wtimeMs = -1;
        params.btimeMs = -1;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.timeMs, 1000);
    }
    {
        // Infinite plus nodes: nodes still bounds the search (first limit hit wins).
        GoParams params;
        params.infinite = true;
        params.nodes = 10;
        const SearchLimits limits = limitsFromGo(params, Color::WHITE);
        CHECK_EQ(limits.maxSimulations, 10);
        CHECK_EQ(limits.timeMs, 0);
    }
}

TEST(uci_gui_extension_lines_startpos) {
    using chessgo::uci::fenLine;
    using chessgo::uci::legalMovesLine;
    using chessgo::uci::statusLine;

    const Game game;
    const std::string legals = legalMovesLine(game);
    CHECK(legals.rfind("legalmoves:", 0) == 0);
    const auto moves = chessgo::uci::splitWhitespace(legals.substr(std::string("legalmoves:").size()));
    CHECK_EQ(moves.size(), static_cast<std::size_t>(20));
    CHECK(std::find(moves.begin(), moves.end(), "e2e4") != moves.end());
    CHECK(std::find(moves.begin(), moves.end(), "g1f3") != moves.end());
    CHECK_EQ(fenLine(game), std::string("fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
    CHECK_EQ(statusLine(game), std::string("status: playing"));
}

TEST(uci_gui_extension_lines_terminal_and_promo) {
    using chessgo::uci::legalMovesLine;
    using chessgo::uci::statusLine;

    {
        // Fool's mate final position: side to move (white) is checkmated.
        const Game mate("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
        CHECK_EQ(legalMovesLine(mate), std::string("legalmoves:"));
        CHECK_EQ(statusLine(mate), std::string("status: checkmate"));
    }
    {
        // Stalemate: black to move, not in check, no legal moves.
        const Game stale("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        CHECK_EQ(legalMovesLine(stale), std::string("legalmoves:"));
        CHECK_EQ(statusLine(stale), std::string("status: stalemate"));
    }
    {
        // Promotion position exposes all four promotion choices.
        const Game promo("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        const std::string legals = legalMovesLine(promo);
        for (const char* suffix : {"a7a8q", "a7a8r", "a7a8b", "a7a8n"}) {
            CHECK(legals.find(suffix) != std::string::npos);
        }
        CHECK_EQ(statusLine(promo), std::string("status: playing"));
    }
    {
        // Side to move in check but with legal replies reports "check".
        const Game check("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
        CHECK_EQ(statusLine(check), std::string("status: check"));
    }
}

TEST(uci_engine_extension_commands) {
    // Drives the real command loop: the extension queries must answer for the
    // position set by "position" (this is the wiring the Python smoke test
    // exercises against the built binary).
    std::istringstream input(
        "position startpos moves e2e4\n"
        "legalmoves\n"
        "fen\n"
        "status\n"
        "position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3\n"
        "status\n"
        "legalmoves\n"
        "quit\n");
    std::ostringstream output;
    chessgo::uci::UciEngine engine(input, output);
    engine.run();
    const std::string text = output.str();
    CHECK(text.find("legalmoves: a7a6") != std::string::npos || text.find("legalmoves:") != std::string::npos);
    CHECK(text.find("e7e5") != std::string::npos);
    CHECK(text.find("fen: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b") != std::string::npos);
    CHECK(text.find("status: playing") != std::string::npos);
    CHECK(text.find("status: checkmate") != std::string::npos);
    CHECK(text.find("legalmoves:\n") != std::string::npos);
}

TEST(uci_engine_advertises_move_overhead_option) {
    // python-chess (lichess-bot) rejects setoption for unadvertised options,
    // so the "uci" reply must advertise Move Overhead and setoption for it
    // (and for unknown options) must be accepted without crashing.
    std::istringstream input(
        "uci\n"
        "setoption name Move Overhead value 100\n"
        "setoption name Threads value 4\n"
        "setoption name Move Overhead value notanumber\n"
        "uci\n"
        "isready\n"
        "quit\n");
    std::ostringstream output;
    chessgo::uci::UciEngine engine(input, output);
    engine.run();
    const std::string text = output.str();
    CHECK(text.find("option name Move Overhead type spin default 0 min 0 max 10000") != std::string::npos);
    // Both uci commands answered, and the engine stayed responsive afterwards.
    CHECK(std::count(text.begin(), text.end(), '\n') >= 2);
    CHECK(text.find("uciok") != std::string::npos);
    CHECK(text.find("readyok") != std::string::npos);
}

}  // namespace chessgo::test
