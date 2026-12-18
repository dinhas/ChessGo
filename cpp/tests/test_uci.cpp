#include <initializer_list>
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

}  // namespace chessgo::test
