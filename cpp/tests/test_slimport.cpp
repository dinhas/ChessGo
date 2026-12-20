#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/game.hpp"
#include "chessgo/replay.hpp"
#include "chessgo/slimport.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace slimport_detail {

struct TempDir {
    std::filesystem::path dir;

    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("chessgo_slimport_test_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    std::string file(const std::string& name) const { return (dir / name).string(); }

    void writeText(const std::string& name, const std::string& text) const {
        std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
        REQUIRE(out.good());
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        REQUIRE(out.good());
    }
};

std::string readText(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<ReplayRecord> readSplitRecords(const std::filesystem::path& splitDir) {
    std::vector<ReplayRecord> all;
    if (!std::filesystem::is_directory(splitDir)) {
        return all;
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(splitDir)) {
        if (entry.path().extension() == ".cgr") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        const std::vector<ReplayRecord> chunk = readReplayShard(path.string());
        all.insert(all.end(), chunk.begin(), chunk.end());
    }
    return all;
}

inline constexpr const char* kTinyPgn = R"PGN(
[Event "White win scholar mate"]
[Site "https://example.org/g1"]
[WhiteElo "1800"]
[BlackElo "1750"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0

[Event "Black win with castling"]
[Site "https://example.org/g2"]
[WhiteElo "1900"]
[BlackElo "1950"]
[Result "0-1"]

1. e4 c5 2. Nf3 d6 3. Bc4 Nf6 4. O-O Nc6 5. e5 d5 6. Bb5 Nd7 7. d4 cxd4 8. Re1 e6 9. Nxd4 Nxd4 10. Qxd4 a6 11. Bxd7+ Bxd7 12. c4 dxc4 13. Qxc4 Rc8 0-1

[Event "Draw from custom FEN with promotion"]
[Site "https://example.org/g3"]
[WhiteElo "2000"]
[BlackElo "2000"]
[SetUp "1"]
[FEN "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"]
[Result "1/2-1/2"]

1. a8=Q+ Ke7 2. Qd5 1/2-1/2

[Event "En passant capture"]
[Site "https://example.org/g4"]
[WhiteElo "1600"]
[BlackElo "1600"]
[Result "1-0"]

1. e4 a6 2. e5 d5 3. exd6 exd6 1-0

[Event "Unfinished skipped"]
[Site "https://example.org/g5"]
[Result "*"]

1. d4 d5 *

[Event "Malformed skipped"]
[Site "https://example.org/g6"]
[Result "1-0"]

1. e4 e5 2. Ke2e9 1-0
)PGN";

inline constexpr const char* kTinyFen =
    "# fen\tbest\tval\talts\tgroup\n"
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\te2e4\tcp:35\te2e4:0.6,d2d4:0.3,g1f3:0.1\tg1\n"
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1\ta7a8q\tcp:900\t\tg2\n"
    "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1\ta1a8\t1\t\tg3\n"
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1\te8g8\t-1\t\tg4\n"
    "bad-fen\te2e4\t0\t\tg5\n"
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\te2e5\t0\t\tg6\n";

}  // namespace slimport_detail

TEST(slimport_cp_to_wdl_and_split_determinism) {
    CHECK_EQ(cpToWdlValue(150.0, 100), static_cast<std::int8_t>(1));
    CHECK_EQ(cpToWdlValue(100.0, 100), static_cast<std::int8_t>(1));
    CHECK_EQ(cpToWdlValue(99.0, 100), static_cast<std::int8_t>(0));
    CHECK_EQ(cpToWdlValue(0.0, 100), static_cast<std::int8_t>(0));
    CHECK_EQ(cpToWdlValue(-99.0, 100), static_cast<std::int8_t>(0));
    CHECK_EQ(cpToWdlValue(-100.0, 100), static_cast<std::int8_t>(-1));
    CHECK_EQ(cpToWdlValue(-250.0, 100), static_cast<std::int8_t>(-1));

    const int s1 = assignSlSplit(42, 123, 0.8, 0.2, 0.0);
    const int s2 = assignSlSplit(42, 123, 0.8, 0.2, 0.0);
    CHECK_EQ(s1, s2);
    CHECK(s1 == 0 || s1 == 1);
    CHECK_EQ(assignSlSplit(42, 123, 1.0, 0.0, 0.0), 0);
    CHECK_EQ(assignSlSplit(42, 123, 0.0, 1.0, 0.0), 1);
    CHECK_EQ(assignSlSplit(42, 123, 0.0, 0.0, 1.0), 2);
}

TEST(slimport_pgn_roundtrip_splits_and_provenance) {
    slimport_detail::TempDir temp;
    temp.writeText("games.pgn", slimport_detail::kTinyPgn);
    const std::string outDir = temp.file("out_pgn");

    SlImportConfig cfg;
    cfg.inputPath = temp.file("games.pgn");
    cfg.outputDir = outDir;
    cfg.format = "pgn";
    cfg.source = "unit_fixture";
    cfg.license = "CC0";
    cfg.shardSize = 10;  // forces multi-shard packing
    cfg.trainRatio = 0.75;
    cfg.valRatio = 0.25;
    cfg.testRatio = 0.0;
    cfg.splitSeed = 7;

    const SlImportSummary summary = runSlImport(cfg);
    CHECK_EQ(summary.gamesSeen, static_cast<std::uint64_t>(6));
    CHECK_EQ(summary.gamesImported, static_cast<std::uint64_t>(4));
    CHECK_EQ(summary.gamesSkipped, static_cast<std::uint64_t>(2));
    CHECK_EQ(summary.whiteWins, static_cast<std::uint64_t>(2));
    CHECK_EQ(summary.blackWins, static_cast<std::uint64_t>(1));
    CHECK_EQ(summary.draws, static_cast<std::uint64_t>(1));
    // Scholar's mate (7) + Black win (26) + promotion draw (3) + en passant (6) = 42 plies.
    CHECK_EQ(summary.positionsImported, static_cast<std::uint64_t>(42));
    CHECK_EQ(summary.train.positions + summary.val.positions + summary.test.positions,
             summary.positionsImported);

    const auto trainRecs = slimport_detail::readSplitRecords(std::filesystem::path(outDir) / "train");
    const auto valRecs = slimport_detail::readSplitRecords(std::filesystem::path(outDir) / "val");
    CHECK_EQ(trainRecs.size() + valRecs.size(), static_cast<std::size_t>(42));

    // Game-level split: no gameId appears in both train and val.
    std::set<std::uint32_t> trainGames;
    std::set<std::uint32_t> valGames;
    for (const auto& r : trainRecs) {
        trainGames.insert(r.gameId);
    }
    for (const auto& r : valRecs) {
        valGames.insert(r.gameId);
    }
    for (const std::uint32_t gid : trainGames) {
        CHECK(valGames.count(gid) == 0);
    }

    // Verify every record has valid legal list, one-hot target inside legal list,
    // and alternating value signs along decisive game 1 (White win).
    std::vector<ReplayRecord> all = trainRecs;
    all.insert(all.end(), valRecs.begin(), valRecs.end());
    int scholarCount = 0;
    bool sawPromoQ = false;
    for (const ReplayRecord& r : all) {
        CHECK_EQ(r.policyProbability[0], static_cast<std::uint16_t>(65535));
        CHECK_EQ(r.policyIndex[1], kInvalidPolicyIndex);
        bool targetInLegal = false;
        for (std::uint16_t i = 0; i < r.legalMoveCount; ++i) {
            if (r.legalMoveIndex[i] == r.policyIndex[0]) {
                targetInLegal = true;
                break;
            }
        }
        CHECK(targetInLegal);
        if (r.gameId == 1) {
            ++scholarCount;
            const bool isBlack = (r.flags & 1) != 0;
            CHECK_EQ(r.value, static_cast<std::int8_t>(isBlack ? -1 : 1));
        }
        if (r.gameId == 3 && r.ply == 0) {
            const PolicyIndexParts parts = decodePolicyIndex(r.policyIndex[0]);
            CHECK_EQ(parts.promoClass, 1);  // queen promotion
            sawPromoQ = true;
        }
    }
    CHECK_EQ(scholarCount, 7);
    CHECK(sawPromoQ);

    const std::string manifest = slimport_detail::readText(summary.manifestPath);
    CHECK(manifest.find("\"chessgo-sl-dataset-v1\"") != std::string::npos);
    CHECK(manifest.find("\"unit_fixture\"") != std::string::npos);
    CHECK(manifest.find("\"CC0\"") != std::string::npos);
}

TEST(slimport_fen_topk_cp_and_castling) {
    slimport_detail::TempDir temp;
    temp.writeText("pos.tsv", slimport_detail::kTinyFen);
    const std::string outDir = temp.file("out_fen");

    SlImportConfig cfg;
    cfg.inputPath = temp.file("pos.tsv");
    cfg.outputDir = outDir;
    cfg.format = "fen";
    cfg.source = "engine_fixture";
    cfg.license = "MIT";
    cfg.cpWinThreshold = 100;
    cfg.trainRatio = 1.0;
    cfg.valRatio = 0.0;
    cfg.testRatio = 0.0;

    const SlImportSummary summary = runSlImport(cfg);
    CHECK_EQ(summary.gamesSeen, static_cast<std::uint64_t>(6));
    CHECK_EQ(summary.gamesImported, static_cast<std::uint64_t>(4));
    CHECK_EQ(summary.gamesSkipped, static_cast<std::uint64_t>(2));
    CHECK_EQ(summary.positionsImported, static_cast<std::uint64_t>(4));

    const auto recs = slimport_detail::readSplitRecords(std::filesystem::path(outDir) / "train");
    REQUIRE(recs.size() == 4);

    // Row 0: multi-move top-3 target with cp:35 -> draw (0).
    CHECK_EQ(recs[0].value, static_cast<std::int8_t>(0));
    CHECK_NE(recs[0].policyIndex[0], kInvalidPolicyIndex);
    CHECK_NE(recs[0].policyIndex[1], kInvalidPolicyIndex);
    CHECK_NE(recs[0].policyIndex[2], kInvalidPolicyIndex);
    CHECK_EQ(recs[0].policyIndex[3], kInvalidPolicyIndex);
    CHECK(recs[0].policyProbability[0] > recs[0].policyProbability[1]);
    CHECK(recs[0].policyProbability[1] > recs[0].policyProbability[2]);

    // Row 1: a7a8q promotion with cp:900 -> +1.
    CHECK_EQ(recs[1].value, static_cast<std::int8_t>(1));
    CHECK_EQ(decodePolicyIndex(recs[1].policyIndex[0]).promoClass, 1);

    // Row 2: a1a8 mate in one with explicit WDL 1.
    CHECK_EQ(recs[2].value, static_cast<std::int8_t>(1));

    // Row 3: Black castling e8g8 oriented to rank-flipped (4 -> 6) with value -1.
    CHECK_EQ(recs[3].value, static_cast<std::int8_t>(-1));
    CHECK_EQ(recs[3].flags & 1, 1);
    const PolicyIndexParts castle = decodePolicyIndex(recs[3].policyIndex[0]);
    CHECK_EQ(castle.from, 4);
    CHECK_EQ(castle.to, 6);
    CHECK_EQ(castle.promoClass, 0);
}

}  // namespace chessgo::test
