#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "chessgo/replay.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace replay_detail {

struct TempDir {
    std::filesystem::path dir;

    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("chessgo_replay_test_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::string file(const std::string& name) const { return (dir / name).string(); }
};

ReplayRecord makeRecord(int seed) {
    ReplayRecord record;
    for (std::size_t i = 0; i < record.planes.size(); ++i) {
        record.planes[i] = static_cast<std::uint8_t>((i * 7 + static_cast<std::size_t>(seed) * 13) & 0xFFU);
    }
    for (int i = 0; i < kReplayTopK; ++i) {
        if (i < 6) {
            const int promo = i % 5;
            const int from = (i * 9 + seed) % 64;
            const int to = (i * 17 + seed + 3) % 64;
            record.policyIndex[static_cast<std::size_t>(i)] =
                static_cast<std::uint16_t>((promo << 12) | (from << 6) | to);
            record.policyProbability[static_cast<std::size_t>(i)] =
                static_cast<std::uint16_t>(9000 - i * 1000 + seed * 11);
        } else {
            record.policyIndex[static_cast<std::size_t>(i)] = kInvalidPolicyIndex;
            record.policyProbability[static_cast<std::size_t>(i)] = 0;
        }
    }
    record.value = static_cast<std::int8_t>(seed % 3 - 1);
    record.ply = static_cast<std::uint16_t>(seed * 11 + 1);
    record.flags = static_cast<std::uint8_t>((seed & 1) | ((seed & 2) ? 2 : 0));
    record.gameId = 1000U + static_cast<std::uint32_t>(seed);
    record.generation = 50U + static_cast<std::uint32_t>(seed);
    return record;
}

void expectSameRecord(const ReplayRecord& a, const ReplayRecord& b) {
    CHECK_EQ(a.planes.size(), b.planes.size());
    for (std::size_t i = 0; i < a.planes.size(); ++i) {
        CHECK_EQ(a.planes[i], b.planes[i]);
    }
    for (int i = 0; i < kReplayTopK; ++i) {
        CHECK_EQ(a.policyIndex[static_cast<std::size_t>(i)], b.policyIndex[static_cast<std::size_t>(i)]);
        CHECK_EQ(a.policyProbability[static_cast<std::size_t>(i)],
                 b.policyProbability[static_cast<std::size_t>(i)]);
    }
    CHECK_EQ(a.value, b.value);
    CHECK_EQ(a.flags, b.flags);
    CHECK_EQ(a.gameId, b.gameId);
    CHECK_EQ(a.generation, b.generation);
}

void mutateByte(const std::string& path, std::streamoff offset, std::uint8_t xorMask) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(file.good());
    file.seekg(offset);
    char value = 0;
    file.read(&value, 1);
    REQUIRE(file.good());
    value = static_cast<char>(static_cast<std::uint8_t>(value) ^ xorMask);
    file.seekp(offset);
    file.write(&value, 1);
    file.flush();
    REQUIRE(file.good());
}

}  // namespace replay_detail

TEST(replay_crc32_known_vector) {
    const std::string text = "123456789";
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    CHECK_EQ(replayCrc32(bytes, text.size()), static_cast<std::uint32_t>(0xCBF43926U));
    CHECK_EQ(replayCrc32(bytes, 0), static_cast<std::uint32_t>(0));
}

TEST(replay_shard_roundtrip_and_header_layout) {
    replay_detail::TempDir temp;
    const std::string path = temp.file("shard_test.cgr");

    std::vector<ReplayRecord> records;
    records.push_back(replay_detail::makeRecord(1));
    records.push_back(replay_detail::makeRecord(2));
    records.push_back(replay_detail::makeRecord(3));
    records[0].value = -1;
    records[1].value = 0;
    records[2].value = 1;

    ReplayShardInfo requested;
    requested.generation = 12;
    requested.seed = 0x123456789ABCDEF0ULL;
    requested.workerId = 4;
    requested.gameId = 0x04000019U;
    requested.recordCount = 999;  // overwritten with the actual record count

    const ReplayShardInfo written = writeReplayShard(path, records, requested);
    CHECK_EQ(written.recordCount, static_cast<std::uint32_t>(3));
    CHECK_EQ(written.generation, static_cast<std::uint32_t>(12));
    CHECK_EQ(written.seed, static_cast<std::uint64_t>(0x123456789ABCDEF0ULL));
    CHECK_EQ(written.workerId, static_cast<std::uint32_t>(4));
    CHECK_EQ(written.gameId, static_cast<std::uint32_t>(0x04000019U));
    CHECK_NE(written.crc32, static_cast<std::uint32_t>(0));

    // No temporary file left behind, and the exact expected file size.
    CHECK(!std::filesystem::exists(path + ".tmp"));
    CHECK_EQ(std::filesystem::file_size(path),
             static_cast<std::uintmax_t>(kReplayHeaderSize + 3 * kReplayRecordSize));
    CHECK_EQ(kReplayHeaderSize, static_cast<std::size_t>(64));
    CHECK_EQ(kReplayRecordSize, static_cast<std::size_t>(592));

    // Little-endian magic "CGR1" at byte 0.
    {
        std::ifstream in(path, std::ios::binary);
        std::array<unsigned char, 4> magic{};
        in.read(reinterpret_cast<char*>(magic.data()), 4);
        CHECK_EQ(magic[0], static_cast<unsigned char>('C'));
        CHECK_EQ(magic[1], static_cast<unsigned char>('G'));
        CHECK_EQ(magic[2], static_cast<unsigned char>('R'));
        CHECK_EQ(magic[3], static_cast<unsigned char>('1'));
    }

    ReplayShardInfo readInfo;
    const std::vector<ReplayRecord> read = readReplayShard(path, &readInfo);
    REQUIRE(read.size() == 3);
    CHECK_EQ(readInfo.recordCount, written.recordCount);
    CHECK_EQ(readInfo.generation, written.generation);
    CHECK_EQ(readInfo.seed, written.seed);
    CHECK_EQ(readInfo.workerId, written.workerId);
    CHECK_EQ(readInfo.gameId, written.gameId);
    CHECK_EQ(readInfo.crc32, written.crc32);
    for (std::size_t i = 0; i < records.size(); ++i) {
        replay_detail::expectSameRecord(records[i], read[i]);
    }
    // Explicit polarity check on values / metadata.
    CHECK_EQ(read[0].value, static_cast<std::int8_t>(-1));
    CHECK_EQ(read[1].value, static_cast<std::int8_t>(0));
    CHECK_EQ(read[2].value, static_cast<std::int8_t>(1));
    CHECK_EQ(read[0].ply, records[0].ply);

    // Each serialized record stores CRC32 over its first 588 bytes at offset 588.
    {
        std::ifstream in(path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(kReplayHeaderSize));
        std::vector<std::uint8_t> serialized(kReplayRecordSize);
        in.read(reinterpret_cast<char*>(serialized.data()), static_cast<std::streamsize>(serialized.size()));
        REQUIRE(in.good());
        const std::uint32_t expectedRecordCrc = replayCrc32(serialized.data(), 588);
        CHECK_EQ(read[0].crc32, expectedRecordCrc);
        CHECK(replayCrc32(serialized.data(), 588) != replayCrc32(serialized.data(), 592));
    }

    // A fresh record starts with all sparse policy slots invalid.
    ReplayRecord empty;
    for (int i = 0; i < kReplayTopK; ++i) {
        CHECK_EQ(empty.policyIndex[static_cast<std::size_t>(i)], kInvalidPolicyIndex);
        CHECK_EQ(empty.policyProbability[static_cast<std::size_t>(i)], static_cast<std::uint16_t>(0));
    }
}

TEST(replay_empty_shard_and_overwrite) {
    replay_detail::TempDir temp;
    const std::string path = temp.file("empty.cgr");
    ReplayShardInfo info;
    info.generation = 3;
    const ReplayShardInfo written = writeReplayShard(path, {}, info);
    CHECK_EQ(written.recordCount, static_cast<std::uint32_t>(0));
    CHECK_EQ(written.crc32, static_cast<std::uint32_t>(0));
    CHECK_EQ(std::filesystem::file_size(path), static_cast<std::uintmax_t>(kReplayHeaderSize));

    ReplayShardInfo readInfo;
    const std::vector<ReplayRecord> read = readReplayShard(path, &readInfo);
    CHECK(read.empty());
    CHECK_EQ(readInfo.generation, static_cast<std::uint32_t>(3));

    // Overwriting an existing shard replaces it atomically.
    std::vector<ReplayRecord> one{replay_detail::makeRecord(2)};
    const ReplayShardInfo rewritten = writeReplayShard(path, one, info);
    CHECK_EQ(rewritten.recordCount, static_cast<std::uint32_t>(1));
    const std::vector<ReplayRecord> readOne = readReplayShard(path);
    REQUIRE(readOne.size() == 1);
    replay_detail::expectSameRecord(one[0], readOne[0]);
}

TEST(replay_corruption_is_detected) {
    replay_detail::TempDir temp;
    const std::string path = temp.file("corrupt.cgr");
    std::vector<ReplayRecord> records{replay_detail::makeRecord(1), replay_detail::makeRecord(2)};
    ReplayShardInfo info;
    info.generation = 1;
    (void)writeReplayShard(path, records, info);

    // Missing file.
    CHECK_THROWS_AS(readReplayShard(temp.file("missing.cgr")), std::runtime_error);

    // Flip one bit in the first record's planes: shard CRC and record CRC both fail.
    replay_detail::mutateByte(path, static_cast<std::streamoff>(kReplayHeaderSize + 10), 0x01U);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Rewrite and corrupt a record's stored CRC field: shard CRC check fails first.
    (void)writeReplayShard(path, records, info);
    replay_detail::mutateByte(path, static_cast<std::streamoff>(kReplayHeaderSize + 590), 0xFFU);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Corrupt the shard magic.
    (void)writeReplayShard(path, records, info);
    replay_detail::mutateByte(path, 0, 0xFFU);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Truncated header and truncated payload.
    const std::string shortPath = temp.file("short.cgr");
    {
        std::ofstream out(shortPath, std::ios::binary | std::ios::trunc);
        out.write("CGR", 3);
    }
    CHECK_THROWS_AS(readReplayShard(shortPath), std::runtime_error);

    const std::string truncatedPath = temp.file("truncated.cgr");
    {
        std::ofstream out(truncatedPath, std::ios::binary | std::ios::trunc);
        out.write("CGR1", 4);
    }
    CHECK_THROWS_AS(readReplayShard(truncatedPath), std::runtime_error);
}

}  // namespace chessgo::test
