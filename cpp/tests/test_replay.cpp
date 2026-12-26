#include <algorithm>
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
    std::array<std::uint16_t, 6> targetIndices{};
    for (int i = 0; i < kReplayTopK; ++i) {
        if (i < 6) {
            const int promo = i % 5;
            const int from = (i * 9 + seed) % 64;
            const int to = (i * 17 + seed + 3) % 64;
            const auto index = static_cast<std::uint16_t>((promo << 12) | (from << 6) | to);
            record.policyIndex[static_cast<std::size_t>(i)] = index;
            targetIndices[static_cast<std::size_t>(i)] = index;
            record.policyProbability[static_cast<std::size_t>(i)] =
                static_cast<std::uint16_t>(9000 - i * 1000 + seed * 11);
        } else {
            record.policyIndex[static_cast<std::size_t>(i)] = kInvalidPolicyIndex;
            record.policyProbability[static_cast<std::size_t>(i)] = 0;
        }
    }
    std::sort(targetIndices.begin(), targetIndices.end());
    record.legalMoveCount = static_cast<std::uint16_t>(targetIndices.size());
    record.reserved = 0;
    record.legalMoveIndex.fill(kInvalidPolicyIndex);
    for (std::size_t i = 0; i < targetIndices.size(); ++i) {
        record.legalMoveIndex[i] = targetIndices[i];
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
    CHECK_EQ(a.ply, b.ply);
    CHECK_EQ(a.flags, b.flags);
    CHECK_EQ(a.gameId, b.gameId);
    CHECK_EQ(a.generation, b.generation);
    CHECK_EQ(a.legalMoveCount, b.legalMoveCount);
    CHECK_EQ(a.reserved, b.reserved);
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        CHECK_EQ(a.legalMoveIndex[static_cast<std::size_t>(i)],
                 b.legalMoveIndex[static_cast<std::size_t>(i)]);
    }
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

std::vector<std::uint8_t> readAllBytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    REQUIRE(in.good());
    const std::streamsize size = in.tellg();
    REQUIRE(size >= 0);
    in.seekg(0);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), size);
        REQUIRE(in.good());
    }
    return bytes;
}

void writeAllBytes(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    REQUIRE(out.good());
}

void storeLe32(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        bytes[offset + static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

void refreshAllCrcs(const std::string& path, std::vector<std::uint8_t>& bytes,
                    std::uint32_t recordCount) {
    for (std::uint32_t i = 0; i < recordCount; ++i) {
        const std::size_t start =
            kReplayHeaderSize + static_cast<std::size_t>(i) * kReplayRecordSize;
        storeLe32(bytes, start + kReplayRecordCrcOffset,
                  replayCrc32(bytes.data() + start, kReplayRecordCrcOffset));
    }
    const std::size_t payloadBytes = static_cast<std::size_t>(recordCount) * kReplayRecordSize;
    storeLe32(bytes, 36, replayCrc32(bytes.data() + kReplayHeaderSize, payloadBytes));
    writeAllBytes(path, bytes);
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
    CHECK_EQ(kReplayVersion, static_cast<std::uint16_t>(3));
    CHECK_EQ(kReplayRecordSize, static_cast<std::size_t>(820));
    CHECK_EQ(kReplayRecordCrcOffset, static_cast<std::size_t>(816));

    // Little-endian magic "CGR1" at byte 0 and v3 header layout.
    {
        std::ifstream in(path, std::ios::binary);
        std::array<unsigned char, 12> header{};
        in.read(reinterpret_cast<char*>(header.data()), 12);
        REQUIRE(in.good());
        CHECK_EQ(header[0], static_cast<unsigned char>('C'));
        CHECK_EQ(header[1], static_cast<unsigned char>('G'));
        CHECK_EQ(header[2], static_cast<unsigned char>('R'));
        CHECK_EQ(header[3], static_cast<unsigned char>('1'));
        CHECK_EQ(header[4], static_cast<unsigned char>(3));  // version
        CHECK_EQ(header[5], static_cast<unsigned char>(0));
        CHECK_EQ(header[6], static_cast<unsigned char>(64));  // header size
        CHECK_EQ(header[7], static_cast<unsigned char>(0));
        CHECK_EQ(header[8], static_cast<unsigned char>(0x34));  // record size 820 = 0x0334
        CHECK_EQ(header[9], static_cast<unsigned char>(0x03));
        CHECK_EQ(header[10], static_cast<unsigned char>(0));  // header flags
        CHECK_EQ(header[11], static_cast<unsigned char>(0));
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

    // Each serialized record stores CRC32 over its first 816 bytes at offset 816.
    {
        std::ifstream in(path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(kReplayHeaderSize));
        std::vector<std::uint8_t> serialized(kReplayRecordSize);
        in.read(reinterpret_cast<char*>(serialized.data()), static_cast<std::streamsize>(serialized.size()));
        REQUIRE(in.good());
        const std::uint32_t expectedRecordCrc = replayCrc32(serialized.data(), 816);
        CHECK_EQ(read[0].crc32, expectedRecordCrc);
        CHECK(replayCrc32(serialized.data(), 816) != replayCrc32(serialized.data(), 820));

        // Legal-move fields at offsets 300..815 (v3 layout).
        CHECK_EQ(serialized[300],
                 static_cast<std::uint8_t>(records[0].legalMoveCount & 0xFF));
        CHECK_EQ(serialized[301],
                 static_cast<std::uint8_t>((records[0].legalMoveCount >> 8) & 0xFF));
        CHECK_EQ(serialized[302], static_cast<std::uint8_t>(0));
        CHECK_EQ(serialized[303], static_cast<std::uint8_t>(0));
        for (std::size_t i = 0; i < records[0].legalMoveIndex.size(); ++i) {
            const std::uint16_t value = static_cast<std::uint16_t>(
                serialized[304 + i * 2] | (static_cast<std::uint16_t>(serialized[305 + i * 2]) << 8));
            CHECK_EQ(value, records[0].legalMoveIndex[i]);
        }
        CHECK_EQ(records[0].legalMoveCount, static_cast<std::uint16_t>(6));
    }

    // A fresh record starts with all sparse policy slots and legal list invalid.
    ReplayRecord empty;
    CHECK_EQ(empty.legalMoveCount, static_cast<std::uint16_t>(0));
    CHECK_EQ(empty.reserved, static_cast<std::uint16_t>(0));
    for (int i = 0; i < kReplayTopK; ++i) {
        CHECK_EQ(empty.policyIndex[static_cast<std::size_t>(i)], kInvalidPolicyIndex);
        CHECK_EQ(empty.policyProbability[static_cast<std::size_t>(i)], static_cast<std::uint16_t>(0));
    }
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        CHECK_EQ(empty.legalMoveIndex[static_cast<std::size_t>(i)], kInvalidPolicyIndex);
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
    replay_detail::mutateByte(path, static_cast<std::streamoff>(kReplayHeaderSize + kReplayRecordCrcOffset), 0xFFU);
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

TEST(replay_v2_write_validation_rejects_invalid_records) {
    replay_detail::TempDir temp;
    const std::string path = temp.file("invalid_write.cgr");
    ReplayShardInfo info;
    auto rejects = [&](const ReplayRecord& record) {
        CHECK_THROWS_AS(writeReplayShard(path, std::vector<ReplayRecord>{record}, info),
                        std::runtime_error);
    };
    const ReplayRecord base = replay_detail::makeRecord(2);

    {
        // reserved is the RL start type: 0..7 accepted, above 7 rejected (§5.1).
        ReplayRecord r = base;
        r.reserved = 8;
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.legalMoveCount = static_cast<std::uint16_t>(kReplayMaxLegalMoves + 1);
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.legalMoveIndex[0] = kInvalidPolicyIndex;
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.legalMoveIndex[0] = static_cast<std::uint16_t>(kMaxPolicyIndex + 1);
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.legalMoveIndex[static_cast<std::size_t>(r.legalMoveCount)] = 0;
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.legalMoveIndex[1] = r.legalMoveIndex[0];
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.policyIndex[1] = r.policyIndex[0];
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.policyIndex[0] = static_cast<std::uint16_t>(kMaxPolicyIndex + 1);
        rejects(r);
    }
    {
        ReplayRecord r = base;
        r.policyIndex[kReplayTopK - 1] = kInvalidPolicyIndex;
        r.policyProbability[kReplayTopK - 1] = 1;
        rejects(r);
    }
}

TEST(replay_v3_read_validation_rejects_invalid_records) {
    replay_detail::TempDir temp;
    const std::string path = temp.file("invalid_read.cgr");
    ReplayShardInfo info;
    const std::uint32_t count = 1;
    const std::vector<ReplayRecord> records{replay_detail::makeRecord(2)};
    auto writeValid = [&]() { (void)writeReplayShard(path, records, info); };

    writeValid();
    CHECK_EQ(readReplayShard(path).size(), static_cast<std::size_t>(1));

    // reserved=startType: values 0..7 round-trip; above 7 is rejected on read.
    writeValid();
    auto bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 302] = 3;
    replay_detail::refreshAllCrcs(path, bytes, count);
    {
        const std::vector<ReplayRecord> typed = readReplayShard(path);
        REQUIRE(typed.size() == 1);
        CHECK_EQ(typed[0].reserved, static_cast<std::uint16_t>(3));
    }
    writeValid();
    bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 302] = 8;
    replay_detail::refreshAllCrcs(path, bytes, count);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Active legal index above kMaxPolicyIndex.
    writeValid();
    bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 304] = 0x00;
    bytes[kReplayHeaderSize + 305] = 0x50;  // 20480 = kMaxPolicyIndex + 1
    replay_detail::refreshAllCrcs(path, bytes, count);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Inactive legal slot not padded with 0xFFFF.
    writeValid();
    bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 304 + 6 * 2] = 0x01;
    bytes[kReplayHeaderSize + 304 + 6 * 2 + 1] = 0x00;
    replay_detail::refreshAllCrcs(path, bytes, count);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Duplicate active legal move.
    writeValid();
    bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 304 + 2] = bytes[kReplayHeaderSize + 304];
    bytes[kReplayHeaderSize + 304 + 3] = bytes[kReplayHeaderSize + 305];
    replay_detail::refreshAllCrcs(path, bytes, count);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);

    // Record payload changed while the shard CRC is refreshed but record CRC is stale.
    writeValid();
    bytes = replay_detail::readAllBytes(path);
    bytes[kReplayHeaderSize + 10] ^= 0x01;
    replay_detail::storeLe32(bytes, 36,
                             replayCrc32(bytes.data() + kReplayHeaderSize,
                                         static_cast<std::size_t>(count) * kReplayRecordSize));
    replay_detail::writeAllBytes(path, bytes);
    CHECK_THROWS_AS(readReplayShard(path), std::runtime_error);
}

}  // namespace chessgo::test
