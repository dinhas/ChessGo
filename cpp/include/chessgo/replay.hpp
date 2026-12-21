#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/encoding.hpp"

namespace chessgo {

// Compact, fixed-size replay shards. The format is documented in
// docs/replay.md and mirrored by python/chessgo/replay.py.
inline constexpr std::uint32_t kReplayMagic = 0x31524743;  // bytes "CGR1"
inline constexpr std::uint16_t kReplayVersion = 3;
inline constexpr int kReplayTopK = 32;
inline constexpr int kReplayMaxLegalMoves = kMaxLegalMoves;  // 256
inline constexpr std::size_t kReplayHeaderSize = 64;
// Planes (160) + policy index/probability (128) + metadata (16) + legal
// move list (512) + CRC32 (4) = 820 bytes (v3, 20-plane encoding — ADR-011).
inline constexpr std::size_t kReplayRecordSize = static_cast<std::size_t>(kEncodedBytes) + 660;
inline constexpr std::size_t kReplayRecordCrcOffset = kReplayRecordSize - 4;

struct ReplayRecord {
    ReplayRecord() {
        policyIndex.fill(kInvalidPolicyIndex);
        legalMoveIndex.fill(kInvalidPolicyIndex);
    }

    std::array<std::uint8_t, kEncodedBytes> planes{};
    std::array<std::uint16_t, kReplayTopK> policyIndex{};
    std::array<std::uint16_t, kReplayTopK> policyProbability{};
    std::int8_t value = 0;  // -1, 0, +1 from the side-to-move perspective
    std::uint16_t ply = 0;
    std::uint8_t flags = 0;  // bit 0: side to move is Black; bit 1: adjudicated
    std::uint32_t gameId = 0;
    std::uint32_t generation = 0;
    std::uint16_t legalMoveCount = 0;
    std::uint16_t reserved = 0;
    std::array<std::uint16_t, kReplayMaxLegalMoves> legalMoveIndex;
    std::uint32_t crc32 = 0;
};

struct ReplayShardInfo {
    std::uint32_t recordCount = 0;
    std::uint32_t generation = 0;
    std::uint64_t seed = 0;
    std::uint32_t workerId = 0;
    std::uint32_t gameId = 0;
    std::uint32_t crc32 = 0;
};

// Writes the shard atomically (temporary file + rename) and returns the filled
// metadata, including the shard CRC32.
ReplayShardInfo writeReplayShard(const std::string& path, const std::vector<ReplayRecord>& records,
                                 const ReplayShardInfo& info);

// Reads and verifies a shard. Throws std::runtime_error on malformed input or a
// checksum mismatch.
std::vector<ReplayRecord> readReplayShard(const std::string& path, ReplayShardInfo* info = nullptr);

std::uint32_t replayCrc32(const std::uint8_t* data, std::size_t size);

}  // namespace chessgo
