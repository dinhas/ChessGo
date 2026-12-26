#include "chessgo/replay.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace chessgo {

namespace {

void writeLe16(std::uint8_t* out, std::uint16_t value) {
    out[0] = static_cast<std::uint8_t>(value & 0xFF);
    out[1] = static_cast<std::uint8_t>((value >> 8) & 0xFF);
}

void writeLe32(std::uint8_t* out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFF);
    }
}

void writeLe64(std::uint8_t* out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFF);
    }
}

std::uint16_t readLe16(const std::uint8_t* in) {
    return static_cast<std::uint16_t>(in[0]) | static_cast<std::uint16_t>(in[1]) << 8;
}

std::uint32_t readLe32(const std::uint8_t* in) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(in[i]) << (8 * i);
    }
    return value;
}

std::uint64_t readLe64(const std::uint8_t* in) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(in[i]) << (8 * i);
    }
    return value;
}

bool isCanonicalPolicyIndex(std::uint16_t index) {
    return index != kInvalidPolicyIndex && index <= kMaxPolicyIndex;
}

void validateRecord(const ReplayRecord& record) {
    // reserved carries the RL start type (0 startpos .. 7 phaseB, §5.1).
    if (record.reserved > 7) {
        throw std::runtime_error("replay record reserved (start type) field exceeds 7");
    }
    if (record.legalMoveCount > static_cast<std::uint16_t>(kReplayMaxLegalMoves)) {
        throw std::runtime_error("legalMoveCount exceeds replay record capacity");
    }

    std::vector<std::uint16_t> activeLegal;
    activeLegal.reserve(record.legalMoveCount);
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        const std::uint16_t index = record.legalMoveIndex[static_cast<std::size_t>(i)];
        if (i < static_cast<int>(record.legalMoveCount)) {
            if (!isCanonicalPolicyIndex(index)) {
                throw std::runtime_error("active legal move index is not canonical");
            }
            activeLegal.push_back(index);
        } else if (index != kInvalidPolicyIndex) {
            throw std::runtime_error("unused legal move slot is not padded with 0xFFFF");
        }
    }
    std::sort(activeLegal.begin(), activeLegal.end());
    if (std::adjacent_find(activeLegal.begin(), activeLegal.end()) != activeLegal.end()) {
        throw std::runtime_error("duplicate legal move index in replay record");
    }

    std::vector<std::uint16_t> targetIndices;
    targetIndices.reserve(kReplayTopK);
    for (int i = 0; i < kReplayTopK; ++i) {
        const std::uint16_t index = record.policyIndex[static_cast<std::size_t>(i)];
        const std::uint16_t probability = record.policyProbability[static_cast<std::size_t>(i)];
        if (index == kInvalidPolicyIndex) {
            if (probability != 0) {
                throw std::runtime_error("unused policy target slot must have zero probability");
            }
            continue;
        }
        if (!isCanonicalPolicyIndex(index)) {
            throw std::runtime_error("policy target index is not canonical");
        }
        targetIndices.push_back(index);
    }
    std::sort(targetIndices.begin(), targetIndices.end());
    if (std::adjacent_find(targetIndices.begin(), targetIndices.end()) != targetIndices.end()) {
        throw std::runtime_error("duplicate policy target index in replay record");
    }
}

std::array<std::uint8_t, kReplayRecordSize> serializeRecord(const ReplayRecord& record) {
    std::array<std::uint8_t, kReplayRecordSize> buffer{};
    std::copy(record.planes.begin(), record.planes.end(), buffer.begin());
    // Field offsets follow the plane bytes (v3: 160 plane bytes, ADR-011).
    constexpr std::size_t kEb = static_cast<std::size_t>(kEncodedBytes);
    for (int i = 0; i < kReplayTopK; ++i) {
        writeLe16(buffer.data() + kEb + i * 2, record.policyIndex[static_cast<std::size_t>(i)]);
        writeLe16(buffer.data() + kEb + 64 + i * 2, record.policyProbability[static_cast<std::size_t>(i)]);
    }
    buffer[kEb + 128] = static_cast<std::uint8_t>(record.value);
    writeLe16(buffer.data() + kEb + 129, record.ply);
    buffer[kEb + 131] = record.flags;
    writeLe32(buffer.data() + kEb + 132, record.gameId);
    writeLe32(buffer.data() + kEb + 136, record.generation);
    writeLe16(buffer.data() + kEb + 140, record.legalMoveCount);
    writeLe16(buffer.data() + kEb + 142, record.reserved);
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        writeLe16(buffer.data() + kEb + 144 + i * 2, record.legalMoveIndex[static_cast<std::size_t>(i)]);
    }
    writeLe32(buffer.data() + kReplayRecordCrcOffset, replayCrc32(buffer.data(), kReplayRecordCrcOffset));
    return buffer;
}

ReplayRecord deserializeRecord(const std::uint8_t* buffer) {
    ReplayRecord record;
    std::copy(buffer, buffer + kEncodedBytes, record.planes.begin());
    constexpr std::size_t kEb = static_cast<std::size_t>(kEncodedBytes);
    for (int i = 0; i < kReplayTopK; ++i) {
        record.policyIndex[static_cast<std::size_t>(i)] = readLe16(buffer + kEb + i * 2);
        record.policyProbability[static_cast<std::size_t>(i)] = readLe16(buffer + kEb + 64 + i * 2);
    }
    record.value = static_cast<std::int8_t>(buffer[kEb + 128]);
    record.ply = readLe16(buffer + kEb + 129);
    record.flags = buffer[kEb + 131];
    record.gameId = readLe32(buffer + kEb + 132);
    record.generation = readLe32(buffer + kEb + 136);
    record.legalMoveCount = readLe16(buffer + kEb + 140);
    record.reserved = readLe16(buffer + kEb + 142);
    for (int i = 0; i < kReplayMaxLegalMoves; ++i) {
        record.legalMoveIndex[static_cast<std::size_t>(i)] = readLe16(buffer + kEb + 144 + i * 2);
    }
    record.crc32 = readLe32(buffer + kReplayRecordCrcOffset);
    return record;
}

}  // namespace

std::uint32_t replayCrc32(const std::uint8_t* data, std::size_t size) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t crc = i;
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc & 1U) ? (0xEDB88320U ^ (crc >> 1)) : (crc >> 1);
            }
            values[i] = crc;
        }
        return values;
    }();

    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

ReplayShardInfo writeReplayShard(const std::string& path, const std::vector<ReplayRecord>& records,
                                 const ReplayShardInfo& info) {
    std::vector<std::uint8_t> recordBytes;
    recordBytes.reserve(records.size() * kReplayRecordSize);
    for (std::size_t i = 0; i < records.size(); ++i) {
        try {
            validateRecord(records[i]);
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("invalid replay record " + std::to_string(i) + ": " + error.what());
        }
        const auto serialized = serializeRecord(records[i]);
        recordBytes.insert(recordBytes.end(), serialized.begin(), serialized.end());
    }

    ReplayShardInfo result = info;
    result.recordCount = static_cast<std::uint32_t>(records.size());
    result.crc32 = replayCrc32(recordBytes.data(), recordBytes.size());

    std::array<std::uint8_t, kReplayHeaderSize> header{};
    writeLe32(header.data() + 0, kReplayMagic);
    writeLe16(header.data() + 4, kReplayVersion);
    writeLe16(header.data() + 6, static_cast<std::uint16_t>(kReplayHeaderSize));
    writeLe16(header.data() + 8, static_cast<std::uint16_t>(kReplayRecordSize));
    writeLe16(header.data() + 10, 0);
    writeLe32(header.data() + 12, result.recordCount);
    writeLe32(header.data() + 16, result.generation);
    writeLe32(header.data() + 20, result.workerId);
    writeLe32(header.data() + 24, result.gameId);
    writeLe64(header.data() + 28, result.seed);
    writeLe32(header.data() + 36, result.crc32);

    const std::filesystem::path target(path);
    const std::filesystem::path temporary = target.string() + ".tmp";
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot open replay shard for writing: " + temporary.string());
        }
        out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        if (!recordBytes.empty()) {
            out.write(reinterpret_cast<const char*>(recordBytes.data()),
                      static_cast<std::streamsize>(recordBytes.size()));
        }
        out.flush();
        if (!out) {
            throw std::runtime_error("failed while writing replay shard: " + temporary.string());
        }
        out.close();
        if (!out) {
            throw std::runtime_error("failed to close replay shard: " + temporary.string());
        }

        std::error_code ec;
        std::filesystem::remove(target, ec);
        ec.clear();
        std::filesystem::rename(temporary, target, ec);
        if (ec) {
            std::filesystem::remove(temporary, ec);
            throw std::runtime_error("cannot rename replay shard into place: " + target.string());
        }
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
    return result;
}

std::vector<ReplayRecord> readReplayShard(const std::string& path, ReplayShardInfo* info) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open replay shard: " + path);
    }

    std::array<std::uint8_t, kReplayHeaderSize> header{};
    in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!in) {
        throw std::runtime_error("truncated replay shard header: " + path);
    }
    if (readLe32(header.data() + 0) != kReplayMagic) {
        throw std::runtime_error("bad replay shard magic: " + path);
    }
    if (readLe16(header.data() + 4) != kReplayVersion) {
        throw std::runtime_error("unsupported replay shard version: " + path);
    }
    if (readLe16(header.data() + 6) != kReplayHeaderSize || readLe16(header.data() + 8) != kReplayRecordSize) {
        throw std::runtime_error("unexpected replay shard layout: " + path);
    }

    if (readLe16(header.data() + 10) != 0) {
        throw std::runtime_error("non-zero reserved replay header field: " + path);
    }
    for (std::size_t i = 40; i < kReplayHeaderSize; ++i) {
        if (header[i] != 0) {
            throw std::runtime_error("non-zero reserved replay header bytes: " + path);
        }
    }

    ReplayShardInfo metadata;
    metadata.recordCount = readLe32(header.data() + 12);
    metadata.generation = readLe32(header.data() + 16);
    metadata.workerId = readLe32(header.data() + 20);
    metadata.gameId = readLe32(header.data() + 24);
    metadata.seed = readLe64(header.data() + 28);
    metadata.crc32 = readLe32(header.data() + 36);

    const std::size_t byteCount = static_cast<std::size_t>(metadata.recordCount) * kReplayRecordSize;
    std::vector<std::uint8_t> recordBytes(byteCount);
    if (byteCount > 0) {
        in.read(reinterpret_cast<char*>(recordBytes.data()), static_cast<std::streamsize>(byteCount));
        if (!in) {
            throw std::runtime_error("truncated replay shard records: " + path);
        }
    }
    char trailing = 0;
    if (in.read(&trailing, 1)) {
        throw std::runtime_error("unexpected trailing bytes in replay shard: " + path);
    }
    if (replayCrc32(recordBytes.data(), recordBytes.size()) != metadata.crc32) {
        throw std::runtime_error("replay shard checksum mismatch: " + path);
    }

    std::vector<ReplayRecord> records;
    records.reserve(metadata.recordCount);
    for (std::uint32_t i = 0; i < metadata.recordCount; ++i) {
        const std::uint8_t* buffer = recordBytes.data() + static_cast<std::size_t>(i) * kReplayRecordSize;
        const std::uint32_t expected = readLe32(buffer + kReplayRecordCrcOffset);
        if (replayCrc32(buffer, kReplayRecordCrcOffset) != expected) {
            throw std::runtime_error("replay record checksum mismatch in " + path + " at index " +
                                     std::to_string(i));
        }
        ReplayRecord record = deserializeRecord(buffer);
        try {
            validateRecord(record);
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("invalid replay record in " + path + " at index " + std::to_string(i) +
                                     ": " + error.what());
        }
        records.push_back(std::move(record));
    }

    if (info != nullptr) {
        *info = metadata;
    }
    return records;
}

}  // namespace chessgo
