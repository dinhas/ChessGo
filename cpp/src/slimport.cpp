#include "chessgo/slimport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/game.hpp"
#include "chessgo/replay.hpp"

namespace chessgo {

namespace {

std::uint64_t splitMix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

std::string jsonEscape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (unsigned char ch : text) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4) & 0x0F]);
                    out.push_back(kHex[ch & 0x0F]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string_view trimAscii(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool tryParseInt(std::string_view sv, int& out) {
    sv = trimAscii(sv);
    if (sv.empty()) {
        return false;
    }
    try {
        std::size_t consumed = 0;
        const std::string copy(sv);
        const int val = std::stoi(copy, &consumed);
        if (consumed != copy.size()) {
            return false;
        }
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool tryParseDouble(std::string_view sv, double& out) {
    sv = trimAscii(sv);
    if (sv.empty()) {
        return false;
    }
    try {
        std::size_t consumed = 0;
        const std::string copy(sv);
        const double val = std::stod(copy, &consumed);
        if (consumed != copy.size() || !std::isfinite(val)) {
            return false;
        }
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<std::string_view> splitChar(std::string_view text, char delim) {
    std::vector<std::string_view> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t pos = text.find(delim, start);
        if (pos == std::string_view::npos) {
            parts.push_back(text.substr(start));
            break;
        }
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

std::uint64_t hashString(std::string_view sv) noexcept {
    std::uint64_t h = 1469598103934665603ULL;  // FNV-1a offset basis
    for (unsigned char ch : sv) {
        h ^= static_cast<std::uint64_t>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::uint16_t> legalIndicesFromMoves(const std::vector<Move>& legal, Color perspective) {
    std::vector<MoveVisit> visits;
    visits.reserve(legal.size());
    for (const Move m : legal) {
        MoveVisit v;
        v.move = m;
        visits.push_back(v);
    }
    return makeLegalMoveIndices(visits, perspective);
}

void fillOneHotPolicy(ReplayRecord& record, std::uint16_t moveIdx) {
    record.policyIndex.fill(kInvalidPolicyIndex);
    record.policyProbability.fill(0);
    record.policyIndex[0] = moveIdx;
    record.policyProbability[0] = 65535;
}

void fillMultiPolicy(ReplayRecord& record, const std::vector<std::pair<std::uint16_t, double>>& entries) {
    record.policyIndex.fill(kInvalidPolicyIndex);
    record.policyProbability.fill(0);
    if (entries.empty()) {
        return;
    }

    // Deduplicate by keeping the maximum weight for duplicate indices.
    std::vector<std::pair<std::uint16_t, double>> merged;
    merged.reserve(entries.size());
    for (const auto& [idx, rawW] : entries) {
        if (!std::isfinite(rawW) || rawW <= 0.0) {
            continue;
        }
        auto it = std::find_if(merged.begin(), merged.end(),
                               [&](const auto& item) { return item.first == idx; });
        if (it == merged.end()) {
            merged.emplace_back(idx, rawW);
        } else if (rawW > it->second) {
            it->second = rawW;
        }
    }
    if (merged.empty()) {
        return;
    }

    std::sort(merged.begin(), merged.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });

    const std::size_t count = std::min<std::size_t>(merged.size(), static_cast<std::size_t>(kReplayTopK));
    double total = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        total += merged[i].second;
    }
    if (!(total > 0.0)) {
        return;
    }

    for (std::size_t i = 0; i < count; ++i) {
        int q = static_cast<int>(std::lround((merged[i].second / total) * 65535.0));
        q = std::clamp(q, 1, 65535);
        record.policyIndex[i] = merged[i].first;
        record.policyProbability[i] = static_cast<std::uint16_t>(q);
    }
}

void writeTextAtomic(const std::filesystem::path& path, const std::string& content) {
    const std::filesystem::path temp = path.string() + ".tmp";
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open file for writing: " + temp.string());
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out) {
        throw std::runtime_error("failed while writing file: " + temp.string());
    }
    out.close();
    std::error_code ec;
    std::filesystem::remove(path, ec);
    ec.clear();
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::filesystem::remove(temp, ec);
        throw std::runtime_error("cannot rename file into place: " + path.string());
    }
}

struct ShardEntryMeta {
    std::string split;
    std::string file;
    std::uint32_t records = 0;
    std::uint64_t games = 0;
    std::uint32_t crc32 = 0;
    std::uint32_t generation = 0;
};

class SplitWriter {
   public:
    SplitWriter(const SlImportConfig& config, std::string splitName, std::string valueMode,
                std::vector<ShardEntryMeta>& allShards)
        : config_(config),
          splitName_(std::move(splitName)),
          valueMode_(std::move(valueMode)),
          splitDir_(std::filesystem::path(config.outputDir) / splitName_),
          allShards_(allShards) {}

    void addGameRecords(const std::vector<ReplayRecord>& gameRecords) {
        if (gameRecords.empty()) {
            return;
        }
        std::filesystem::create_directories(splitDir_);
        ++totalGames_;
        ++bufferedGames_;
        for (const ReplayRecord& rec : gameRecords) {
            buffer_.push_back(rec);
            ++totalPositions_;
            if (buffer_.size() >= static_cast<std::size_t>(config_.shardSize)) {
                flush();
            }
        }
    }

    void flush() {
        if (buffer_.empty()) {
            return;
        }
        std::filesystem::create_directories(splitDir_);
        std::ostringstream nameStream;
        nameStream << "sl_" << splitName_ << "_" << std::setw(6) << std::setfill('0') << shardIndex_ << ".cgr";
        const std::string fileName = nameStream.str();
        const std::filesystem::path shardPath = splitDir_ / fileName;

        ReplayShardInfo info;
        info.generation = config_.generation;
        info.workerId = 0;
        info.gameId = shardIndex_;
        info.seed = splitMix64(config_.splitSeed ^ hashString(splitName_) ^ shardIndex_);

        const ReplayShardInfo written = writeReplayShard(shardPath.string(), buffer_, info);

        std::ostringstream sidecar;
        sidecar << "{\n"
                << "  \"file\": \"" << jsonEscape(fileName) << "\",\n"
                << "  \"records\": " << written.recordCount << ",\n"
                << "  \"crc32\": " << written.crc32 << ",\n"
                << "  \"generation\": " << written.generation << ",\n"
                << "  \"worker\": " << written.workerId << ",\n"
                << "  \"game\": " << written.gameId << ",\n"
                << "  \"seed\": " << written.seed << ",\n"
                << "  \"split\": \"" << jsonEscape(splitName_) << "\",\n"
                << "  \"source\": \"" << jsonEscape(config_.source) << "\",\n"
                << "  \"license\": \"" << jsonEscape(config_.license) << "\",\n"
                << "  \"format\": \"" << jsonEscape(config_.format) << "\",\n"
                << "  \"valueMode\": \"" << jsonEscape(valueMode_) << "\",\n"
                << "  \"games\": " << bufferedGames_ << "\n"
                << "}\n";
        writeTextAtomic(splitDir_ / (fileName + ".json"), sidecar.str());

        ShardEntryMeta meta;
        meta.split = splitName_;
        meta.file = splitName_ + "/" + fileName;
        meta.records = written.recordCount;
        meta.games = bufferedGames_;
        meta.crc32 = written.crc32;
        meta.generation = written.generation;
        allShards_.push_back(meta);
        summary_.shardFiles.push_back(meta.file);
        ++summary_.shards;

        buffer_.clear();
        bufferedGames_ = 0;
        ++shardIndex_;
    }

    SlSplitSummary finalize() {
        flush();
        summary_.split = splitName_;
        summary_.games = totalGames_;
        summary_.positions = totalPositions_;
        return summary_;
    }

   private:
    const SlImportConfig& config_;
    std::string splitName_;
    std::string valueMode_;
    std::filesystem::path splitDir_;
    std::vector<ShardEntryMeta>& allShards_;
    std::vector<ReplayRecord> buffer_;
    std::uint64_t bufferedGames_ = 0;
    std::uint64_t totalGames_ = 0;
    std::uint64_t totalPositions_ = 0;
    std::uint32_t shardIndex_ = 0;
    SlSplitSummary summary_;
};

void validateConfig(const SlImportConfig& config) {
    if (config.inputPath.empty()) {
        throw std::invalid_argument("--input is required");
    }
    if (config.outputDir.empty()) {
        throw std::invalid_argument("--output-dir is required");
    }
    if (config.format != "pgn" && config.format != "fen") {
        throw std::invalid_argument("--format must be 'pgn' or 'fen'");
    }
    if (config.shardSize == 0) {
        throw std::invalid_argument("--shard-size must be >= 1");
    }
    if (config.sampleEvery < 1) {
        throw std::invalid_argument("--sample-every must be >= 1");
    }
    if (config.minPlies < 0 || config.maxPlies < 1 || config.skipPlies < 0) {
        throw std::invalid_argument("invalid ply filter bounds");
    }
    if (config.cpWinThreshold < 0) {
        throw std::invalid_argument("--cp-win-threshold must be >= 0");
    }
    const double sum = config.trainRatio + config.valRatio + config.testRatio;
    if (config.trainRatio < 0.0 || config.valRatio < 0.0 || config.testRatio < 0.0 || !(sum > 0.0)) {
        throw std::invalid_argument("split ratios must be non-negative and sum to > 0");
    }
}

void writeManifest(const SlImportConfig& config, const SlImportSummary& summary,
                   const std::vector<ShardEntryMeta>& shards, const std::string& valueMode) {
    std::ostringstream out;
    out << "{\n"
        << "  \"format\": \"chessgo-sl-dataset-v1\",\n"
        << "  \"replayVersion\": " << kReplayVersion << ",\n"
        << "  \"source\": \"" << jsonEscape(config.source) << "\",\n"
        << "  \"license\": \"" << jsonEscape(config.license) << "\",\n"
        << "  \"inputFormat\": \"" << jsonEscape(config.format) << "\",\n"
        << "  \"valueMode\": \"" << jsonEscape(valueMode) << "\",\n"
        << "  \"splitSeed\": " << config.splitSeed << ",\n"
        << "  \"ratios\": {\"train\": " << config.trainRatio << ", \"val\": " << config.valRatio
        << ", \"test\": " << config.testRatio << "},\n"
        << "  \"filters\": {\n"
        << "    \"minElo\": " << config.minElo << ",\n"
        << "    \"minPlies\": " << config.minPlies << ",\n"
        << "    \"maxPlies\": " << config.maxPlies << ",\n"
        << "    \"skipPlies\": " << config.skipPlies << ",\n"
        << "    \"sampleEvery\": " << config.sampleEvery << ",\n"
        << "    \"skipDraws\": " << (config.skipDraws ? "true" : "false") << ",\n"
        << "    \"cpWinThreshold\": " << config.cpWinThreshold << "\n"
        << "  },\n"
        << "  \"totals\": {\n"
        << "    \"gamesSeen\": " << summary.gamesSeen << ",\n"
        << "    \"gamesImported\": " << summary.gamesImported << ",\n"
        << "    \"gamesSkipped\": " << summary.gamesSkipped << ",\n"
        << "    \"positionsImported\": " << summary.positionsImported << ",\n"
        << "    \"positionsSkipped\": " << summary.positionsSkipped << ",\n"
        << "    \"whiteWins\": " << summary.whiteWins << ",\n"
        << "    \"blackWins\": " << summary.blackWins << ",\n"
        << "    \"draws\": " << summary.draws << "\n"
        << "  },\n"
        << "  \"splits\": {\n"
        << "    \"train\": {\"games\": " << summary.train.games << ", \"positions\": " << summary.train.positions
        << ", \"shards\": " << summary.train.shards << "},\n"
        << "    \"val\": {\"games\": " << summary.val.games << ", \"positions\": " << summary.val.positions
        << ", \"shards\": " << summary.val.shards << "},\n"
        << "    \"test\": {\"games\": " << summary.test.games << ", \"positions\": " << summary.test.positions
        << ", \"shards\": " << summary.test.shards << "}\n"
        << "  },\n"
        << "  \"shards\": [\n";
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const ShardEntryMeta& s = shards[i];
        out << "    {\"split\": \"" << jsonEscape(s.split) << "\", \"file\": \"" << jsonEscape(s.file)
            << "\", \"records\": " << s.records << ", \"games\": " << s.games << ", \"crc32\": " << s.crc32
            << ", \"generation\": " << s.generation << "}";
        if (i + 1 < shards.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "  ]\n"
        << "}\n";
    writeTextAtomic(std::filesystem::path(config.outputDir) / "dataset_manifest.json", out.str());
}

class SlPgnVisitor final : public chess::pgn::Visitor {
   public:
    SlPgnVisitor(const SlImportConfig& config, SlImportSummary& summary, SplitWriter& trainWriter,
                 SplitWriter& valWriter, SplitWriter& testWriter)
        : config_(config),
          summary_(summary),
          trainWriter_(trainWriter),
          valWriter_(valWriter),
          testWriter_(testWriter) {}

    bool limitReached() const noexcept {
        if (config_.maxGames > 0 && summary_.gamesImported >= config_.maxGames) {
            return true;
        }
        if (config_.maxPositions > 0 && summary_.positionsImported >= config_.maxPositions) {
            return true;
        }
        return false;
    }

    void startPgn() override {
        ++summary_.gamesSeen;
        invalid_ = false;
        hasResult_ = false;
        whiteResult_ = 0;
        hasWhiteElo_ = false;
        hasBlackElo_ = false;
        whiteElo_ = 0;
        blackElo_ = 0;
        startFen_.clear();
        siteKey_.clear();
        ply_ = 0;
        truncated_ = false;
        records_.clear();
        game_ = Game();
        history_.clear();
        movesStarted_ = false;
    }

    void header(std::string_view key, std::string_view value) override {
        if (key == "Result") {
            if (value == "1-0") {
                hasResult_ = true;
                whiteResult_ = 1;
            } else if (value == "0-1") {
                hasResult_ = true;
                whiteResult_ = -1;
            } else if (value == "1/2-1/2") {
                hasResult_ = true;
                whiteResult_ = 0;
            } else {
                hasResult_ = false;
            }
        } else if (key == "FEN") {
            startFen_.assign(value);
        } else if (key == "WhiteElo") {
            int parsed = 0;
            if (tryParseInt(value, parsed)) {
                hasWhiteElo_ = true;
                whiteElo_ = parsed;
            }
        } else if (key == "BlackElo") {
            int parsed = 0;
            if (tryParseInt(value, parsed)) {
                hasBlackElo_ = true;
                blackElo_ = parsed;
            }
        } else if (key == "Site" || key == "GameId") {
            siteKey_.assign(value);
        }
    }

    void startMoves() override {
        if (limitReached()) {
            invalid_ = true;
            skipPgn(true);
            return;
        }
        if (!hasResult_ && config_.skipUnfinished) {
            invalid_ = true;
            skipPgn(true);
            return;
        }
        if (config_.skipDraws && hasResult_ && whiteResult_ == 0) {
            invalid_ = true;
            skipPgn(true);
            return;
        }
        if (config_.minElo > 0) {
            if (!hasWhiteElo_ || !hasBlackElo_ || whiteElo_ < config_.minElo || blackElo_ < config_.minElo) {
                invalid_ = true;
                skipPgn(true);
                return;
            }
        }
        try {
            game_ = startFen_.empty() ? Game() : Game(startFen_);
        } catch (...) {
            invalid_ = true;
            skipPgn(true);
            return;
        }
        history_.clear();
        history_.push(game_.board());
        movesStarted_ = true;
    }

    void move(std::string_view san, std::string_view /*comment*/) override {
        if (invalid_ || !movesStarted_ || san.empty()) {
            return;
        }
        if (ply_ >= config_.maxPlies) {
            truncated_ = true;
            return;
        }

        const Board& board = game_.board();
        const Color stm = board.sideToMove();
        chess::Movelist parsedMoves;
        Move move(Move::NO_MOVE);
        try {
            move = chess::uci::parseSan(board, san, parsedMoves);
        } catch (...) {
            invalid_ = true;
            return;
        }
        if (move == Move(Move::NO_MOVE)) {
            invalid_ = true;
            return;
        }

        const std::vector<Move> legal = game_.legalMoves();
        if (std::find(legal.begin(), legal.end(), move) == legal.end()) {
            invalid_ = true;
            return;
        }

        const bool keepPly = (ply_ >= config_.skipPlies) &&
                             (((ply_ - config_.skipPlies) % config_.sampleEvery) == 0);
        if (keepPly) {
            std::vector<std::uint16_t> legalIndices;
            try {
                legalIndices = legalIndicesFromMoves(legal, stm);
            } catch (...) {
                invalid_ = true;
                return;
            }
            ReplayRecord rec;
            rec.planes = encodePosition(board, history_).bytes();
            fillOneHotPolicy(rec, policyIndex(move, stm));
            rec.legalMoveCount = static_cast<std::uint16_t>(legalIndices.size());
            rec.reserved = 0;
            for (std::size_t i = 0; i < legalIndices.size(); ++i) {
                rec.legalMoveIndex[i] = legalIndices[i];
            }
            rec.ply = static_cast<std::uint16_t>(std::min(ply_, 65535));
            rec.flags = static_cast<std::uint8_t>(stm == Color::BLACK ? 1 : 0);
            rec.gameId = static_cast<std::uint32_t>(summary_.gamesSeen & 0xFFFFFFFFULL);
            rec.generation = config_.generation;
            // Side-to-move perspective outcome filled once game finishes.
            rec.value = static_cast<std::int8_t>(stm == Color::WHITE ? whiteResult_ : -whiteResult_);
            records_.push_back(std::move(rec));
        }

        if (!game_.play(move)) {
            invalid_ = true;
            return;
        }
        history_.push(game_.board());
        ++ply_;
    }

    void endPgn() override {
        if (limitReached() || invalid_ || !movesStarted_ || ply_ < config_.minPlies || records_.empty()) {
            if (!limitReached()) {
                ++summary_.gamesSkipped;
            }
            return;
        }

        if (config_.maxPositions > 0) {
            const std::uint64_t remaining = config_.maxPositions - summary_.positionsImported;
            if (remaining == 0) {
                return;
            }
            if (records_.size() > static_cast<std::size_t>(remaining)) {
                records_.resize(static_cast<std::size_t>(remaining));
            }
        }

        if (truncated_ && config_.markTruncatedAdjudicated) {
            for (ReplayRecord& rec : records_) {
                rec.flags = static_cast<std::uint8_t>(rec.flags | 2U);
                rec.value = 0;
            }
        }

        const std::uint64_t gameKey =
            siteKey_.empty() ? summary_.gamesSeen : hashString(siteKey_ + "|" + startFen_);
        const int split =
            assignSlSplit(config_.splitSeed, gameKey, config_.trainRatio, config_.valRatio, config_.testRatio);
        if (split == 0) {
            trainWriter_.addGameRecords(records_);
        } else if (split == 1) {
            valWriter_.addGameRecords(records_);
        } else {
            testWriter_.addGameRecords(records_);
        }

        ++summary_.gamesImported;
        summary_.positionsImported += static_cast<std::uint64_t>(records_.size());
        if (whiteResult_ > 0) {
            ++summary_.whiteWins;
        } else if (whiteResult_ < 0) {
            ++summary_.blackWins;
        } else {
            ++summary_.draws;
        }
    }

   private:
    const SlImportConfig& config_;
    SlImportSummary& summary_;
    SplitWriter& trainWriter_;
    SplitWriter& valWriter_;
    SplitWriter& testWriter_;

    bool invalid_ = false;
    bool hasResult_ = false;
    int whiteResult_ = 0;
    bool hasWhiteElo_ = false;
    bool hasBlackElo_ = false;
    int whiteElo_ = 0;
    int blackElo_ = 0;
    bool movesStarted_ = false;
    bool truncated_ = false;
    int ply_ = 0;
    std::string startFen_;
    std::string siteKey_;
    Game game_;
    PositionHistory history_;
    std::vector<ReplayRecord> records_;
};

bool parseValueToken(std::string_view raw, int cpWinThreshold, std::int8_t& outWdl) {
    raw = trimAscii(raw);
    if (raw.empty()) {
        return false;
    }
    if (raw.rfind("cp:", 0) == 0 || raw.rfind("CP:", 0) == 0) {
        double cp = 0.0;
        if (!tryParseDouble(raw.substr(3), cp)) {
            return false;
        }
        outWdl = cpToWdlValue(cp, cpWinThreshold);
        return true;
    }
    if (raw == "1" || raw == "+1" || raw == "win" || raw == "W") {
        outWdl = 1;
        return true;
    }
    if (raw == "0" || raw == "draw" || raw == "D") {
        outWdl = 0;
        return true;
    }
    if (raw == "-1" || raw == "loss" || raw == "L") {
        outWdl = -1;
        return true;
    }
    // Plain number outside {-1, 0, +1} is rejected unless prefixed with cp:.
    return false;
}

void importFenFile(const SlImportConfig& config, SlImportSummary& summary, SplitWriter& trainWriter,
                   SplitWriter& valWriter, SplitWriter& testWriter) {
    std::ifstream in(config.inputPath);
    if (!in) {
        throw std::runtime_error("cannot open input file: " + config.inputPath);
    }

    std::string line;
    std::uint64_t lineNo = 0;
    while (std::getline(in, line)) {
        if (config.maxPositions > 0 && summary.positionsImported >= config.maxPositions) {
            break;
        }
        if (config.maxGames > 0 && summary.gamesImported >= config.maxGames) {
            break;
        }
        ++lineNo;
        const std::string_view trimmed = trimAscii(line);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        ++summary.gamesSeen;

        const std::vector<std::string_view> cols = splitChar(trimmed, '\t');
        if (cols.size() < 3) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }
        const std::string_view fen = trimAscii(cols[0]);
        const std::string_view bestMoveStr = trimAscii(cols[1]);
        std::int8_t value = 0;
        if (!parseValueToken(cols[2], config.cpWinThreshold, value)) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }
        if (config.skipDraws && value == 0) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }

        Game game;
        try {
            game = Game(fen);
        } catch (...) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }

        const Board& board = game.board();
        const Color stm = board.sideToMove();
        const Move bestMove = Game::uciToMove(board, bestMoveStr);
        if (bestMove == Move(Move::NO_MOVE)) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }

        const std::vector<Move> legal = game.legalMoves();
        std::vector<std::uint16_t> legalIndices;
        try {
            legalIndices = legalIndicesFromMoves(legal, stm);
        } catch (...) {
            ++summary.positionsSkipped;
            ++summary.gamesSkipped;
            continue;
        }

        ReplayRecord rec;
        rec.planes = encodePosition(board).bytes();
        if (cols.size() >= 4 && !trimAscii(cols[3]).empty()) {
            std::vector<std::pair<std::uint16_t, double>> targets;
            const std::vector<std::string_view> items = splitChar(trimAscii(cols[3]), ',');
            for (std::string_view item : items) {
                item = trimAscii(item);
                const std::size_t colon = item.find(':');
                if (colon == std::string_view::npos) {
                    continue;
                }
                const Move m = Game::uciToMove(board, trimAscii(item.substr(0, colon)));
                double w = 0.0;
                if (m == Move(Move::NO_MOVE) || !tryParseDouble(item.substr(colon + 1), w) || w <= 0.0) {
                    continue;
                }
                targets.emplace_back(policyIndex(m, stm), w);
            }
            if (targets.empty()) {
                fillOneHotPolicy(rec, policyIndex(bestMove, stm));
            } else {
                fillMultiPolicy(rec, targets);
            }
        } else {
            fillOneHotPolicy(rec, policyIndex(bestMove, stm));
        }

        rec.value = value;
        rec.ply = 0;
        rec.flags = static_cast<std::uint8_t>(stm == Color::BLACK ? 1 : 0);
        rec.gameId = static_cast<std::uint32_t>(lineNo & 0xFFFFFFFFULL);
        rec.generation = config.generation;
        rec.legalMoveCount = static_cast<std::uint16_t>(legalIndices.size());
        rec.reserved = 0;
        for (std::size_t i = 0; i < legalIndices.size(); ++i) {
            rec.legalMoveIndex[i] = legalIndices[i];
        }

        // Optional 5th column groups rows from the same game into one split.
        const std::uint64_t gameKey =
            (cols.size() >= 5 && !trimAscii(cols[4]).empty()) ? hashString(trimAscii(cols[4])) : hashString(fen);
        const int split =
            assignSlSplit(config.splitSeed, gameKey, config.trainRatio, config.valRatio, config.testRatio);
        const std::vector<ReplayRecord> single{rec};
        if (split == 0) {
            trainWriter.addGameRecords(single);
        } else if (split == 1) {
            valWriter.addGameRecords(single);
        } else {
            testWriter.addGameRecords(single);
        }

        ++summary.gamesImported;
        ++summary.positionsImported;
        const int whiteValue = (stm == Color::WHITE) ? value : -value;
        if (whiteValue > 0) {
            ++summary.whiteWins;
        } else if (whiteValue < 0) {
            ++summary.blackWins;
        } else {
            ++summary.draws;
        }
    }
}

}  // namespace

std::int8_t cpToWdlValue(double centipawns, int cpWinThreshold) {
    const double threshold = static_cast<double>(std::max(0, cpWinThreshold));
    if (centipawns >= threshold && centipawns > 0.0) {
        return 1;
    }
    if (centipawns <= -threshold && centipawns < 0.0) {
        return -1;
    }
    return 0;
}

int assignSlSplit(std::uint64_t seed, std::uint64_t gameKey, double trainRatio, double valRatio,
                  double testRatio) {
    const double total = trainRatio + valRatio + testRatio;
    if (!(total > 0.0)) {
        return 0;
    }
    const std::uint64_t h = splitMix64(seed ^ splitMix64(gameKey));
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)
    const double trainCut = trainRatio / total;
    const double valCut = (trainRatio + valRatio) / total;
    if (u < trainCut) {
        return 0;
    }
    if (u < valCut) {
        return 1;
    }
    return 2;
}

SlImportSummary runSlImport(const SlImportConfig& config) {
    validateConfig(config);
    const auto started = std::chrono::steady_clock::now();

    std::filesystem::create_directories(config.outputDir);

    SlImportSummary summary;
    summary.format = config.format;
    summary.outputDir = config.outputDir;

    const std::string valueMode =
        (config.format == "pgn") ? "game_outcome_wdl" : ("engine_wdl_or_cp_" + std::to_string(config.cpWinThreshold));
    std::vector<ShardEntryMeta> allShards;
    SplitWriter trainWriter(config, "train", valueMode, allShards);
    SplitWriter valWriter(config, "val", valueMode, allShards);
    SplitWriter testWriter(config, "test", valueMode, allShards);

    if (config.format == "pgn") {
        std::ifstream in(config.inputPath);
        if (!in) {
            throw std::runtime_error("cannot open input PGN: " + config.inputPath);
        }
        chess::pgn::StreamParser parser(in);
        SlPgnVisitor visitor(config, summary, trainWriter, valWriter, testWriter);
        while (parser.readNextGame(visitor)) {
            if (visitor.limitReached()) {
                break;
            }
        }
    } else {
        importFenFile(config, summary, trainWriter, valWriter, testWriter);
    }

    summary.train = trainWriter.finalize();
    summary.val = valWriter.finalize();
    summary.test = testWriter.finalize();

    writeManifest(config, summary, allShards, valueMode);
    summary.manifestPath = (std::filesystem::path(config.outputDir) / "dataset_manifest.json").string();

    const auto finished = std::chrono::steady_clock::now();
    summary.elapsedMs =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(finished - started).count());
    return summary;
}

}  // namespace chessgo
