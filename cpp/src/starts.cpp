#include "chessgo/starts.hpp"

#include <cctype>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace chessgo {

namespace {

// Minimal targeted JSONL field extraction for generated pool files. This is
// deliberately not a general JSON parser: it locates `"key"` fields and
// parses a string / null / int / bool / string-array value. Pool lines are
// machine-generated (see docs/rl-v3-design.md §5.2 and DATASET.md), so the
// values that matter (FENs, UCI moves) never contain structural characters.

std::size_t findKeyColon(const std::string& line, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    std::size_t pos = line.find(needle);
    if (pos == std::string::npos) {
        return std::string::npos;
    }
    pos = line.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return std::string::npos;
    }
    ++pos;
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) {
        ++pos;
    }
    return pos;
}

bool hasKey(const std::string& line, const std::string& key) {
    return findKeyColon(line, key) != std::string::npos;
}

// Parses a JSON string starting at line[pos] == '"'. Returns nullopt on
// malformed input. ``endPos`` receives the index just past the closing quote.
std::optional<std::string> parseJsonString(const std::string& line, std::size_t pos, std::size_t& endPos) {
    if (pos >= line.size() || line[pos] != '"') {
        return std::nullopt;
    }
    std::string out;
    ++pos;
    while (pos < line.size()) {
        const char c = line[pos++];
        if (c == '"') {
            endPos = pos;
            return out;
        }
        if (c == '\\') {
            if (pos >= line.size()) {
                return std::nullopt;
            }
            const char esc = line[pos++];
            switch (esc) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    if (pos + 4 > line.size()) {
                        return std::nullopt;
                    }
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = line[pos++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                        else return std::nullopt;
                    }
                    out += (code < 128) ? static_cast<char>(code) : '?';
                    break;
                }
                default: out += esc; break;
            }
        } else {
            out += c;
        }
    }
    return std::nullopt;
}

// Value of a string-or-null field. Returns nullopt when the key is absent or
// the value is malformed; sets ``isNull`` when the value is JSON null.
std::optional<std::string> stringField(const std::string& line, const std::string& key, bool& isNull) {
    isNull = false;
    const std::size_t pos = findKeyColon(line, key);
    if (pos == std::string::npos || pos >= line.size()) {
        return std::nullopt;
    }
    if (line.compare(pos, 4, "null") == 0) {
        isNull = true;
        return std::nullopt;
    }
    std::size_t endPos = pos;
    return parseJsonString(line, pos, endPos);
}

std::vector<std::string> stringArrayField(const std::string& line, const std::string& key) {
    std::vector<std::string> out;
    std::size_t pos = findKeyColon(line, key);
    if (pos == std::string::npos) {
        return out;
    }
    while (pos < line.size() && line[pos] != '[') {
        ++pos;
    }
    if (pos >= line.size()) {
        return out;
    }
    ++pos;
    while (pos < line.size() && line[pos] != ']') {
        if (line[pos] == '"') {
            std::size_t endPos = pos;
            if (auto value = parseJsonString(line, pos, endPos)) {
                out.push_back(*value);
            }
            pos = endPos;
        } else {
            ++pos;
        }
    }
    return out;
}

int intField(const std::string& line, const std::string& key, int fallback) {
    const std::size_t pos = findKeyColon(line, key);
    if (pos == std::string::npos) {
        return fallback;
    }
    try {
        return std::stoi(line.substr(pos));
    } catch (...) {
        return fallback;
    }
}

bool boolField(const std::string& line, const std::string& key, bool fallback) {
    const std::size_t pos = findKeyColon(line, key);
    if (pos == std::string::npos) {
        return fallback;
    }
    if (line.compare(pos, 4, "true") == 0) {
        return true;
    }
    if (line.compare(pos, 5, "false") == 0) {
        return false;
    }
    return fallback;
}

std::vector<std::string> splitSpaces(const std::string& text) {
    std::vector<std::string> fields;
    std::istringstream in(text);
    std::string field;
    while (in >> field) {
        fields.push_back(field);
    }
    return fields;
}

// Fields 1-4 (placement/side/castling/ep) plus the halfmove clock must match
// the builder's expected FEN; the fullmove number is builder-convention and
// is not compared (see starts.hpp).
bool matchesExpected(const std::string& actualFen, const std::string& expectedFen) {
    const std::vector<std::string> actual = splitSpaces(actualFen);
    const std::vector<std::string> expected = splitSpaces(expectedFen);
    if (actual.size() < 4 || expected.size() < 4) {
        return false;
    }
    for (std::size_t i = 0; i < 4; ++i) {
        if (actual[i] != expected[i]) {
            return false;
        }
    }
    if (actual.size() >= 5 && expected.size() >= 5 && actual[4] != expected[4]) {
        return false;
    }
    return true;
}

}  // namespace

StartsLoadStats loadStarts(const std::string& path, std::vector<StartPosition>& out) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open starts file: " + path);
    }
    out.clear();
    StartsLoadStats stats;
    std::string line;
    int lineIndex = 0;
    int loggedSkips = 0;
    while (std::getline(in, line)) {
        const int currentLine = lineIndex++;
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        stats.lines += 1;

        const bool hasStartFen = hasKey(line, "start_fen");
        const bool hasFen = hasKey(line, "fen");
        const bool hasMoves = hasKey(line, "moves");
        const bool hasPrefixMoves = hasKey(line, "prefix_moves");

        std::optional<std::string> startFen;
        std::optional<std::string> expectedFen;
        std::vector<std::string> moves;
        if (hasStartFen) {
            bool isNull = false;
            startFen = stringField(line, "start_fen", isNull);
            moves = stringArrayField(line, hasPrefixMoves ? "prefix_moves" : "moves");
            bool expectedNull = false;
            expectedFen = stringField(line, "expected_fen", expectedNull);
        } else if (hasFen && hasMoves) {
            // Spec schema §5.2: fen is the expected result of the replay.
            bool fenNull = false;
            expectedFen = stringField(line, "fen", fenNull);
            moves = stringArrayField(line, "moves");
        } else if (hasFen) {
            bool fenNull = false;
            startFen = stringField(line, "fen", fenNull);
            moves = stringArrayField(line, "moves");
        } else {
            moves = stringArrayField(line, hasPrefixMoves ? "prefix_moves" : "moves");
        }

        StartPosition start;
        start.lineIndex = currentLine;
        start.type = intField(line, "type", -1);
        bool sourceNull = false;
        if (auto source = stringField(line, "source", sourceNull)) {
            start.source = *source;
        }
        start.explore = boolField(line, "explore", false);
        start.resetClock = startFen.has_value();

        try {
            Game game = startFen ? Game(*startFen) : Game();
            for (const std::string& uci : moves) {
                if (!game.playUci(uci)) {
                    throw std::invalid_argument("illegal prefix move: " + uci);
                }
            }
            if (expectedFen && !matchesExpected(game.fen(), *expectedFen)) {
                throw std::invalid_argument("expected_fen mismatch: got " + game.fen());
            }
            if (game.terminalStatus().isTerminal) {
                stats.skippedTerminal += 1;
                if (loggedSkips < 5) {
                    ++loggedSkips;
                    std::cerr << "starts: skipping terminal start at line " << currentLine << " of " << path
                              << "\n";
                }
                continue;
            }
            start.game = game;
            start.fen = game.fen();
        } catch (const std::exception& error) {
            stats.skippedInvalid += 1;
            if (loggedSkips < 5) {
                ++loggedSkips;
                std::cerr << "starts: skipping invalid start at line " << currentLine << " of " << path << ": "
                          << error.what() << "\n";
            }
            continue;
        }
        out.push_back(std::move(start));
    }

    std::cerr << "starts: loaded " << out.size() << " playable starts from " << path << " (lines=" << stats.lines
              << ", skippedTerminal=" << stats.skippedTerminal << ", skippedInvalid=" << stats.skippedInvalid
              << ")\n";
    if (out.empty()) {
        throw std::runtime_error("starts file contains no playable positions: " + path);
    }
    return stats;
}

}  // namespace chessgo
