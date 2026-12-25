#pragma once

#include <string>
#include <vector>

#include "chessgo/game.hpp"

namespace chessgo {

// One playable start position for self-play/match games (docs/rl-v3-design.md
// §5.3). ``game`` has any prefix moves already replayed through the Game
// wrapper, so its board carries the exact repetition/halfmove history of the
// replayed line; ``resetClock`` is true when the position came from a FEN
// (history starts empty, halfmove clock from the FEN).
struct StartPosition {
    Game game;
    int type = -1;             // line "type" field, -1 when absent
    std::string source;        // line "source" field (pool provenance)
    int lineIndex = -1;        // 0-based physical line number in the starts file
    bool resetClock = false;   // start_fen/fen based (RESET) start
    bool explore = false;      // temperature-exploration copy (set by the pool manager)
    std::string fen;           // resulting FEN after replay
};

struct StartsLoadStats {
    int lines = 0;
    int skippedTerminal = 0;
    int skippedInvalid = 0;
};

// Loads a JSONL starts file. Two line schemas are accepted:
//  - dataset schema (dddddfdssaer/chess-stockfish rl_v3_pools):
//    {"start_fen": <fen|null>, "prefix_moves": [...],
//     "expected_fen": <fen|null>, "type": N, "source": "...", "explore": bool}
//    start from start_fen (or startpos when null), replay prefix_moves, and
//    validate expected_fen (placement/side/castling/ep + halfmove) when set.
//  - spec schema (§5.2): {"fen": ..., "moves": [...]} where fen+ moves means
//    fen is the expected result of replaying moves from startpos, and fen
//    alone is a RESET start.
// Individual bad lines (illegal prefix move, expected-FEN mismatch, malformed
// FEN, terminal position) are skipped and counted in stats rather than
// aborting the whole worker: pool files are large and produced offline, and
// one stale line must not kill a multi-hour generation. Throws only when the
// file cannot be read or no playable start remains.
StartsLoadStats loadStarts(const std::string& path, std::vector<StartPosition>& out);

inline std::vector<StartPosition> loadStarts(const std::string& path) {
    std::vector<StartPosition> starts;
    loadStarts(path, starts);
    return starts;
}

}  // namespace chessgo
