#pragma once

// Common aliases for the rules layer. The rules themselves live in the vendored
// MIT-licensed Disservin/chess-library (third_party/chess-library). Everything
// else in namespace chessgo (search, evaluation, training data, UCI) is ours.

#include <cstdint>
#include <string_view>

#include <chess.hpp>

namespace chessgo {

using Move = chess::Move;
using Color = chess::Color;
using PieceType = chess::PieceType;
using Board = chess::Board;

inline constexpr std::string_view kStartFen = chess::constants::STARTPOS;

// Hard cap used by self-play / tests to adjudicate absurdly long random games as
// draws. Real rules still decide all outcomes before this cap.
inline constexpr int kAdjudicationPlyCap = 512;

// Proven game-theoretic outcome of a search node, from the perspective of the
// side to move at that node (docs/rl-v3-design.md §4.1). For a root child it is
// projected onto the mover at the root: Win = the move forces mate for the
// mover, Loss = the move is mated against best defence, Draw = proven drawn
// with best play from that move (e.g. every defence is met by a forced
// repetition/stalemate). Unknown means no proof was found within the search.
enum class Proven : std::uint8_t {
    Unknown,
    Win,
    Loss,
    Draw,
};

}  // namespace chessgo
