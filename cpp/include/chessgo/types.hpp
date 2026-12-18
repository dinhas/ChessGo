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

}  // namespace chessgo
