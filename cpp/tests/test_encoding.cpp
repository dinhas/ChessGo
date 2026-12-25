#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/game.hpp"
#include "test_framework.hpp"

namespace chessgo::test {
namespace encoding_detail {

std::uint64_t bit(chess::Square square) {
    return 1ULL << square.index();
}

Move findUci(const Board& board, const std::string& uci) {
    return Game::uciToMove(board, uci);
}

std::uint64_t rankMask(int rank) {
    return 0xFFULL << (rank * 8);
}

int popcount64(std::uint64_t value) {
    int count = 0;
    while (value != 0) {
        count += static_cast<int>(value & 1ULL);
        value >>= 1;
    }
    return count;
}

}  // namespace encoding_detail

TEST(encoding_startpos_plane_layout_and_bytes) {
    const Board board = boardFromFen(kStartFen);
    const EncodedPosition encoded = encodePosition(board);

    CHECK_EQ(kInputPlanes, 20);
    CHECK_EQ(kEncodedBytes, 160);

    // Plane 0: white (side-to-move) pawns on rank 2.
    CHECK_EQ(encoded.planes[0], encoding_detail::rankMask(1));
    // Plane 5: white king on e1.
    CHECK_EQ(encoded.planes[5], encoding_detail::bit(chess::Square("e1")));
    // Plane 6: black (opponent) pawns on rank 7.
    CHECK_EQ(encoded.planes[6], encoding_detail::rankMask(6));
    // Plane 11: black king on e8.
    CHECK_EQ(encoded.planes[11], encoding_detail::bit(chess::Square("e8")));
    // Plane 1: white knights b1/g1; plane 4: white queen d1.
    CHECK_EQ(encoded.planes[1], 0x42ULL);
    CHECK_EQ(encoded.planes[4], encoding_detail::bit(chess::Square("d1")));

    // All castling rights present for both sides in the start position.
    CHECK_EQ(encoded.planes[12], ~0ULL);
    CHECK_EQ(encoded.planes[13], ~0ULL);
    CHECK_EQ(encoded.planes[14], ~0ULL);
    CHECK_EQ(encoded.planes[15], ~0ULL);
    CHECK_EQ(encoded.planes[16], 0ULL);
    CHECK_EQ(encoded.planes[17], 0ULL);
    CHECK_EQ(encoded.planes[18], 0ULL);
    CHECK_EQ(encoded.planes[19], 0ULL);

    // Little-endian, plane-major byte packing.
    const auto bytes = encoded.bytes();
    CHECK_EQ(bytes[0], static_cast<std::uint8_t>(0x00));
    CHECK_EQ(bytes[1], static_cast<std::uint8_t>(0xFF));  // rank 2 of plane 0
    CHECK_EQ(bytes[2], static_cast<std::uint8_t>(0x00));
    CHECK_EQ(bytes[7], static_cast<std::uint8_t>(0x00));
    CHECK_EQ(bytes[8], static_cast<std::uint8_t>(0x42));  // plane 1: b1 + g1 knights
    CHECK_EQ(bytes[8 + 1], static_cast<std::uint8_t>(0x00));
    CHECK_EQ(bytes[2 * 8], static_cast<std::uint8_t>(0x24));  // plane 2: c1 + f1 bishops
    CHECK_EQ(bytes[12 * 8], static_cast<std::uint8_t>(0xFF));
    CHECK_EQ(bytes[19 * 8], static_cast<std::uint8_t>(0x00));
}

TEST(encoding_black_orientation_rank_flip_and_metadata) {
    // After 1.e4 it is Black's turn; EXACT en passant makes the ep field "-".
    Game game;
    REQUIRE(game.playUci("e2e4"));
    REQUIRE(game.sideToMove() == Color::BLACK);
    const Board& board = game.board();
    CHECK(board.enpassantSq() == chess::Square::NO_SQ);

    const EncodedPosition encoded = encodePosition(board);

    // Current player (Black) is plane group 0, rank-flipped: pawns on oriented rank 2,
    // king on oriented e1.
    CHECK_EQ(encoded.planes[0], encoding_detail::rankMask(1));
    CHECK_EQ(encoded.planes[5], encoding_detail::bit(chess::Square("e1")));

    // Opponent (White) is plane group 6; rank flip moves the remaining rank-2
    // pawns to rank 7 (e2 is empty after 1.e4) and e4 -> e5.
    const std::uint64_t expectedWhitePawns =
        ((encoding_detail::rankMask(1) & ~encoding_detail::bit(chess::Square("e2"))) << 40) |
        encoding_detail::bit(chess::Square("e5"));
    CHECK_EQ(encoded.planes[6], expectedWhitePawns);
    // White knights b1/g1 flip to b8/g8.
    CHECK_EQ(encoded.planes[7],
             encoding_detail::bit(chess::Square("b8")) | encoding_detail::bit(chess::Square("g8")));
    // White king e1 flips to e8.
    CHECK_EQ(encoded.planes[11], encoding_detail::bit(chess::Square("e8")));
    // Black queen d8 flips to oriented d1 (bit 3).
    CHECK_EQ(encoded.planes[4], encoding_detail::bit(chess::Square("d1")));

    // Castling rights orientation: side-to-move first, opponent second.
    Board whiteBoard = boardFromFen("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1");
    const EncodedPosition whiteEnc = encodePosition(whiteBoard);
    CHECK_EQ(whiteEnc.planes[12], ~0ULL);  // White kingside (K)
    CHECK_EQ(whiteEnc.planes[13], 0ULL);   // White queenside absent
    CHECK_EQ(whiteEnc.planes[14], 0ULL);   // Black kingside absent
    CHECK_EQ(whiteEnc.planes[15], ~0ULL);  // Black queenside (q)

    Board blackBoard = boardFromFen("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1");
    const EncodedPosition blackEnc = encodePosition(blackBoard);
    CHECK_EQ(blackEnc.planes[12], 0ULL);   // Black kingside absent
    CHECK_EQ(blackEnc.planes[13], ~0ULL);  // Black queenside (q)
    CHECK_EQ(blackEnc.planes[14], ~0ULL);  // White kingside (K)
    CHECK_EQ(blackEnc.planes[15], 0ULL);   // White queenside absent
}

TEST(encoding_en_passant_square_oriented) {
    // White to move with a legal en-passant capture on d6.
    {
        Game game;
        REQUIRE(game.playUci("e2e4"));
        REQUIRE(game.playUci("c7c5"));
        REQUIRE(game.playUci("e4e5"));
        REQUIRE(game.playUci("d7d5"));
        REQUIRE(game.sideToMove() == Color::WHITE);
        CHECK(game.board().enpassantSq() == chess::Square("d6"));
        const EncodedPosition encoded = encodePosition(game.board());
        CHECK_EQ(encoded.planes[16], 1ULL << chess::Square("d6").index());
        CHECK_EQ(encoded.planes[16] & (encoded.planes[16] - 1), 0ULL);
        CHECK_EQ(encoded.planes[19], 0ULL);
    }

    // Black to move with a legal en-passant capture on e3; target is mapped into
    // Black's oriented frame (e3 -> e6, index 44).
    {
        Game game;
        REQUIRE(game.playUci("a2a3"));
        REQUIRE(game.playUci("d7d5"));
        REQUIRE(game.playUci("h2h3"));
        REQUIRE(game.playUci("d5d4"));
        REQUIRE(game.playUci("e2e4"));
        REQUIRE(game.sideToMove() == Color::BLACK);
        CHECK(game.board().enpassantSq() == chess::Square("e3"));
        const EncodedPosition encoded = encodePosition(game.board());
        CHECK_EQ(encoded.planes[16], 1ULL << 44);
    }
}

TEST(encoding_halfmove_and_repetition_planes) {
    Board quiet49 = boardFromFen("7k/8/8/8/8/8/P7/K7 w - - 49 60");
    Board quiet50 = boardFromFen("7k/8/8/8/8/8/P7/K7 w - - 50 60");
    CHECK_EQ(encodePosition(quiet49).planes[17], 0ULL);
    CHECK_EQ(encodePosition(quiet50).planes[17], ~0ULL);

    // Plane 55 thermometer: popcount grows with the clock (ceil(63*c/100)
    // bits), and bit 63 (threefold) is clear in these quiet positions.
    CHECK_EQ(encodePosition(boardFromFen("7k/8/8/8/8/8/P7/K7 w - - 0 60")).planes[19], 0ULL);
    CHECK_EQ(encoding_detail::popcount64(encodePosition(quiet49).planes[19]), 31);
    CHECK_EQ(encoding_detail::popcount64(encodePosition(quiet50).planes[19]), 32);
    CHECK((encodePosition(quiet50).planes[19] & (1ULL << 63)) == 0);
    CHECK_EQ(encoding_detail::popcount64(encodePosition(boardFromFen("7k/8/8/8/8/8/P7/K7 w - - 100 60")).planes[19]), 63);

    Game game;
    REQUIRE(game.playUci("g1f3"));
    REQUIRE(game.playUci("g8f6"));
    // After 1.Nf3 Nf6 the position has not occurred before.
    CHECK(!game.board().isRepetition(1));
    CHECK_EQ(encodePosition(game.board()).planes[18], 0ULL);

    REQUIRE(game.playUci("f3g1"));
    REQUIRE(game.playUci("f6g8"));
    // Back to the start position for the second time: twofold indicator is set.
    CHECK(game.board().isRepetition(1));
    CHECK(!game.board().isRepetition(2));
    CHECK_EQ(encodePosition(game.board()).planes[18], ~0ULL);
    CHECK_EQ(encodePosition(game.board()).planes[17], 0ULL);

    REQUIRE(game.playUci("g1f3"));
    REQUIRE(game.playUci("g8f6"));
    REQUIRE(game.playUci("f3g1"));
    REQUIRE(game.playUci("f6g8"));
    // Third occurrence is still represented by the binary withdrawal flag,
    // and plane 55 bit 63 now marks "occurred at least twice before".
    CHECK(game.board().isRepetition(2));
    CHECK_EQ(encodePosition(game.board()).planes[18], ~0ULL);
    CHECK((encodePosition(game.board()).planes[19] & (1ULL << 63)) != 0);
}

TEST(encoding_policy_index_squares_promotions_castling) {
    // White e2e4 and Black e7e5 map to the same oriented index.
    Game game;
    const Move whiteE4 = encoding_detail::findUci(game.board(), "e2e4");
    REQUIRE(whiteE4 != Move(Move::NO_MOVE));
    const std::uint16_t whiteIndex = policyIndex(whiteE4, Color::WHITE);
    CHECK_EQ(whiteIndex, static_cast<std::uint16_t>((12 << 6) | 28));

    REQUIRE(game.playUci("e2e4"));
    const Move blackE5 = encoding_detail::findUci(game.board(), "e7e5");
    REQUIRE(blackE5 != Move(Move::NO_MOVE));
    const std::uint16_t blackIndex = policyIndex(blackE5, Color::BLACK);
    CHECK_EQ(blackIndex, whiteIndex);

    const PolicyIndexParts parts = decodePolicyIndex(whiteIndex);
    CHECK_EQ(parts.from, 12);
    CHECK_EQ(parts.to, 28);
    CHECK_EQ(parts.promoClass, 0);

    // Promotions: queen/rook/bishop/knight classes 1..4, same from/to squares.
    {
        Board board = boardFromFen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        std::set<int> classes;
        int promotionCount = 0;
        for (const Move move : legalMoves(board)) {
            if (move.typeOf() == Move::PROMOTION) {
                ++promotionCount;
                const std::uint16_t index = policyIndex(move, Color::WHITE);
                const PolicyIndexParts p = decodePolicyIndex(index);
                CHECK_EQ(p.from, 48);  // a7
                CHECK_EQ(p.to, 56);    // a8
                classes.insert(p.promoClass);
                CHECK_EQ(index, static_cast<std::uint16_t>((p.promoClass << 12) | (48 << 6) | 56));
            }
        }
        CHECK_EQ(promotionCount, 4);
        CHECK_EQ(classes.size(), static_cast<std::size_t>(4));
        CHECK(classes.count(1) == 1 && classes.count(2) == 1 && classes.count(3) == 1 && classes.count(4) == 1);
    }

    // Black promotions from a2/a1 map into the same oriented indices as White a7/a8.
    {
        Board board = boardFromFen("4k3/8/8/8/8/8/p7/4K3 b - - 0 1");
        std::set<std::uint16_t> blackPromotions;
        for (const Move move : legalMoves(board)) {
            if (move.typeOf() == Move::PROMOTION) {
                const std::uint16_t index = policyIndex(move, Color::BLACK);
                const PolicyIndexParts p = decodePolicyIndex(index);
                CHECK_EQ(p.from, 48);
                CHECK_EQ(p.to, 56);
                CHECK(p.promoClass >= 1 && p.promoClass <= 4);
                blackPromotions.insert(index);
            }
        }
        CHECK_EQ(blackPromotions.size(), static_cast<std::size_t>(4));
        CHECK(blackPromotions.count(static_cast<std::uint16_t>((1 << 12) | (48 << 6) | 56)) == 1);
    }

    // Castling is encoded as the king's standard destination (g1/c1), not the rook
    // square used internally by chess-library.
    for (const Color side : {Color::WHITE, Color::BLACK}) {
        const std::string fen = side == Color::WHITE ? "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
                                                     : "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1";
        Board board = boardFromFen(fen);
        int castlingCount = 0;
        std::set<std::uint16_t> indices;
        for (const Move move : legalMoves(board)) {
            const std::uint16_t index = policyIndex(move, side);
            indices.insert(index);
            if (move.typeOf() == Move::CASTLING) {
                ++castlingCount;
                const PolicyIndexParts p = decodePolicyIndex(index);
                CHECK_EQ(p.from, 4);  // oriented e1
                CHECK_EQ(p.promoClass, 0);
                CHECK(p.to == 6 || p.to == 2);  // oriented g1 or c1
                CHECK_EQ(index, static_cast<std::uint16_t>((4 << 6) | p.to));
            }
        }
        CHECK_EQ(castlingCount, 2);
        CHECK(indices.count(static_cast<std::uint16_t>((4 << 6) | 6)) == 1);  // O-O
        CHECK(indices.count(static_cast<std::uint16_t>((4 << 6) | 2)) == 1);  // O-O-O
        CHECK_EQ(indices.size(), legalMoves(board).size());
    }

    // Legal move indices are unique for both colours in the start position.
    for (const Color side : {Color::WHITE, Color::BLACK}) {
        Board board = boardFromFen(kStartFen);
        std::set<std::uint16_t> indices;
        for (const Move move : legalMoves(board)) {
            indices.insert(policyIndex(move, side));
        }
        CHECK_EQ(indices.size(), static_cast<std::size_t>(20));
    }
}

TEST(encoding_single_position_only_no_history) {
    // ADR-011: the featureset is the current position only (20 planes).
    // Prior moves do not appear anywhere in the tensor; the same board
    // reached via a different move order encodes identically.
    Game game;
    for (const char* uci : {"e2e4", "e7e5", "g1f3", "b8c6"}) {
        REQUIRE(game.playUci(uci));
    }

    const EncodedPosition encoded = encodePosition(game.board());
    // After Nc6 (White to move): White knight f3, Black knight c6.
    CHECK((encoded.planes[1] & encoding_detail::bit(chess::Square("f3"))) != 0);
    CHECK((encoded.planes[1] & encoding_detail::bit(chess::Square("g1"))) == 0);
    CHECK((encoded.planes[6 + 1] & encoding_detail::bit(chess::Square("c6"))) != 0);
    CHECK((encoded.planes[6 + 1] & encoding_detail::bit(chess::Square("b8"))) == 0);
    // White e-pawn on e4 (plane 0), castling plane 12 = White kingside.
    CHECK((encoded.planes[0] & encoding_detail::bit(chess::Square("e4"))) != 0);
    CHECK_EQ(encoded.planes[12], ~0ULL);
    CHECK_EQ(kInputPlanes, 20);
}

TEST(encoding_make_policy_target_quantization_and_sorting) {
    Game game;
    const std::vector<Move> legal = game.legalMoves();
    REQUIRE(legal.size() == 20);

    std::vector<MoveVisit> visits;
    visits.reserve(legal.size());
    for (std::size_t i = 0; i < legal.size(); ++i) {
        double count = 0.0;
        if (i == 0) {
            count = 5.0;
        } else if (i == 1) {
            count = 3.0;
        } else if (i == 2) {
            count = 1.0;
        }
        visits.push_back(MoveVisit{legal[i], static_cast<int>(count), 0.05});
    }

    const std::vector<PolicyTargetEntry> target = makePolicyTarget(visits, Color::WHITE, 32);
    CHECK_EQ(target.size(), static_cast<std::size_t>(32));
    CHECK_EQ(target[0].index, policyIndex(legal[0], Color::WHITE));
    CHECK_EQ(target[1].index, policyIndex(legal[1], Color::WHITE));
    CHECK_EQ(target[2].index, policyIndex(legal[2], Color::WHITE));
    CHECK(std::abs(static_cast<double>(target[0].probability) / 65535.0 - 5.0 / 9.0) < 0.001);
    CHECK(std::abs(static_cast<double>(target[1].probability) / 65535.0 - 3.0 / 9.0) < 0.001);
    CHECK(std::abs(static_cast<double>(target[2].probability) / 65535.0 - 1.0 / 9.0) < 0.001);
    // Zero-visit candidates have zero probability; padding entries are invalid.
    for (std::size_t i = 3; i < 20; ++i) {
        CHECK_EQ(target[i].probability, static_cast<std::uint16_t>(0));
    }
    for (std::size_t i = 20; i < 32; ++i) {
        CHECK_EQ(target[i].index, kInvalidPolicyIndex);
        CHECK_EQ(target[i].probability, static_cast<std::uint16_t>(0));
    }
    long long probabilitySum = 0;
    for (const PolicyTargetEntry& entry : target) {
        probabilitySum += entry.probability;
    }
    CHECK(std::abs(probabilitySum - 65535LL) <= 3);

    // topK truncates before renormalizing over the retained mass.
    const std::vector<PolicyTargetEntry> top2 = makePolicyTarget(visits, Color::WHITE, 2);
    REQUIRE(top2.size() == 2);
    CHECK_EQ(top2[0].index, policyIndex(legal[0], Color::WHITE));
    CHECK_EQ(top2[1].index, policyIndex(legal[1], Color::WHITE));
    CHECK(std::abs(static_cast<double>(top2[0].probability) / 65535.0 - 5.0 / 8.0) < 0.001);
    CHECK(std::abs(static_cast<double>(top2[1].probability) / 65535.0 - 3.0 / 8.0) < 0.001);

    // No visits: prior fallback, ordered by prior descending.
    std::vector<MoveVisit> priorsOnly;
    priorsOnly.push_back(MoveVisit{legal[1], 0, 3.0});
    priorsOnly.push_back(MoveVisit{legal[0], 0, 1.0});
    const std::vector<PolicyTargetEntry> priorTarget = makePolicyTarget(priorsOnly, Color::WHITE, 2);
    REQUIRE(priorTarget.size() == 2);
    const std::uint16_t index0 = policyIndex(legal[0], Color::WHITE);
    const std::uint16_t index1 = policyIndex(legal[1], Color::WHITE);
    CHECK_EQ(priorTarget[0].index, index1);
    CHECK_EQ(priorTarget[1].index, index0);
    CHECK_NEAR(static_cast<double>(priorTarget[0].probability) / 65535.0, 0.75, 0.001);
    CHECK_NEAR(static_cast<double>(priorTarget[1].probability) / 65535.0, 0.25, 0.001);

    // Equal priors sort by canonical index ascending and split mass evenly.
    std::vector<MoveVisit> tiedPriors;
    tiedPriors.push_back(MoveVisit{legal[1], 0, 1.0});
    tiedPriors.push_back(MoveVisit{legal[0], 0, 1.0});
    const std::vector<PolicyTargetEntry> tiedTarget = makePolicyTarget(tiedPriors, Color::WHITE, 2);
    REQUIRE(tiedTarget.size() == 2);
    CHECK_EQ(tiedTarget[0].index, std::min(index0, index1));
    CHECK_EQ(tiedTarget[1].index, std::max(index0, index1));
    CHECK_NEAR(static_cast<double>(tiedTarget[0].probability) / 65535.0, 0.5, 0.001);
    CHECK_NEAR(static_cast<double>(tiedTarget[1].probability) / 65535.0, 0.5, 0.001);

    std::vector<MoveVisit> noSignal;
    noSignal.push_back(MoveVisit{legal[0], 0, 0.0});
    noSignal.push_back(MoveVisit{legal[1], 0, 0.0});
    const std::vector<PolicyTargetEntry> uniformTarget = makePolicyTarget(noSignal, Color::WHITE, 2);
    REQUIRE(uniformTarget.size() == 2);
    CHECK_NEAR(static_cast<double>(uniformTarget[0].probability) / 65535.0, 0.5, 0.001);
    CHECK_NEAR(static_cast<double>(uniformTarget[1].probability) / 65535.0, 0.5, 0.001);

    CHECK(makePolicyTarget({}, Color::WHITE, 32).empty());
    CHECK(makePolicyTarget(visits, Color::WHITE, 0).empty());
    CHECK(makePolicyTarget(visits, Color::WHITE, -3).empty());
}

TEST(encoding_make_legal_move_indices_sorted_unique_and_capacity) {
    Game white;
    const std::vector<Move> legalWhite = white.legalMoves();
    REQUIRE(legalWhite.size() == 20);

    // Feed visits in reverse order to verify the returned indices are sorted.
    std::vector<MoveVisit> visits;
    visits.reserve(legalWhite.size());
    for (std::size_t i = legalWhite.size(); i-- > 0;) {
        visits.push_back(MoveVisit{legalWhite[i], 0, 0.0});
    }
    const std::vector<std::uint16_t> indices = makeLegalMoveIndices(visits, Color::WHITE);
    REQUIRE(indices.size() == 20);
    CHECK(std::is_sorted(indices.begin(), indices.end()));
    CHECK(std::adjacent_find(indices.begin(), indices.end()) == indices.end());
    std::set<std::uint16_t> expected;
    for (const Move move : legalWhite) {
        expected.insert(policyIndex(move, Color::WHITE));
    }
    CHECK_EQ(expected.size(), static_cast<std::size_t>(20));
    for (const std::uint16_t index : indices) {
        CHECK(index != kInvalidPolicyIndex);
        CHECK(index <= kMaxPolicyIndex);
        CHECK_EQ(expected.count(index), static_cast<std::size_t>(1));
        const PolicyIndexParts parts = decodePolicyIndex(index);
        CHECK(parts.from >= 0 && parts.from < 64);
        CHECK(parts.to >= 0 && parts.to < 64);
        CHECK(parts.promoClass >= 0 && parts.promoClass <= 4);
    }

    // Black to move after 1.e4 uses Black's rank-flipped orientation.
    Game black;
    REQUIRE(black.playUci("e2e4"));
    const std::vector<Move> legalBlack = black.legalMoves();
    REQUIRE(legalBlack.size() == 20);
    std::vector<MoveVisit> blackVisits;
    blackVisits.reserve(legalBlack.size());
    for (const Move move : legalBlack) {
        blackVisits.push_back(MoveVisit{move, 0, 0.0});
    }
    const std::vector<std::uint16_t> blackIndices = makeLegalMoveIndices(blackVisits, Color::BLACK);
    REQUIRE(blackIndices.size() == 20);
    CHECK(std::is_sorted(blackIndices.begin(), blackIndices.end()));
    CHECK(std::adjacent_find(blackIndices.begin(), blackIndices.end()) == blackIndices.end());
    std::set<std::uint16_t> expectedBlack;
    for (const Move move : legalBlack) {
        expectedBlack.insert(policyIndex(move, Color::BLACK));
    }
    CHECK_EQ(expectedBlack.size(), static_cast<std::size_t>(20));
    for (const std::uint16_t index : blackIndices) {
        CHECK_EQ(expectedBlack.count(index), static_cast<std::size_t>(1));
    }

    CHECK(makeLegalMoveIndices({}, Color::WHITE).empty());

    // Duplicate moves are rejected.
    std::vector<MoveVisit> duplicates;
    duplicates.push_back(MoveVisit{legalWhite[0], 0, 0.0});
    duplicates.push_back(MoveVisit{legalWhite[0], 0, 0.0});
    CHECK_THROWS_AS(makeLegalMoveIndices(duplicates, Color::WHITE), std::runtime_error);

    // More than kMaxLegalMoves entries are rejected before indexing.
    std::vector<MoveVisit> tooMany;
    tooMany.reserve(static_cast<std::size_t>(kMaxLegalMoves) + 1);
    for (int i = 0; i <= kMaxLegalMoves; ++i) {
        tooMany.push_back(MoveVisit{legalWhite[0], 0, 0.0});
    }
    CHECK_THROWS_AS(makeLegalMoveIndices(tooMany, Color::WHITE), std::runtime_error);
}

TEST(encoding_legacy_history56_layout_and_featureset_parse) {
    // History after 1.e4 e5: snapshots are startpos, after e4, after e5.
    Game game;
    PositionHistory history;
    history.push(game.board());
    REQUIRE(game.playUci("e2e4"));
    history.push(game.board());
    REQUIRE(game.playUci("e7e5"));
    history.push(game.board());
    CHECK_EQ(history.size(), static_cast<std::size_t>(3));

    const LegacyEncodedPosition legacy = encodePositionLegacy(game.board(), history);
    const EncodedPosition current = encodePosition(game.board());
    CHECK_EQ(kLegacyInputPlanes, 56);
    CHECK_EQ(kLegacyEncodedBytes, 448);
    CHECK_EQ(legacy.bytes().size(), static_cast<std::size_t>(448));

    // Current ply (planes 0..11) and metadata (48..55) agree with the
    // 20-plane encoding of the same board (offset by the 36 extra planes).
    for (int i = 0; i < 12; ++i) {
        CHECK_EQ(legacy.planes[static_cast<std::size_t>(i)], current.planes[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ(legacy.planes[static_cast<std::size_t>(48 + i)], current.planes[static_cast<std::size_t>(12 + i)]);
    }

    // Ply 1 (after 1.e4), from White's perspective (planes 12..23; the
    // current side to move is White, so nothing is rank-flipped): white
    // pawns are seven on rank 2 plus the e-pawn on e4 (oriented square 28).
    CHECK_EQ(legacy.planes[12], (encoding_detail::rankMask(1) & ~(1ULL << (1 * 8 + 4))) | (1ULL << 28));
    // Black pawns in ply 1 are all still on rank 7.
    CHECK_EQ(legacy.planes[18], encoding_detail::rankMask(6));
    CHECK_EQ(encoding_detail::popcount64(legacy.planes[12]), 8);

    // Ply 2 (startpos) is present; ply 3 was never reached -> zero planes.
    CHECK_EQ(legacy.planes[24], encoding_detail::rankMask(1));
    for (int i = 36; i < 48; ++i) {
        CHECK_EQ(legacy.planes[static_cast<std::size_t>(i)], 0ULL);
    }

    // No-history convenience path encodes the current board in ply 0 only.
    const LegacyEncodedPosition noHistory = encodePositionLegacy(game.board());
    CHECK_EQ(noHistory.planes[0], legacy.planes[0]);
    CHECK_EQ(noHistory.planes[12], 0ULL);

    // Featureset token parsing for the CLI flags.
    FeatureSet parsed = FeatureSet::History56;
    CHECK(parseFeatureSet("nohistory20", parsed));
    CHECK_EQ(parsed, FeatureSet::NoHistory20);
    CHECK(parseFeatureSet("20", parsed));
    CHECK_EQ(parsed, FeatureSet::NoHistory20);
    CHECK(parseFeatureSet("HISTORY56", parsed));
    CHECK_EQ(parsed, FeatureSet::History56);
    CHECK(parseFeatureSet("56", parsed));
    CHECK_EQ(parsed, FeatureSet::History56);
    CHECK(!parseFeatureSet("history", parsed));
    CHECK(!parseFeatureSet("", parsed));
    CHECK_EQ(featureSetPlanes(FeatureSet::History56), 56);
    CHECK_EQ(featureSetEncodedBytes(FeatureSet::NoHistory20), 160);
}

TEST(encoding_adjusted_policy_target_proven_classes) {
    Game game;
    const std::vector<Move> legal = game.legalMoves();
    REQUIRE(legal.size() == 20);

    const auto makeVisit = [&](std::size_t i, int visits, double prior, Proven proven, std::uint16_t dist) {
        MoveVisit mv;
        mv.move = legal[i];
        mv.visits = visits;
        mv.prior = prior;
        mv.proven = proven;
        mv.provenDist = dist;
        return mv;
    };

    // Shortest proven mate takes all mass over a busier unproven move and a
    // slower proven mate.
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 200, 0.0, Proven::Unknown, 0),
                                         makeVisit(1, 1, 0.0, Proven::Win, 3),
                                         makeVisit(2, 0, 0.0, Proven::Win, 1)};
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(target.size() == 3);
        CHECK_EQ(target[0].index, policyIndex(legal[2], Color::WHITE));
        CHECK_EQ(target[0].probability, static_cast<std::uint16_t>(65535));
        CHECK_EQ(target[1].probability, static_cast<std::uint16_t>(0));
        CHECK_EQ(target[2].probability, static_cast<std::uint16_t>(0));
    }

    // Equal-distance proven mates split by visits (3:1).
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 3, 0.0, Proven::Win, 1),
                                         makeVisit(1, 1, 0.0, Proven::Win, 1),
                                         makeVisit(2, 99, 0.0, Proven::Unknown, 0)};
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(target.size() == 3);
        CHECK_EQ(target[0].index, policyIndex(legal[0], Color::WHITE));
        CHECK_NEAR(static_cast<double>(target[0].probability) / 65535.0, 0.75, 0.001);
        CHECK_NEAR(static_cast<double>(target[1].probability) / 65535.0, 0.25, 0.001);
        CHECK_EQ(target[2].probability, static_cast<std::uint16_t>(0));
    }

    // Zero-visit proven mates split equally (no prior fallback in Win class).
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 0, 0.9, Proven::Win, 1),
                                         makeVisit(1, 0, 0.1, Proven::Win, 1)};
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 2);
        REQUIRE(target.size() == 2);
        CHECK_NEAR(static_cast<double>(target[0].probability) / 65535.0, 0.5, 0.001);
        CHECK_NEAR(static_cast<double>(target[1].probability) / 65535.0, 0.5, 0.001);
    }

    // Proven DRAW beats UNKNOWN regardless of visits.
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 200, 0.0, Proven::Unknown, 0),
                                         makeVisit(1, 10, 0.0, Proven::Draw, 0),
                                         makeVisit(2, 0, 0.0, Proven::Loss, 5)};
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(target.size() == 3);
        CHECK_EQ(target[0].index, policyIndex(legal[1], Color::WHITE));
        CHECK_EQ(target[0].probability, static_cast<std::uint16_t>(65535));
        CHECK_EQ(target[1].probability, static_cast<std::uint16_t>(0));
    }

    // UNKNOWN with priors and no visits: priors carry the UNKNOWN class.
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 0, 3.0, Proven::Unknown, 0),
                                         makeVisit(1, 0, 1.0, Proven::Unknown, 0),
                                         makeVisit(2, 0, 0.0, Proven::Loss, 1)};
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(target.size() == 3);
        CHECK_NEAR(static_cast<double>(target[0].probability) / 65535.0, 0.75, 0.001);
        CHECK_NEAR(static_cast<double>(target[1].probability) / 65535.0, 0.25, 0.001);
    }

    // Every move provably loses: only the longest-delaying defence is kept.
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 50, 0.0, Proven::Loss, 2),
                                         makeVisit(1, 1, 0.0, Proven::Loss, 9),
                                         makeVisit(2, 0, 0.0, Proven::Loss, 9)};
        const std::vector<double> weights = adjustedWeights(visits);
        REQUIRE(weights.size() == 3);
        CHECK_EQ(weights[0], 0.0);
        CHECK_EQ(weights[1], 1.0);  // the one visited max-dist defence
        CHECK_EQ(weights[2], 0.0);
        const auto target = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(target.size() == 3);
        CHECK_EQ(target[0].index, policyIndex(legal[1], Color::WHITE));
        CHECK_EQ(target[0].probability, static_cast<std::uint16_t>(65535));
        CHECK_EQ(target[1].probability, static_cast<std::uint16_t>(0));
    }

    // Legacy behaviour is preserved when nothing is proven.
    {
        std::vector<MoveVisit> visits = {makeVisit(0, 5, 0.05, Proven::Unknown, 0),
                                         makeVisit(1, 3, 0.05, Proven::Unknown, 0),
                                         makeVisit(2, 1, 0.05, Proven::Unknown, 0)};
        const auto legacy = makePolicyTarget(visits, Color::WHITE, 3);
        const auto adjusted = makeAdjustedPolicyTarget(visits, Color::WHITE, 3);
        REQUIRE(legacy.size() == adjusted.size());
        for (std::size_t i = 0; i < legacy.size(); ++i) {
            CHECK_EQ(legacy[i].index, adjusted[i].index);
            CHECK_EQ(legacy[i].probability, adjusted[i].probability);
        }
    }
}

}  // namespace chessgo::test
