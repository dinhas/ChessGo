#include "chessgo/encoding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace chessgo {

namespace {

constexpr std::array<chess::PieceType, 6> kPieceTypes = {
    chess::PieceType(chess::PieceType::PAWN),   chess::PieceType(chess::PieceType::KNIGHT),
    chess::PieceType(chess::PieceType::BISHOP), chess::PieceType(chess::PieceType::ROOK),
    chess::PieceType(chess::PieceType::QUEEN),  chess::PieceType(chess::PieceType::KING),
};

std::uint64_t flipRanks(std::uint64_t bits) noexcept {
    std::uint64_t out = 0;
    for (int rank = 0; rank < 8; ++rank) {
        const std::uint64_t row = (bits >> (rank * 8)) & 0xFFULL;
        out |= row << ((7 - rank) * 8);
    }
    return out;
}

int colorIndex(Color color) noexcept {
    return color == Color::WHITE ? 0 : 1;
}

int promotionClass(chess::PieceType type) noexcept {
    switch (static_cast<int>(type.internal())) {
        case 4:  // QUEEN
            return 1;
        case 3:  // ROOK
            return 2;
        case 2:  // BISHOP
            return 3;
        case 1:  // KNIGHT
            return 4;
        default:
            return 0;
    }
}

}  // namespace

PositionSnapshot PositionSnapshot::fromBoard(const Board& board) {
    PositionSnapshot snapshot;
    for (int color = 0; color < 2; ++color) {
        const Color side = color == 0 ? Color::WHITE : Color::BLACK;
        for (int piece = 0; piece < 6; ++piece) {
            snapshot.pieces[static_cast<std::size_t>(color * 6 + piece)] =
                board.pieces(kPieceTypes[static_cast<std::size_t>(piece)], side).getBits();
        }
    }
    return snapshot;
}

void PositionHistory::push(const Board& board) {
    const PositionSnapshot snapshot = PositionSnapshot::fromBoard(board);
    if (count_ < snapshots_.size()) {
        snapshots_[count_] = snapshot;
        ++count_;
        return;
    }
    for (std::size_t i = 1; i < snapshots_.size(); ++i) {
        snapshots_[i - 1] = snapshots_[i];
    }
    snapshots_.back() = snapshot;
}

void PositionHistory::clear() noexcept {
    count_ = 0;
}

const PositionSnapshot* PositionHistory::at(std::size_t backIndex) const noexcept {
    if (backIndex >= count_) {
        return nullptr;
    }
    return &snapshots_[count_ - 1 - backIndex];
}

bool parseFeatureSet(std::string_view text, FeatureSet& out) noexcept {
    std::string lowered;
    lowered.reserve(text.size());
    for (const char c : text) {
        lowered.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lowered == "nohistory20" || lowered == "20") {
        out = FeatureSet::NoHistory20;
        return true;
    }
    if (lowered == "history56" || lowered == "56") {
        out = FeatureSet::History56;
        return true;
    }
    return false;
}

int orientedSquareIndex(chess::Square square, Color perspective) {
    const int index = square.index();
    return perspective == Color::BLACK ? (index ^ 56) : index;
}

std::uint16_t policyIndex(Move move, Color perspective) {
    const int from = orientedSquareIndex(move.from(), perspective);
    int to = 0;

    if (move.typeOf() == Move::CASTLING) {
        // chess-library represents castling as king-to-rook. The policy index
        // uses the standard king destination (g-file for kingside, c-file for
        // queenside) so both colours share the same encoding.
        const bool kingSide = move.to() > move.from();
        const int rank = move.from().index() >> 3;
        const int toFile = kingSide ? 6 : 2;
        to = orientedSquareIndex(chess::Square(rank * 8 + toFile), perspective);
    } else {
        to = orientedSquareIndex(move.to(), perspective);
    }

    const int promo = move.typeOf() == Move::PROMOTION ? promotionClass(move.promotionType()) : 0;
    return static_cast<std::uint16_t>((promo << 12) | (from << 6) | to);
}

PolicyIndexParts decodePolicyIndex(std::uint16_t index) {
    PolicyIndexParts parts;
    parts.from = (index >> 6) & 63;
    parts.to = index & 63;
    parts.promoClass = (index >> 12) & 7;
    return parts;
}

EncodedPosition encodePosition(const Board& board) {
    EncodedPosition encoded;
    const Color perspective = board.sideToMove();
    const int perspectiveColor = colorIndex(perspective);
    const bool flip = perspective == Color::BLACK;

    // Planes 0..11: current position only (no history — ADR-011). Current
    // player's pieces first, then the opponent's, rank-flipped for Black.
    for (int color = 0; color < 2; ++color) {
        const Color side = color == 0 ? Color::WHITE : Color::BLACK;
        const int planeBase = (color == perspectiveColor ? 0 : 6);
        for (int piece = 0; piece < 6; ++piece) {
            std::uint64_t bits =
                board.pieces(kPieceTypes[static_cast<std::size_t>(piece)], side).getBits();
            if (flip) {
                bits = flipRanks(bits);
            }
            encoded.planes[static_cast<std::size_t>(planeBase + piece)] = bits;
        }
    }

    const auto castling = board.castlingRights();
    using CastleSide = Board::CastlingRights::Side;
    encoded.planes[12] = castling.has(perspective, CastleSide::KING_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[13] = castling.has(perspective, CastleSide::QUEEN_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[14] = castling.has(~perspective, CastleSide::KING_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[15] = castling.has(~perspective, CastleSide::QUEEN_SIDE) ? ~0ULL : 0ULL;

    const chess::Square ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ) {
        encoded.planes[16] = 1ULL << orientedSquareIndex(ep, perspective);
    }
    encoded.planes[17] = board.halfMoveClock() >= 50 ? ~0ULL : 0ULL;
    encoded.planes[18] = board.isRepetition(1) ? ~0ULL : 0ULL;
    // Plane 19: thermometer bits for the halfmove clock scaled to the
    // 100-ply fifty-move horizon, plus a threefold bit. Bits 0..62: bit i
    // set iff i < ceil(63 * clock / 100); bit 63 set iff the current
    // position has occurred at least twice before.
    {
        const int clock = std::max(0, static_cast<int>(board.halfMoveClock()));
        const int clockBits = clock == 0 ? 0 : std::min(63, (63 * clock + 99) / 100);
        std::uint64_t plane19 = 0;
        for (int i = 0; i < clockBits; ++i) {
            plane19 |= 1ULL << i;
        }
        if (board.isRepetition(2)) {
            plane19 |= 1ULL << 63;
        }
        encoded.planes[19] = plane19;
    }
    return encoded;
}

LegacyEncodedPosition encodePositionLegacy(const Board& board, const PositionHistory& history) {
    LegacyEncodedPosition encoded;
    const Color perspective = board.sideToMove();
    const int perspectiveColor = colorIndex(perspective);
    const bool flip = perspective == Color::BLACK;

    for (int h = 0; h < kLegacyHistoryPlies; ++h) {
        const PositionSnapshot* snapshot = history.at(static_cast<std::size_t>(h));
        if (snapshot == nullptr) {
            if (h == 0 && history.size() == 0) {
                // Convenience path: no history supplied, encode the current board.
                const PositionSnapshot current = PositionSnapshot::fromBoard(board);
                for (int color = 0; color < 2; ++color) {
                    const int planeBase = h * kPiecePlanes + (color == perspectiveColor ? 0 : 6);
                    for (int piece = 0; piece < 6; ++piece) {
                        std::uint64_t bits = current.pieces[static_cast<std::size_t>(color * 6 + piece)];
                        if (flip) {
                            bits = flipRanks(bits);
                        }
                        encoded.planes[static_cast<std::size_t>(planeBase + piece)] = bits;
                    }
                }
            }
            continue;
        }

        for (int color = 0; color < 2; ++color) {
            const int planeBase = h * kPiecePlanes + (color == perspectiveColor ? 0 : 6);
            for (int piece = 0; piece < 6; ++piece) {
                std::uint64_t bits = snapshot->pieces[static_cast<std::size_t>(color * 6 + piece)];
                if (flip) {
                    bits = flipRanks(bits);
                }
                encoded.planes[static_cast<std::size_t>(planeBase + piece)] = bits;
            }
        }
    }

    const auto castling = board.castlingRights();
    using CastleSide = Board::CastlingRights::Side;
    encoded.planes[48] = castling.has(perspective, CastleSide::KING_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[49] = castling.has(perspective, CastleSide::QUEEN_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[50] = castling.has(~perspective, CastleSide::KING_SIDE) ? ~0ULL : 0ULL;
    encoded.planes[51] = castling.has(~perspective, CastleSide::QUEEN_SIDE) ? ~0ULL : 0ULL;

    const chess::Square ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ) {
        encoded.planes[52] = 1ULL << orientedSquareIndex(ep, perspective);
    }
    encoded.planes[53] = board.halfMoveClock() >= 50 ? ~0ULL : 0ULL;
    encoded.planes[54] = board.isRepetition(1) ? ~0ULL : 0ULL;
    // Plane 55: thermometer bits for the halfmove clock scaled to the
    // 100-ply fifty-move horizon, plus a threefold bit. Bits 0..62: bit i
    // set iff i < ceil(63 * clock / 100); bit 63 set iff the current
    // position has occurred at least twice before.
    {
        const int clock = std::max(0, static_cast<int>(board.halfMoveClock()));
        const int clockBits = clock == 0 ? 0 : std::min(63, (63 * clock + 99) / 100);
        std::uint64_t plane55 = 0;
        for (int i = 0; i < clockBits; ++i) {
            plane55 |= 1ULL << i;
        }
        if (board.isRepetition(2)) {
            plane55 |= 1ULL << 63;
        }
        encoded.planes[55] = plane55;
    }
    return encoded;
}

LegacyEncodedPosition encodePositionLegacy(const Board& board) {
    return encodePositionLegacy(board, PositionHistory{});
}

std::array<std::uint8_t, kLegacyEncodedBytes> LegacyEncodedPosition::bytes() const {
    std::array<std::uint8_t, kLegacyEncodedBytes> out{};
    for (int plane = 0; plane < kLegacyInputPlanes; ++plane) {
        const std::uint64_t bits = planes[static_cast<std::size_t>(plane)];
        for (int byte = 0; byte < kPlaneBytes; ++byte) {
            out[static_cast<std::size_t>(plane * kPlaneBytes + byte)] =
                static_cast<std::uint8_t>((bits >> (byte * 8)) & 0xFFULL);
        }
    }
    return out;
}

std::array<std::uint8_t, kEncodedBytes> EncodedPosition::bytes() const {
    std::array<std::uint8_t, kEncodedBytes> out{};
    for (int plane = 0; plane < kInputPlanes; ++plane) {
        const std::uint64_t bits = planes[static_cast<std::size_t>(plane)];
        for (int byte = 0; byte < kPlaneBytes; ++byte) {
            out[static_cast<std::size_t>(plane * kPlaneBytes + byte)] =
                static_cast<std::uint8_t>((bits >> (byte * 8)) & 0xFFULL);
        }
    }
    return out;
}

namespace {

std::vector<PolicyTargetEntry> quantizePolicyTarget(const std::vector<MoveVisit>& visits,
                                                      const std::vector<double>& weights, Color perspective,
                                                      int topK) {
    std::vector<PolicyTargetEntry> target;
    if (topK <= 0 || visits.empty()) {
        return target;
    }

    struct Candidate {
        std::uint16_t index = kInvalidPolicyIndex;
        double weight = 0.0;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(visits.size());
    for (std::size_t i = 0; i < visits.size(); ++i) {
        candidates.push_back({policyIndex(visits[i].move, perspective), weights[i]});
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.weight != b.weight) {
            return a.weight > b.weight;
        }
        return a.index < b.index;
    });

    const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(topK), candidates.size());
    double selectedWeight = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        selectedWeight += candidates[i].weight;
    }
    if (!(selectedWeight > 0.0)) {
        candidates[0].weight = 1.0;
        selectedWeight = 1.0;
    }

    target.resize(static_cast<std::size_t>(topK));
    for (std::size_t i = 0; i < count; ++i) {
        const double fraction = candidates[i].weight / selectedWeight;
        int probability = static_cast<int>(std::lround(fraction * 65535.0));
        probability = std::clamp(probability, 0, 65535);
        if (candidates[i].weight > 0.0 && probability == 0) {
            probability = 1;
        }
        target[i].index = candidates[i].index;
        target[i].probability = static_cast<std::uint16_t>(probability);
    }
    return target;
}

}  // namespace

std::vector<double> adjustedWeights(const std::vector<MoveVisit>& moves) {
    std::vector<double> weights(moves.size(), 0.0);
    if (moves.empty()) {
        return weights;
    }
    const auto visitsOf = [](const MoveVisit& m) { return m.visits > 0 ? static_cast<double>(m.visits) : 0.0; };
    const auto priorOf = [](const MoveVisit& m) {
        return std::isfinite(m.prior) && m.prior > 0.0 ? m.prior : 0.0;
    };

    bool anyWin = false;
    bool anyDraw = false;
    bool anyUnknown = false;
    std::uint16_t minWinDist = 0;
    std::uint16_t maxLossDist = 0;
    for (const MoveVisit& m : moves) {
        switch (m.proven) {
            case Proven::Win:
                if (!anyWin || m.provenDist < minWinDist) {
                    minWinDist = m.provenDist;
                }
                anyWin = true;
                break;
            case Proven::Draw:
                anyDraw = true;
                break;
            case Proven::Unknown:
                anyUnknown = true;
                break;
            case Proven::Loss:
                if (m.provenDist > maxLossDist) {
                    maxLossDist = m.provenDist;
                }
                break;
        }
    }

    // Fill weights for the selected support class. `visits` split when any
    // visits exist; UNKNOWN additionally falls back to priors, then equal.
    const auto fill = [&](const auto& selected, bool priorFallback) {
        double totalVisits = 0.0;
        double totalPriors = 0.0;
        for (const std::size_t i : selected) {
            totalVisits += visitsOf(moves[i]);
            totalPriors += priorOf(moves[i]);
        }
        for (const std::size_t i : selected) {
            if (totalVisits > 0.0) {
                weights[i] = visitsOf(moves[i]);
            } else if (priorFallback && totalPriors > 0.0) {
                weights[i] = priorOf(moves[i]);
            } else {
                weights[i] = 1.0;
            }
        }
    };

    if (anyWin) {
        std::vector<std::size_t> selected;
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (moves[i].proven == Proven::Win && moves[i].provenDist == minWinDist) {
                selected.push_back(i);
            }
        }
        fill(selected, false);
    } else if (anyDraw) {
        std::vector<std::size_t> selected;
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (moves[i].proven == Proven::Draw) {
                selected.push_back(i);
            }
        }
        fill(selected, false);
    } else if (anyUnknown) {
        std::vector<std::size_t> selected;
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (moves[i].proven == Proven::Unknown) {
                selected.push_back(i);
            }
        }
        fill(selected, true);
    } else {
        // Every move provably loses: keep only the longest-delaying defences.
        std::vector<std::size_t> selected;
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (moves[i].proven == Proven::Loss && moves[i].provenDist == maxLossDist) {
                selected.push_back(i);
            }
        }
        fill(selected, false);
    }
    return weights;
}

std::vector<PolicyTargetEntry> makePolicyTarget(const std::vector<MoveVisit>& visits, Color perspective, int topK) {
    if (topK <= 0 || visits.empty()) {
        return {};
    }
    double totalVisits = 0.0;
    double totalPriors = 0.0;
    for (const MoveVisit& visit : visits) {
        totalVisits += visit.visits > 0 ? static_cast<double>(visit.visits) : 0.0;
        totalPriors += std::isfinite(visit.prior) && visit.prior > 0.0 ? visit.prior : 0.0;
    }
    std::vector<double> weights(visits.size(), 0.0);
    for (std::size_t i = 0; i < visits.size(); ++i) {
        if (totalVisits > 0.0) {
            weights[i] = visits[i].visits > 0 ? static_cast<double>(visits[i].visits) : 0.0;
        } else if (totalPriors > 0.0) {
            weights[i] = std::isfinite(visits[i].prior) && visits[i].prior > 0.0 ? visits[i].prior : 0.0;
        } else {
            weights[i] = 1.0;
        }
    }
    return quantizePolicyTarget(visits, weights, perspective, topK);
}

std::vector<PolicyTargetEntry> makeAdjustedPolicyTarget(const std::vector<MoveVisit>& visits, Color perspective,
                                                        int topK) {
    return quantizePolicyTarget(visits, adjustedWeights(visits), perspective, topK);
}

std::vector<std::uint16_t> makeLegalMoveIndices(const std::vector<MoveVisit>& visits, Color perspective) {
    if (visits.size() > static_cast<std::size_t>(kMaxLegalMoves)) {
        throw std::runtime_error("too many legal moves for replay record");
    }
    std::vector<std::uint16_t> indices;
    indices.reserve(visits.size());
    for (const MoveVisit& visit : visits) {
        indices.push_back(policyIndex(visit.move, perspective));
    }
    std::sort(indices.begin(), indices.end());
    if (std::adjacent_find(indices.begin(), indices.end()) != indices.end()) {
        throw std::runtime_error("duplicate legal move in root statistics");
    }
    return indices;
}

}  // namespace chessgo
