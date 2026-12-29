#include "chessgo/neural_client.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <cerrno>
#include <netdb.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace chessgo {

namespace {

class TransportError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;

void ensureNetworkInitialized() {
    static const bool initialized = [] {
        WSADATA data{};
        const int result = WSAStartup(MAKEWORD(2, 2), &data);
        return result == 0;
    }();
    if (!initialized) {
        throw TransportError("WSAStartup failed");
    }
}

void closeNativeSocket(NativeSocket socket) noexcept {
    if (socket != kInvalidSocket) {
        closesocket(socket);
    }
}

int lastSocketError() noexcept {
    return WSAGetLastError();
}

bool isInterrupted(int error) noexcept {
    return error == WSAEINTR;
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSocket = -1;

void ensureNetworkInitialized() {}

void closeNativeSocket(NativeSocket socket) noexcept {
    if (socket != kInvalidSocket) {
        ::close(socket);
    }
}

int lastSocketError() noexcept {
    return errno;
}

bool isInterrupted(int error) noexcept {
    return error == EINTR;
}
#endif

void writeU16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void writeU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
    }
}

std::uint16_t readU16(const std::uint8_t* data) {
    return static_cast<std::uint16_t>(data[0]) | static_cast<std::uint16_t>(data[1] << 8);
}

std::uint32_t readU32(const std::uint8_t* data) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(data[i]) << (8 * i);
    }
    return value;
}

float readF32(const std::uint8_t* data) {
    static_assert(sizeof(float) == sizeof(std::uint32_t), "32-bit float required");
    const std::uint32_t bits = readU32(data);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

NeuralClient::NeuralClient(NeuralClientConfig config) : config_(std::move(config)) {
    if (config_.port <= 0 || config_.port > 65535) {
        throw std::invalid_argument("NeuralClient port out of range");
    }
    if (config_.timeoutMs <= 0) {
        config_.timeoutMs = 30000;
    }
    // Connect lazily so constructing an evaluator cannot fail before the server
    // has finished starting up; evaluate() performs the first connection.
}

NeuralClient::~NeuralClient() {
    close();
}

void NeuralClient::close() noexcept {
    if (socket_ >= 0) {
        closeNativeSocket(static_cast<NativeSocket>(socket_));
        socket_ = -1;
    }
}

void NeuralClient::connect() {
    close();
    ensureNetworkInitialized();

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* results = nullptr;
    const std::string portText = std::to_string(config_.port);
    const int lookup = getaddrinfo(config_.host.c_str(), portText.c_str(), &hints, &results);
    if (lookup != 0 || results == nullptr) {
        throw TransportError("cannot resolve neural server host " + config_.host);
    }

    NativeSocket connected = kInvalidSocket;
    std::string lastError = "unknown error";
    for (addrinfo* entry = results; entry != nullptr; entry = entry->ai_next) {
        NativeSocket candidate = ::socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
        if (candidate == kInvalidSocket) {
            lastError = "socket() failed";
            continue;
        }

#if defined(_WIN32)
        DWORD timeout = static_cast<DWORD>(config_.timeoutMs);
        setsockopt(candidate, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
        setsockopt(candidate, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
        timeval timeout{};
        timeout.tv_sec = config_.timeoutMs / 1000;
        timeout.tv_usec = (config_.timeoutMs % 1000) * 1000;
        setsockopt(candidate, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(candidate, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
        // Small leaf batches are latency-sensitive: disable Nagle so a request
        // is never delayed waiting for a piggybacked ACK (output unchanged).
        const int noDelay = 1;
        setsockopt(candidate, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&noDelay), sizeof(noDelay));

        if (::connect(candidate, entry->ai_addr, static_cast<int>(entry->ai_addrlen)) == 0) {
            connected = candidate;
            break;
        }
        lastError = "connect() failed with code " + std::to_string(lastSocketError());
        closeNativeSocket(candidate);
    }
    freeaddrinfo(results);

    if (connected == kInvalidSocket) {
        throw TransportError("cannot connect to neural server " + config_.host + ":" + portText + " (" + lastError + ")");
    }
    socket_ = static_cast<std::intptr_t>(connected);
}

void NeuralClient::ensureConnected() {
    if (socket_ < 0) {
        connect();
    }
}

void NeuralClient::sendAll(const std::uint8_t* data, std::size_t size) {
    std::size_t sent = 0;
    while (sent < size) {
#if defined(_WIN32)
        const int chunk = static_cast<int>(std::min<std::size_t>(size - sent, 1U << 20));
        const int result = ::send(static_cast<NativeSocket>(socket_), reinterpret_cast<const char*>(data + sent), chunk, 0);
#else
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
        const ssize_t result = ::send(static_cast<NativeSocket>(socket_), data + sent, size - sent, flags);
#endif
        if (result < 0) {
            const int error = lastSocketError();
            if (isInterrupted(error)) {
                continue;
            }
            throw TransportError("neural send failed with code " + std::to_string(error));
        }
        if (result == 0) {
            throw TransportError("neural connection closed while sending");
        }
        sent += static_cast<std::size_t>(result);
    }
}

void NeuralClient::recvAll(std::uint8_t* data, std::size_t size) {
    std::size_t received = 0;
    while (received < size) {
#if defined(_WIN32)
        const int chunk = static_cast<int>(std::min<std::size_t>(size - received, 1U << 20));
        const int result = ::recv(static_cast<NativeSocket>(socket_), reinterpret_cast<char*>(data + received), chunk, 0);
#else
        const ssize_t result = ::recv(static_cast<NativeSocket>(socket_), data + received, size - received, 0);
#endif
        if (result < 0) {
            const int error = lastSocketError();
            if (isInterrupted(error)) {
                continue;
            }
            throw TransportError("neural receive failed with code " + std::to_string(error));
        }
        if (result == 0) {
            throw TransportError("neural server closed the connection");
        }
        received += static_cast<std::size_t>(result);
    }
}

std::vector<NeuralClient::Response> NeuralClient::evaluateOncePacked(
    const std::vector<std::vector<std::uint8_t>>& positions,
    const std::vector<std::vector<std::uint16_t>>& legalIndices) {
    if (positions.empty()) {
        return {};
    }
    if (positions.size() != legalIndices.size()) {
        throw std::invalid_argument("positions and legalIndices must have the same size");
    }
    if (positions.size() > static_cast<std::size_t>(kMaxNeuralBatch)) {
        throw std::invalid_argument("neural batch exceeds kMaxNeuralBatch");
    }
    const std::size_t encodedBytes = static_cast<std::size_t>(featureSetEncodedBytes(config_.featureSet));
    for (const auto& position : positions) {
        if (position.size() != encodedBytes) {
            throw std::invalid_argument("position size " + std::to_string(position.size()) +
                                        " does not match featureset " + featureSetName(config_.featureSet) +
                                        " (" + std::to_string(encodedBytes) + " bytes); pass the matching --featureset");
        }
    }

    // Encode the complete request into one buffer so one sendAll() call covers it.
    std::size_t requestSize = 24;
    for (const auto& indices : legalIndices) {
        if (indices.size() > static_cast<std::size_t>(kMaxNeuralLegalMoves)) {
            throw std::invalid_argument("legal move list exceeds kMaxNeuralLegalMoves");
        }
        requestSize += encodedBytes + 2 + indices.size() * 2;
    }
    std::vector<std::uint8_t> request;
    request.reserve(requestSize);
    writeU32(request, kNeuralMagic);
    writeU32(request, kNeuralVersion);
    writeU32(request, static_cast<std::uint32_t>(positions.size()));
    writeU32(request, static_cast<std::uint32_t>(config_.modelId));
    writeU32(request, static_cast<std::uint32_t>(featureSetPlanes(config_.featureSet)));
    writeU32(request, static_cast<std::uint32_t>(encodedBytes));
    for (std::size_t i = 0; i < positions.size(); ++i) {
        request.insert(request.end(), positions[i].begin(), positions[i].end());
        writeU16(request, static_cast<std::uint16_t>(legalIndices[i].size()));
        for (const std::uint16_t index : legalIndices[i]) {
            writeU16(request, index);
        }
    }
    sendAll(request.data(), request.size());

    std::vector<std::uint8_t> header(12);
    recvAll(header.data(), header.size());
    const std::uint32_t magic = readU32(header.data());
    const std::uint32_t version = readU32(header.data() + 4);
    const std::uint32_t batch = readU32(header.data() + 8);
    if (magic != kNeuralMagic || (version != kNeuralVersion && version != kNeuralVersionLegacy)) {
        throw std::runtime_error("bad neural response header");
    }
    if (batch != positions.size()) {
        throw std::runtime_error("neural response batch size mismatch");
    }

    std::vector<Response> responses;
    responses.reserve(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        std::array<std::uint8_t, 6> fixed{};
        recvAll(fixed.data(), fixed.size());
        Response response;
        response.value = readF32(fixed.data());
        const std::uint16_t count = readU16(fixed.data() + 4);
        if (count != legalIndices[i].size()) {
            throw std::runtime_error("neural response legal move count mismatch");
        }
        std::vector<std::uint8_t> policyBytes(static_cast<std::size_t>(count) * 4);
        if (!policyBytes.empty()) {
            recvAll(policyBytes.data(), policyBytes.size());
        }
        response.policy.resize(count);
        for (std::size_t j = 0; j < count; ++j) {
            response.policy[j] = readF32(policyBytes.data() + j * 4);
        }
        responses.push_back(std::move(response));
    }
    return responses;
}

std::vector<NeuralClient::Response> NeuralClient::evaluateOnce(
    const std::vector<EncodedPosition>& positions,
    const std::vector<std::vector<std::uint16_t>>& legalIndices) {
    std::vector<std::vector<std::uint8_t>> packed;
    packed.reserve(positions.size());
    for (const EncodedPosition& position : positions) {
        const auto bytes = position.bytes();
        packed.emplace_back(bytes.begin(), bytes.end());
    }
    return evaluateOncePacked(packed, legalIndices);
}

std::vector<NeuralClient::Response> NeuralClient::evaluatePacked(
    const std::vector<std::vector<std::uint8_t>>& positions,
    const std::vector<std::vector<std::uint16_t>>& legalIndices) {
    if (positions.empty()) {
        return {};
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            ensureConnected();
            return evaluateOncePacked(positions, legalIndices);
        } catch (const TransportError&) {
            close();
            if (attempt == 1) {
                throw;
            }
        }
    }
    return {};
}

std::vector<NeuralClient::Response> NeuralClient::evaluate(
    const std::vector<EncodedPosition>& positions,
    const std::vector<std::vector<std::uint16_t>>& legalIndices) {
    std::vector<std::vector<std::uint8_t>> packed;
    packed.reserve(positions.size());
    for (const EncodedPosition& position : positions) {
        const auto bytes = position.bytes();
        packed.emplace_back(bytes.begin(), bytes.end());
    }
    return evaluatePacked(packed, legalIndices);
}

std::vector<Evaluation> NeuralEvaluator::evaluateBatch(const std::vector<EvaluationRequest>& requests) const {
    std::vector<std::vector<std::uint16_t>> legalIndices;
    legalIndices.reserve(requests.size());

    static const std::vector<Move> kEmptyLegal;
    static const PositionHistory kEmptyHistory;
    // Encode in this client's featureset: legacy checkpoints get the
    // 56-plane history encoding (request history, or current board only),
    // current checkpoints get the 20-plane no-history encoding.
    const bool legacy = client_.featureSet() == FeatureSet::History56;
    std::vector<std::vector<std::uint8_t>> packedPositions;
    packedPositions.reserve(requests.size());
    for (const EvaluationRequest& request : requests) {
        if (request.board == nullptr) {
            throw std::invalid_argument("EvaluationRequest has no board");
        }
        const Board& board = *request.board;
        if (legacy) {
            const PositionHistory& history = request.history != nullptr ? *request.history : kEmptyHistory;
            const auto bytes = encodePositionLegacy(board, history).bytes();
            packedPositions.emplace_back(bytes.begin(), bytes.end());
        } else {
            const auto bytes = encodePosition(board).bytes();
            packedPositions.emplace_back(bytes.begin(), bytes.end());
        }
        const std::vector<Move>& legal = request.legal != nullptr ? *request.legal : kEmptyLegal;
        std::vector<std::uint16_t> indices;
        indices.reserve(legal.size());
        for (const Move move : legal) {
            indices.push_back(policyIndex(move, board.sideToMove()));
        }
        legalIndices.push_back(std::move(indices));
    }

    const std::vector<NeuralClient::Response> responses = client_.evaluatePacked(packedPositions, legalIndices);
    if (responses.size() != requests.size()) {
        throw std::runtime_error("neural evaluator returned the wrong number of responses");
    }

    std::vector<Evaluation> evaluations;
    evaluations.reserve(requests.size());
    for (std::size_t i = 0; i < responses.size(); ++i) {
        Evaluation evaluation;
        evaluation.value = responses[i].value;
        evaluation.policy = responses[i].policy;
        evaluations.push_back(std::move(evaluation));
    }
    return evaluations;
}

}  // namespace chessgo
