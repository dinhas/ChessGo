#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chessgo/encoding.hpp"
#include "chessgo/evaluator.hpp"

namespace chessgo {

// Length-prefixed little-endian protocol shared with python/chessgo/protocol.py:
//   request v2 = magic u32, version u32 (2), batch u32, model_id u32,
//                input_planes u32, encoded_bytes u32,
//                per position: encoded_bytes plane bytes, legal_count u16, legal indices u16[]
//   response   = magic u32, version u32, batch u32,
//                per position: value f32, legal_count u16, probabilities f32[]
// The v2 featureset fields let one client process family serve both the
// current 20-plane and legacy 56-plane checkpoints (old-vs-new matches).
inline constexpr std::uint32_t kNeuralMagic = 0x314E4743;  // bytes "CGN1"
inline constexpr std::uint32_t kNeuralVersion = 2;
inline constexpr std::uint32_t kNeuralVersionLegacy = 1;
inline constexpr int kMaxNeuralBatch = 256;
inline constexpr int kMaxNeuralLegalMoves = 256;

struct NeuralClientConfig {
    std::string host = "127.0.0.1";
    int port = 5000;
    int modelId = 0;
    int timeoutMs = 30000;
    // Featureset of the model this client talks to; must match the weights
    // registered under modelId on the server.
    FeatureSet featureSet = FeatureSet::NoHistory20;
};

class NeuralClient {
   public:
    struct Response {
        float value = 0.0f;
        std::vector<float> policy;
    };

    explicit NeuralClient(NeuralClientConfig config);
    ~NeuralClient();
    NeuralClient(const NeuralClient&) = delete;
    NeuralClient& operator=(const NeuralClient&) = delete;

    // Evaluates a batch. policy in each response is aligned with the matching
    // legalIndices entry. Retries once after a transport failure.
    std::vector<Response> evaluate(const std::vector<EncodedPosition>& positions,
                                   const std::vector<std::vector<std::uint16_t>>& legalIndices);

    // Same, for pre-packed positions of this client's featureset (160 bytes
    // for NoHistory20, 448 for History56). Every entry must have exactly
    // featureSetEncodedBytes(featureSet()) bytes.
    std::vector<Response> evaluatePacked(const std::vector<std::vector<std::uint8_t>>& positions,
                                         const std::vector<std::vector<std::uint16_t>>& legalIndices);

    FeatureSet featureSet() const noexcept { return config_.featureSet; }

    bool isConnected() const noexcept { return socket_ >= 0; }
    void close() noexcept;

   private:
    void connect();
    void ensureConnected();
    std::vector<Response> evaluateOnce(const std::vector<EncodedPosition>& positions,
                                       const std::vector<std::vector<std::uint16_t>>& legalIndices);
    std::vector<Response> evaluateOncePacked(const std::vector<std::vector<std::uint8_t>>& positions,
                                             const std::vector<std::vector<std::uint16_t>>& legalIndices);
    void sendAll(const std::uint8_t* data, std::size_t size);
    void recvAll(std::uint8_t* data, std::size_t size);

    NeuralClientConfig config_;
    std::intptr_t socket_ = -1;
};

// BatchedEvaluator implementation that encodes positions and forwards them to
// a Python (or any protocol-compatible) inference server.
class NeuralEvaluator final : public BatchedEvaluator {
   public:
    explicit NeuralEvaluator(NeuralClient& client) : client_(client) {}
    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override;

   private:
    NeuralClient& client_;
};

}  // namespace chessgo
