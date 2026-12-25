#include "chessgo/selfplay.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chessgo/mcts.hpp"

namespace chessgo {

namespace {

std::string jsonEscape(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    return out;
}

void writeSidecar(const std::string& path, const std::string& fileBase, const ReplayShardInfo& info,
                  const SelfPlayGameResult& result) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open replay sidecar for writing: " + path);
    }
    out << "{\"file\":\"" << fileBase << ".cgr\""
        << ",\"records\":" << info.recordCount << ",\"crc32\":" << info.crc32
        << ",\"generation\":" << info.generation << ",\"worker\":" << info.workerId
        << ",\"game\":" << info.gameId << ",\"seed\":" << info.seed << ",\"result\":" << result.result
        << ",\"reason\":\"" << (result.adjudicated ? "adjudication_cap" : toString(result.reason)) << "\""
        << ",\"adjudicated\":" << (result.adjudicated ? "true" : "false")
        << ",\"plies\":" << result.plies
        << ",\"startType\":" << result.startType << ",\"startIndex\":" << result.startIndex
        << ",\"startSource\":\"" << jsonEscape(result.startSource) << "\""
        << ",\"resetClock\":" << (result.resetClock ? "true" : "false") << "}\n";
    if (!out) {
        throw std::runtime_error("failed while writing replay sidecar: " + path);
    }
}

// Thread-safe coalescing wrapper used for multi-game self-play: game
// threads submit their per-game leaf batches here and a single dispatcher
// thread merges queued requests (up to a target/max batch size) into one
// underlying evaluateBatch call, then splits the responses back out. This
// is what lets several interleaved games in one worker fill GPU batches
// instead of issuing many tiny per-game forwards; the underlying evaluator
// (e.g. a single-socket NeuralClient) is only ever called from the
// dispatcher thread.
class CoalescingEvaluator final : public BatchedEvaluator {
   public:
    CoalescingEvaluator(const BatchedEvaluator& underlying, int targetBatch, int maxBatch)
        : underlying_(&underlying),
          targetBatch_(std::max(1, targetBatch)),
          maxBatch_(std::max(1, maxBatch)) {
        thread_ = std::thread([this] { dispatchLoop(); });
    }
    ~CoalescingEvaluator() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        condition_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    CoalescingEvaluator(const CoalescingEvaluator&) = delete;
    CoalescingEvaluator& operator=(const CoalescingEvaluator&) = delete;

    std::vector<Evaluation> evaluateBatch(const std::vector<EvaluationRequest>& requests) const override {
        if (requests.empty()) {
            return {};
        }
        auto job = std::make_shared<Job>();
        job->requests = requests;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(job);
        }
        condition_.notify_one();
        {
            std::unique_lock<std::mutex> lock(mutex_);
            doneCondition_.wait(lock, [&] { return job->done; });
        }
        if (job->error) {
            std::rethrow_exception(job->error);
        }
        return job->responses;
    }

   private:
    struct Job {
        std::vector<EvaluationRequest> requests;
        std::vector<Evaluation> responses;
        std::exception_ptr error;
        bool done = false;
    };

    void dispatchLoop() {
        while (true) {
            std::shared_ptr<Job> first;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    return;  // stop requested and drained
                }
                first = queue_.front();
                queue_.pop_front();
            }
            std::vector<std::shared_ptr<Job>> jobs{first};
            std::size_t total = first->requests.size();
            // Grace period for sibling game threads to submit their batches
            // so the merged call is actually large. Sibling threads first
            // spend time on CPU-side selection (movegen for their leaves);
            // a 2ms window routinely expired before they submitted, firing
            // the merged call with only the first job (mean server batch
            // stayed in single digits in the Kaggle smoke). 3ms balances
            // batch filling against per-round latency now that per-game
            // batches (32 leaves) and in-flight games (64/worker) are large:
            // the first job alone is a respectable server batch.
            const auto graceDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3);
            while (total < static_cast<std::size_t>(targetBatch_) &&
                   total < static_cast<std::size_t>(maxBatch_)) {
                std::unique_lock<std::mutex> lock(mutex_);
                if (queue_.empty()) {
                    if (condition_.wait_until(lock, graceDeadline, [&] { return stop_ || !queue_.empty(); })) {
                        // a job arrived (or stop)
                    } else {
                        break;  // grace elapsed
                    }
                    if (queue_.empty()) {
                        break;
                    }
                }
                auto next = queue_.front();
                queue_.pop_front();
                lock.unlock();
                const std::size_t nextSize = next->requests.size();
                if (total + nextSize > static_cast<std::size_t>(maxBatch_) && total > 0) {
                    // Too large to merge now; hold it for the next round by
                    // putting it back at the front.
                    std::lock_guard<std::mutex> relock(mutex_);
                    queue_.push_front(next);
                    break;
                }
                jobs.push_back(std::move(next));
                total += nextSize;
            }

            std::vector<EvaluationRequest> merged;
            merged.reserve(total);
            std::vector<std::size_t> offsets;
            offsets.reserve(jobs.size());
            for (const auto& job : jobs) {
                offsets.push_back(merged.size());
                merged.insert(merged.end(), job->requests.begin(), job->requests.end());
            }
            std::vector<Evaluation> evaluations;
            std::exception_ptr error;
            try {
                evaluations = underlying_->evaluateBatch(merged);
                if (evaluations.size() != merged.size()) {
                    throw std::runtime_error("coalesced evaluator returned the wrong number of evaluations");
                }
            } catch (...) {
                error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    if (error) {
                        jobs[i]->error = error;
                    } else {
                        const std::size_t begin = offsets[i];
                        const std::size_t end = begin + jobs[i]->requests.size();
                        jobs[i]->responses.assign(evaluations.begin() + static_cast<std::ptrdiff_t>(begin),
                                                  evaluations.begin() + static_cast<std::ptrdiff_t>(end));
                    }
                    jobs[i]->done = true;
                }
            }
            doneCondition_.notify_all();
        }
    }

    const BatchedEvaluator* underlying_;
    int targetBatch_;
    int maxBatch_;
    mutable std::mutex mutex_;
    mutable std::condition_variable condition_;
    mutable std::condition_variable doneCondition_;
    mutable std::deque<std::shared_ptr<Job>> queue_;
    mutable bool stop_ = false;
    std::thread thread_;
};

}  // namespace

std::vector<ReplayRecord> playSelfPlayGame(const BatchedEvaluator& evaluator, const SelfPlayConfig& config,
                                           std::uint32_t gameId, std::uint64_t gameSeed,
                                           SelfPlayGameResult* result, const StartPosition* start) {
    if (config.startType < 0 || config.startType > 7) {
        throw std::invalid_argument("SelfPlayConfig.startType must be in [0, 7]");
    }
    Game game = start != nullptr ? start->game : Game();

    // Temperature-exploration copies sample from a short temperature window
    // even on otherwise clean (temperaturePlies=0) start types (§5.4).
    const bool explore = start != nullptr && start->explore && config.exploreTemperaturePlies >= 0;
    const int temperaturePlies = explore ? config.exploreTemperaturePlies : config.temperaturePlies;
    const float temperature = explore ? config.exploreTemperature : config.temperature;

    MctsConfig mctsConfig;
    mctsConfig.cPuct = config.cPuct;
    mctsConfig.dirichletAlpha = config.dirichletAlpha;
    mctsConfig.dirichletEpsilon = config.dirichletEpsilon;
    mctsConfig.fpuReduction = config.fpuReduction;
    mctsConfig.fpuValue = config.fpuValue;

    MCTS mcts(evaluator, mctsConfig);
    mcts.seed(gameSeed);
    mcts.reset(game.board());

    const int visits = std::max(1, config.visits);
    const int batch = std::max(1, config.batchSize);
    const int maxPlies = std::max(1, config.maxPlies);

    std::mt19937_64 moveRng(gameSeed ^ 0x9E3779B97F4A7C15ULL);
    std::vector<ReplayRecord> records;
    records.reserve(static_cast<std::size_t>(std::min(maxPlies, 256)));

    for (int ply = 0; ply < maxPlies; ++ply) {
        const TerminalStatus before = game.terminalStatus();
        if (before.isTerminal) {
            break;
        }

        if (config.useNoise && ply < config.noisePlies) {
            mcts.addDirichletNoise();
        }
        mcts.searchBatched(visits, batch);
        if (mcts.rootVisits() == 0) {
            break;
        }

        std::vector<MoveVisit> moveVisits;
        const std::vector<RootChildStats> stats = mcts.rootStats();
        moveVisits.reserve(stats.size());
        for (const RootChildStats& stat : stats) {
            MoveVisit mv;
            mv.move = stat.move;
            mv.visits = stat.visits;
            mv.prior = stat.prior;
            mv.proven = stat.proven;
            mv.provenDist = stat.provenDist;
            moveVisits.push_back(mv);
        }

        ReplayRecord record;
        record.planes = encodePosition(game.board()).bytes();
        // Proof-aware target (§4.2): proven mates/draws take all mass; the
        // same adjusted support drives the move sampling below.
        const std::vector<PolicyTargetEntry> target =
            makeAdjustedPolicyTarget(moveVisits, game.sideToMove(), kReplayTopK);
        const std::size_t targetCount = std::min<std::size_t>(target.size(), static_cast<std::size_t>(kReplayTopK));
        for (std::size_t i = 0; i < targetCount; ++i) {
            record.policyIndex[i] = target[i].index;
            record.policyProbability[i] = target[i].probability;
        }
        for (std::size_t i = targetCount; i < static_cast<std::size_t>(kReplayTopK); ++i) {
            record.policyIndex[i] = kInvalidPolicyIndex;
            record.policyProbability[i] = 0;
        }
        const std::vector<std::uint16_t> legalMoves = makeLegalMoveIndices(moveVisits, game.sideToMove());
        record.legalMoveCount = static_cast<std::uint16_t>(legalMoves.size());
        record.reserved = static_cast<std::uint16_t>(config.startType);
        record.legalMoveIndex.fill(kInvalidPolicyIndex);
        for (std::size_t i = 0; i < legalMoves.size(); ++i) {
            record.legalMoveIndex[i] = legalMoves[i];
        }
        record.ply = static_cast<std::uint16_t>(ply);
        record.flags = game.sideToMove() == Color::BLACK ? 1 : 0;
        record.gameId = gameId;
        record.generation = config.generation;
        records.push_back(record);

        const Move move = (ply < temperaturePlies) ? mcts.sampleMove(temperature, moveRng) : mcts.bestMove();
        if (move == Move(Move::NO_MOVE)) {
            break;
        }
        const bool advanced = mcts.advanceRoot(move);
        if (!game.play(move)) {
            break;
        }
        if (!advanced) {
            mcts.reset(game.board());
        }
    }

    const TerminalStatus finalStatus = game.terminalStatus();
    TerminalReason reason = finalStatus.reason;
    bool adjudicated = false;
    int gameResult = 0;  // +1 White wins, -1 Black wins, 0 draw
    if (finalStatus.isTerminal) {
        if (finalStatus.reason == TerminalReason::Checkmate) {
            gameResult = game.sideToMove() == Color::WHITE ? -1 : 1;
        }
    } else {
        adjudicated = true;
        reason = TerminalReason::None;
    }

    for (ReplayRecord& record : records) {
        const bool black = (record.flags & 1U) != 0;
        if (gameResult == 0) {
            record.value = 0;
        } else if ((gameResult > 0 && !black) || (gameResult < 0 && black)) {
            record.value = 1;
        } else {
            record.value = -1;
        }
        if (adjudicated) {
            record.flags |= 2U;
        }
    }

    if (result != nullptr) {
        result->plies = static_cast<int>(records.size());
        result->result = gameResult;
        result->reason = reason;
        result->adjudicated = adjudicated;
        result->seed = gameSeed;
        result->startType = config.startType;
        result->startIndex = start != nullptr ? start->lineIndex : -1;
        result->startSource =
            start != nullptr ? (start->source.empty() ? std::string("startpos") : start->source) : "startpos";
        result->resetClock = start != nullptr && start->resetClock;
    }
    return records;
}

SelfPlaySummary runSelfPlay(const BatchedEvaluator& evaluator, const SelfPlayConfig& config) {
    if (!config.starts.empty() && config.starts.size() != static_cast<std::size_t>(std::max(0, config.games))) {
        throw std::invalid_argument("SelfPlayConfig.starts size must equal games when starts are provided");
    }
    if (config.writeShards && !config.outputDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(config.outputDir, ec);
        if (ec) {
            throw std::runtime_error("cannot create self-play output directory: " + config.outputDir);
        }
    }

    const auto start = std::chrono::steady_clock::now();
    SelfPlaySummary summary;
    std::mutex summaryMutex;

    const auto playOneGame = [&](int gameIndex, const BatchedEvaluator& gameEvaluator) {
        const std::uint64_t gameSeed =
            config.seed + static_cast<std::uint64_t>(gameIndex) * 0x9E3779B97F4A7C15ULL;
        const std::uint32_t gameId = (static_cast<std::uint32_t>(config.workerId) & 0xFFU) << 24 |
                                     (static_cast<std::uint32_t>(gameIndex) & 0xFFFFFFU);

        SelfPlayGameResult result;
        const StartPosition* start =
            config.starts.empty() ? nullptr : &config.starts[static_cast<std::size_t>(gameIndex)];
        std::vector<ReplayRecord> records = playSelfPlayGame(gameEvaluator, config, gameId, gameSeed, &result, start);

        SelfPlaySummary gameSummary;
        gameSummary.games = 1;
        gameSummary.positions = static_cast<int>(records.size());
        if (result.result > 0) {
            gameSummary.whiteWins = 1;
        } else if (result.result < 0) {
            gameSummary.blackWins = 1;
        } else {
            gameSummary.draws = 1;
        }
        if (result.adjudicated) {
            gameSummary.adjudicated = 1;
        }
        switch (result.reason) {
            case TerminalReason::Checkmate:
                gameSummary.checkmates = 1;
                break;
            case TerminalReason::Stalemate:
                gameSummary.stalemates = 1;
                break;
            case TerminalReason::InsufficientMaterial:
                gameSummary.insufficientMaterial = 1;
                break;
            case TerminalReason::FiftyMoveRule:
                gameSummary.fiftyMoveRule = 1;
                break;
            case TerminalReason::ThreefoldRepetition:
                gameSummary.threefoldRepetition = 1;
                break;
            case TerminalReason::None:
                break;
        }
        {
            std::lock_guard<std::mutex> lock(summaryMutex);
            summary.games += gameSummary.games;
            summary.positions += gameSummary.positions;
            summary.whiteWins += gameSummary.whiteWins;
            summary.blackWins += gameSummary.blackWins;
            summary.draws += gameSummary.draws;
            summary.adjudicated += gameSummary.adjudicated;
            summary.checkmates += gameSummary.checkmates;
            summary.stalemates += gameSummary.stalemates;
            summary.insufficientMaterial += gameSummary.insufficientMaterial;
            summary.fiftyMoveRule += gameSummary.fiftyMoveRule;
            summary.threefoldRepetition += gameSummary.threefoldRepetition;
        }

        if (config.writeShards && !config.outputDir.empty() && !records.empty()) {
            const std::string base = "shard_" + std::to_string(config.generation) + "_" +
                                     std::to_string(config.workerId) + "_" + std::to_string(gameIndex);
            const std::filesystem::path shardPath = std::filesystem::path(config.outputDir) / (base + ".cgr");
            ReplayShardInfo info;
            info.generation = config.generation;
            info.seed = gameSeed;
            info.workerId = static_cast<std::uint32_t>(config.workerId);
            info.gameId = gameId;
            const ReplayShardInfo written = writeReplayShard(shardPath.string(), records, info);
            writeSidecar(shardPath.string() + ".json", base, written, result);
        }
    };

    const int concurrent = std::clamp(config.concurrentGames, 1, 64);
    if (concurrent <= 1 || config.games <= 1) {
        for (int gameIndex = 0; gameIndex < config.games; ++gameIndex) {
            playOneGame(gameIndex, evaluator);
        }
    } else {
        // Multi-game batched self-play: several game threads per worker,
        // leaf batches coalesced into single underlying evaluateBatch calls
        // (capped at the 256-position neural protocol limit).
        const int workerThreads = std::min(concurrent, config.games);
        const int targetBatch = std::min(256, workerThreads * std::max(1, config.batchSize));
        CoalescingEvaluator coalescing(evaluator, targetBatch, 256);
        std::atomic<int> nextGame{0};
        std::exception_ptr firstError;
        std::mutex errorMutex;
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(workerThreads));
        for (int t = 0; t < workerThreads; ++t) {
            threads.emplace_back([&] {
                while (true) {
                    const int gameIndex = nextGame.fetch_add(1);
                    if (gameIndex >= config.games) {
                        break;
                    }
                    try {
                        playOneGame(gameIndex, coalescing);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(errorMutex);
                        if (!firstError) {
                            firstError = std::current_exception();
                        }
                        break;
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        if (firstError) {
            std::rethrow_exception(firstError);
        }
    }

    const auto end = std::chrono::steady_clock::now();
    summary.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    return summary;
}

}  // namespace chessgo
