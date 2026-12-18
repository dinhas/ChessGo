# Architecture decisions

Short records of decisions that shape the project. New decisions are appended;
older ones are superseded rather than edited.

---

## ADR-001 — Use vendored MIT `Disservin/chess-library` as the rules layer

- **Date:** 2026-12-18
- **Status:** Accepted

### Context

The original plan was to write our own bitboard rules engine and validate it
with perft. Writing and debugging a complete legal move generator (pins, en
passant discovered checks, castling rights, promotions, repetition) is
error-prone and would consume weeks that are better spent on search, the
network, self-play throughput and training — the parts that actually determine
engine strength. Rules correctness is table stakes, not a differentiator.

The project's purity goal is about not borrowing chess *strength* (no Stockfish
or Lc0 search/eval/weights, no human games, no external engine data). Using a
small, well-tested open-source rules library for move generation does not leak
any strength into the system.

### Decision

Vendor **Disservin/chess-library v0.9.12** (MIT) at commit
`e6ef6b7a54a38534864f4cdafe8354162cd3e23e` into `third_party/chess-library/`
unmodified (`chess.hpp` + `LICENSE`; hashes in
`third_party/chess-library/VENDORED.md`). Use it only for board state, move
generation, make/unmake, hashing and low-level rule queries.

All of the following remain **our own code**:

- FEN validation and the rules wrapper (`cpp/src/game.cpp`): exact en-passant
  FEN/hash semantics (`Board::makeMove<true>`), terminal-status priority
  (checkmate/stalemate → fifty-move → insufficient material → threefold),
  move history, strict UCI move parsing/formatting.
- PUCT MCTS, evaluators, UCI engine, self-play, batching, network, training,
  replay, evaluation tooling.

Purity boundary: the vendored library provides rules only; no third-party
search or evaluation code, code-derived training targets, weights, opening
books, tablebases or human games are allowed. The library is isolated behind
`chessgo` headers/wrapper so it could be replaced without touching search or
training code.

### Consequences

- Phase 1 rules validation is strong: standard perft (startpos d6, Kiwipete d5,
  positions 3–6), 14 edge-case perft positions, make/unmake invariants, 10,000
  random legal games and unit tests all pass, while leaving more time for the
  parts that determine strength.
- The wrapper must be careful about library semantics: default make-move does
  not always record the en-passant square / hash exactly, so our wrapper uses
  `makeMove<true>` (EXACT); `isRepetition()` (default count 2, placement
  verified) is the threefold check; `isHalfMoveDraw()` and
  `isInsufficientMaterial()` cover the remaining draw rules.
- A dependency exists, mitigated by vendoring the single header and pinning its
  hash. Updating it is a deliberate, tested change.

---

## ADR-002 — Cloud-only builds in Phase 1 (Compiler Explorer + GitHub Actions)

- **Date:** 2026-12-18
- **Status:** Accepted
- **Supersedes:** the earlier open question about installing MSYS2/MinGW-w64 or
  using WSL2 on the school laptop.

### Context

The development laptop is a low-powered Windows machine (Pentium Silver N5030,
3.8 GB RAM, ~36 GB free disk). There is no local C++ toolchain installed, and
installing one was not desired. A WSL distro (`dinhas`) exists but is not to be
used for local compiling unless the choice changes. Kaggle notebooks are for
GPU work and stateless; GitHub Actions gives free Linux + Windows CPU runners
for the real build matrix.

### Decision

1. **Ad-hoc compile/test iteration:** use the Compiler Explorer compile+execute
   API (compiler `g152`, GCC 15.2, and `clang1910` for a second opinion) through
   `tools/ce_runner.py`.
   - `ce_runner.py` bundles local project includes into a single translation
     unit (`cpp/tests/test_main.cpp` is the unity test entry; it includes the
     core `.cpp` files and all test files).
   - It supports `--extra-source` and `--stdin-file`/`--stdin-text`, so the real
     `cpp/src/uci_main.cpp` + core sources can be compiled and driven with a
     UCI command script on Compiler Explorer.
   - I/O to the public service is kept modest: use `--quick` for fast loops and
     run the heavy perft/stress filter separately.
2. **Authoritative CI:** `.github/workflows/ci.yml` runs on every push/PR:
   - Linux GCC Release with `-DCHESSGO_WERROR=ON`, full tests + UCI smoke via
     CTest.
   - Linux GCC Debug with ASan+UBSan (`-fno-sanitize-recover=all`), quick tests
     + UCI smoke.
   - Windows MSVC Release, full tests + UCI smoke.
   CMake builds `chessgo-uci` and `chessgo_core` from separate translation units,
   so CI also catches missing includes that a unity build might hide.
3. We do **not** install a local compiler; WSL `dinhas` is not used for
   compiling. Revisit only if the user changes this choice.

### Consequences

- The Java-based Compiler Explorer round trip (~2–16 s per run) is slower than
  a local build, so small focused compiles and cached bundles matter.
- Public Compiler Explorer has rate/execution limits; it is a development
  convenience, not a dependency of the project.
- CI is live at <https://github.com/dinhas/ChessGo>. The first run built cleanly
  on Linux GCC, Linux ASan/UBSan and Windows MSVC and passed all C++ tests; it
  caught one bug in the Python UCI smoke test (it matched `id name` against
  transcript lines carrying a `"<< "` prefix), fixed in `7e273c5`, after which
  all three jobs passed.

---

## ADR-003 — Phase 1 UCI shell uses a placeholder material evaluator

- **Date:** 2026-12-19
- **Status:** Accepted (temporary)

### Context

MCTS and the UCI protocol need something that returns priors and values before
the neural network exists. Mixing a hand-crafted evaluation into training data
would violate the "learn only from self-play" rule.

### Decision

Ship `UniformEvaluator` (tests/baselines) and `MaterialEvaluator` (material-only
value `tanh(cp/400)` + capture/promotion-biased priors) behind the `Evaluator`
interface for Phase 1 only. `MaterialEvaluator` is clearly labelled **not for
training data**, and Phase 2 replaces it with the batched neural evaluator.

### Consequences

- The UCI binary can play legal, semi-sensible moves (finds mate-in-one, takes
  material) and the protocol can be smoke-tested end to end.
- No training data path may reference `MaterialEvaluator`; Phase 2 adds the
  neural evaluator and self-play pipeline with its own source files.

---

## ADR-004 — C++-authoritative 56-plane encoding and fixed-size replay shards (v1)

- **Date:** 2026-12-19
- **Status:** Accepted

### Context

Self-play (C++), replay storage (C++ writer, Python reader) and training
(Python) must agree exactly on what a position, a move and a sparse policy
target are. Re-encoding positions independently on both sides would create a
silent train/search mismatch. Self-play positions are numerous and written from
short-lived Kaggle sessions, so the replay format needs to be compact, verifiable
and quick to restore from a Hugging Face repo.

### Decision

1. **C++ is authoritative for encoding.** `cpp/src/encoding.cpp` produces the
   56×64-bit (448-byte) plane tensor and the 16-bit policy index; Python only
   unpacks the bytes and decodes indices. The layout is documented in
   [`docs/encoding.md`](encoding.md): side-to-move orientation with a rank-only
   flip for Black (`actual ^ 56`), 4 history plies × 12 piece planes (current
   player's pieces first), castling rights, en-passant square, halfmove-clock
   `>= 50`, twofold repetition and one zero padding plane.
2. **Canonical policy index:** `(promoClass << 12) | (from << 6) | to` over
   oriented squares, castling encoded as the king's destination (`g`/`c`),
   promotion classes queen/rook/bishop/knight = `1..4`, valid range
   `0..20479`, `0xFFFF` as the sparse-slot sentinel.
3. **Sparse root targets:** after each self-play search, root visit counts
   (falling back to priors if there were no visits) are normalised over the
   top 32 legal moves, quantised to `u16` on a 0..65535 scale and padded with
   `0xFFFF`/`0`. Quantised targets are renormalised again at training time.
4. **Replay v1:** one shard per game, 64-byte header (`CGR1`, version 1,
   header/record sizes, generation/worker/game/seed, payload CRC32) plus
   592-byte records (448 plane bytes, 32 indices, 32 probabilities, int8
   side-to-move outcome, ply, flags for Black-to-move/adjudicated, game ID,
   generation, per-record CRC32), and a JSON sidecar with the game outcome and
   reason. Full layout in [`docs/replay.md`](replay.md). Shards and
   checkpoints are written atomically (temporary file + rename).
5. **Deterministic outcomes:** checkmate produces `±1`; all other terminal
   reasons and the `max_plies` adjudication cap are training draws (`0`), with
   adjudication flagged in the record. Self-play uses no resignation and no
   material-value shaping.

### Consequences

- A single implementation defines bit order and move indices, eliminating
  C++/Python drift; cross-language tests (`test_neural_protocol_smoke.py`,
  `python-cpu` CI) verify the boundary with the real binaries.
- Fixed-size records make restore validation trivial (exact size + CRC32 per
  record and per shard) and allow batch decoding straight into NumPy.
- Top-32 truncation and `u16` quantisation lose a little target mass from
  low-visit moves, acceptable for training; raising to 64 or switching to
  fp16 probabilities is a versioned format change if measurements justify it.
- 592 bytes/position is simple and fast; if replay storage becomes the
  bottleneck, planes can be compressed (e.g. 12-bit piece placement) in a v2
  format without changing the encoding or policy index.

---

## ADR-005 — Hybrid CPU MCTS + batched GPU inference over a local TCP protocol; Mini network and trainer recipe

- **Date:** 2026-12-19
- **Status:** Accepted

### Context

Phase 2 must demonstrate the full AlphaZero loop on a laptop + free Kaggle
2×T4 with minimal risk, while keeping the design extensible to Phase 3
campaigns. The expensive operations split naturally: C++ runs rules, MCTS,
virtual-loss batching and replay writing; PyTorch owns the network, batched
inference and training. The search needs better-than-random priors/values from
the very first generation, and stateless sessions need deterministic resume.

### Decision

1. **Batched search on CPU, neural evaluation on GPU.** `MCTS` keeps its Phase 1
   synchronous path and adds `searchBatched(simulations, batchSize)` using
   virtual loss, leaf deduplication and one `BatchedEvaluator::evaluateBatch()`
   call per batch. Self-play uses one game per worker process with root
   Dirichlet noise and temperature sampling for the first `temperature_plies`,
   then best move; root statistics become the top-32 policy target.
2. **Local TCP bridge (`CGN1` v1).** C++ `NeuralClient`/`NeuralEvaluator` and
   the Python `InferenceServer` exchange whole batches in a length-prefixed
   little-endian frame (448-byte positions + legal index lists in, value +
   legal-move probabilities out). The request carries a `model_id`; the server
   keeps a registry so self-play uses `MODEL_LATEST=0` and matches can evaluate
   `MODEL_CHAMPION=2` on the same server. The server has one inference thread
   that coalesces requests from multiple workers up to `max_forward_batch`
   positions (`coalesce_ms` window), runs under `inference_mode` with optional
   CUDA float16 autocast, and reloads checkpoints per generation. The C++ client
   connects lazily, uses socket timeouts, and retries a request once on a
   transport error. Full spec: [`docs/inference-protocol.md`](inference-protocol.md).
3. **Mini network.** Input `(B, 56, 8, 8)`; stem conv 3×3 + 4 pre-activation
   residual blocks (64 channels, GroupNorm, ReLU; GroupNorm is identical in
   train/eval and batch size 1) + trunk norm/ReLU; policy head with 1×1 from/to
   embeddings (16 dims) whose inner product gives 4096 from-to logits scaled by
   `embedding^-0.5`, plus 4 global promotion biases initialised to zero; value
   head (1×1 conv to 16 channels, FC 64, FC 3 WDL logits initialised to zero)
   interpreted as `Q = P(win) - P(loss)`. Only legal actions are gathered and
   softmaxed at inference; training computes a support-softmax cross-entropy
   over the top-32 target slots so padding never contributes.
4. **Trainer.** SGD with Nesterov momentum (`0.9`), weight decay applied via a
   separate param group to parameters with `ndim >= 2` only (biases, norms and
   the promotion biases use `weight_decay=0`), linear warmup
   followed by cosine decay to `lr_min` as a pure function of the global
   optimizer step. Total loss = policy CE + value 3-way CE (class = value + 1),
   gradients clipped by global norm, AMP via `GradScaler` on CUDA. Checkpoints
   are atomic `.pt` files containing model/optimizer/scaler state, `global_step`,
   generation, Python/NumPy/Torch/CUDA RNG states, metrics history and the model
   and train configs; resume restores all of them, making sessions
   deterministic and stateless.
5. **Phase 2 boundaries.** Self-play workers run one game each; generation
   phases run sequentially (self-play on GPU1, training on GPU0 for the 2×T4
   config); no neural UCI evaluator, no resignation, no multi-game batched
   self-play, no Base/Main scaling yet. `UniformEvaluator`/`MaterialEvaluator`
   and `chessgo-match` baseline players (`uniform`, `material`) remain
   development/evaluation baselines and are never used as training data.

### Consequences

- The GPU is used where it matters for this scale (batched forward passes and
  training) and the CPU handles search/rules; a 4-core Kaggle box can run
  several self-play worker processes sharing one GPU-resident model.
- `model_id` plus hot checkpoint registration enables evaluation against the
  previous champion without extra server processes or client restarts.
- Loopback TCP adds framing/serialization overhead per batch; with batch sizes
  of 8–16 positions per worker and coalescing across workers it is small
  compared to MCTS and should be measured in the first smoke run. If profiling
  shows the bridge is a bottleneck, Phase 3 can increase per-worker batch sizes
  or move to multi-game leaf batching inside one process behind the same
  evaluator interface.
- The Mini recipe is deliberately conservative and small enough to iterate in
  hours on T4s; Phase 3 can scale width/blocks and visits/config without
  changing the encoding, replay format or protocol.
- Support-softmax CE over sparse targets means distillation loss on non-target
  moves is ignored (standard AlphaZero practice); the target's support must be
  non-empty, which the replay writer guarantees.

---

## ADR-006 — Stateless Kaggle sessions with manifest-committed HF state, promotion gate and time-budget guard

- **Date:** 2026-12-19
- **Status:** Accepted

### Context

Kaggle kernels are ephemeral (9 h hard cap, 20 h/week on 2×T4) and local disk
does not persist between sessions. Training must survive session death and
resume with identical optimizer/RNG state, while using a private Hugging Face
Hub repo (20 h/week quota is the scarce resource, not wall-clock on a single
laptop). Evaluation must fit inside the same limited budget without ever
corrupting training data, and state writes must not be clobbered if two
sessions overlap.

### Decision

1. **Single state store abstraction.** `StateStore` (local directory or
   `HFStateStore` via `huggingface_hub`, private dataset repo by default) holds
   `state/latest/manifest.json`, checkpoints, replay shards + sidecars, eval
   JSON/JSONL, run logs and session reports. The manifest
   (`chessgo-state-v1`) is the sole source of truth and records generation,
   global step, session number, run ID, config hash, checkpoint and champion
   pointers, replay shard entries and latest train/eval metrics.
2. **Publish order and compare-and-swap.** Before publishing a manifest, all
   newly referenced checkpoints, replay shards, sidecars and run logs are
   uploaded. `publish_manifest()` reads the remote manifest and refuses to
   overwrite a newer generation or a generation published by a different run.
   Sessions publish periodically (by generation count or minutes) and at the
   end; a crash loses at most the unpublished tail since the last publish.
3. **Restore + verification.** On start, the orchestrator downloads the
   manifest, checkpoint and listed shards, checks manifest/checkpoint
   generation, model config, shard record count and CRC32, and restores the
   trainer (including optimizer, scaler, `global_step` and RNG states). At the
   end, it re-reads the remote manifest, re-downloads and runs the checkpoint
   on CPU checking for finite outputs, and verifies the champion and latest
   shard exist remotely; the report records `verifiedRestore`.
4. **Replay window.** The in-memory replay buffer is bounded by
   `state.max_replay_positions`; adding new shards evicts the oldest shards
   from the buffer and from subsequent manifests. Remote files are not
   deleted, so the window shrinks restore/download cost without destructive
   cleanup.
5. **Evaluation and promotion are separate from training.** Matches run
   `chessgo-match` with colour-swapped pairs sharing random opening plies and
   MCTS best-move play (no root noise). The candidate (`latest`, model 0) is
   scored against random and against the current champion (model 2); it is
   promoted only when it plays at least `eval.promote_min_games` games and
   scores at least `eval.promote_score` against the champion. Eval results
   never enter replay or training targets. `eval.every_generations` schedules
   periodic evaluation, with a final-eval fallback when the session stops on a
   generation that has not been evaluated; eval failures/timeouts are logged
   and skipped and each match is bounded by the remaining budget.
6. **Time-budget guard.** The session stops launching work at
   `max_minutes * 60 - finalize_reserve_seconds` so final eval/publish/restore
   verification finish well inside the 9 h Kaggle cap; training checks the
   deadline between steps. `configs/mini_smoke.yaml` provides a CPU/local
   two-generation loop and `configs/kaggle_smoke.yaml` the 2×T4 session
   (110 min + 120 s reserve, publish every 2 generations or 15 min, eval every
   2 generations).
7. **Secrets handling.** The HF token is read from environment variables or
   Kaggle Secrets at runtime and passed only to `huggingface_hub`; it is never
   written to configs, manifests, reports or logs, and runtime state
   directories and checkpoints are gitignored.

### Consequences

- Sessions are disposable: any fresh Kaggle kernel can restore, continue and
  publish as long as the manifest is intact. Never run two sessions against
  the same HF repo concurrently.
- Uploaded-but-unreferenced shards/checkpoints can accumulate after crashes or
  replay eviction; harmless for correctness and bounded by session quotas, they
  can be garbage-collected from the manifest as a later maintenance script.
- The promotion gate is intentionally simple and may be noisy with 16–20
  games; it is a Phase 2 safety gate, and Phase 3 campaigns should use larger
  match blocks and/or sequential probability ratio checks before treating
  champion labels as precise strength estimates.
- If a restored session runs no new generation and triggers no final eval, no
  new manifest is published; restore verification still runs and the last
  published state stays authoritative.
