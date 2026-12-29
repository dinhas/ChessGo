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

## ADR-004 - C++-authoritative 56-plane encoding and fixed-size replay shards (v1)

- **Date:** 2026-12-19
- **Status:** Superseded by ADR-007 for the replay record format (v2); the
  encoding, policy-index and top-32 target decisions remain in force.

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

## ADR-005 - Hybrid CPU MCTS + batched GPU inference over a local TCP protocol; Mini network and trainer recipe

- **Date:** 2026-12-19
- **Status:** Accepted (trainer policy-loss targets, policy metrics and dynamic
  step/sampling details superseded by ADR-007)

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
   softmaxed at inference; training computes policy cross-entropy over the full
   legal-move set stored in replay v2 (target probability 0 on legal non-target
   moves; see ADR-007).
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
   (Promotion criterion, visit budgets and eval-retry semantics superseded
   by ADR-008.)
6. **Time-budget guard.** The session stops launching work at
   `max_minutes * 60 - finalize_reserve_seconds` so final eval/publish/restore
   verification finish well inside the 9 h Kaggle cap; training checks the
   deadline between steps. `configs/mini_smoke.yaml` provides a CPU/local
   two-generation loop and `configs/kaggle_smoke.yaml` the 2×T4 session
   (110 min + 300 s reserve, publish every 2 generations or 15 min; eval
   cadence/visits per ADR-008).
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
  champion labels as precise strength estimates. (Superseded by ADR-008,
  which implements the SPRT/CI gate.)
- If a restored session runs no new generation and triggers no final eval, no
  new manifest is published; restore verification still runs and the last
  published state stays authoritative.

---

## ADR-007 - Replay v2 legal-move sets, full-legal policy loss, recency sampling and dynamic steps

- **Date:** 2026-12-19
- **Status:** Accepted (supersedes the replay record format in ADR-004)

### Context

Training against the sparse top-32 policy target alone meant the softmax and
its cross-entropy only covered the target support. That relative mass
truncation leaks gradient mass onto non-target moves but never penalises the
model's probability on legal moves outside the support, and the top-1 /
confidence / entropy diagnostics were measured on a shrinking subset rather
than the real legal action set. Move legality must stay C++-authoritative, so
the full legal list has to travel with each replay record. Separately, uniform
sampling over the whole window under-uses recent generations, a fixed
`train_steps_per_generation` ignores how much new data a generation produced,
and adjudicated ply-cap draws were entering the value loss identically to real
draws.

### Decision

1. **Replay v2 (clean break, no v1 reader compatibility).** Header version `2`,
   recordSize `1108`, payload CRC32 over the same record bytes. Bytes `0..587`
   are unchanged from v1. Record bytes `588..589` add `legalMoveCount`
   (`u16`, `0..256`), `590..591` reserved zero, `592..1103`
   `legalMoveIndex[256]` (`u16`: first `legalMoveCount` canonical indices,
   remaining slots `0xFFFF`), and `1104..1107` store the record CRC32 over bytes
   `0..1103`. Both Python and C++ validate count/length bounds, canonical
   active indices (`<= 20479`, non-`0xFFFF`), inactive padding, uniqueness and
   reserved zero on write and read. Full layout in
   [`docs/replay.md`](replay.md).
2. **Legal indices come from C++ self-play.** `makeLegalMoveIndices()` maps
   MCTS root visits to sorted unique canonical indices (rejecting duplicates
   and more than 256 entries); `chessgo-selfplay` stores this list alongside
   `makePolicyTarget()`. Python never derives move legality.
3. **Policy cross-entropy and metrics over the full legal set.** The trainer
   gathers action logits for every active legal index, masks inactive slots
   (`-inf` logits), computes log-softmax over all legal moves, maps the
   renormalised sparse target probabilities onto their matching legal slots in
   the full legal set (all other legal moves target probability `0`), and
   computes policy CE over all legal moves. Top-1 accuracy compares argmax
   action logits against the target distribution; confidence and entropy are
   measured over the model's softmax over the full legal set.
4. **Dynamic training steps.** Per-generation optimizer steps are
   `round(replay_ratio * new_positions / effective_batch_size)` where
   `effective_batch_size = batch_size * gradient_accumulation_steps`, clamped
   to at least `min_train_steps_per_generation` (and `0` when no new positions
   were added).
   `train.replay_ratio` (default `3.0`) and
   `train.min_train_steps_per_generation` (default `1`) replace
   `train_steps_per_generation`; logs, reports (`throughput.training`,
   `newPositions`, `presentationsPerNewPosition`), configs and tests carry the
   dynamic fields.
5. **Recency-mixture sampling with metadata.** `ReplayBuffer` splits the window
   into the newest `train.recent_generations` generations (`recent` pool) and
   all older shards (`older` pool), and each batch draws roughly
   `train.recent_fraction` (default `0.6`) from recent and the rest uniformly
   from older, shifting any pool deficit to spare capacity in the other pool
   and sampling without replacement when the batch fits in the buffer.
   `sample_batch()` also returns `flags`, `generation`, `game_id` and `ply`
   metadata for every row.
6. **Adjudicated value-loss handling.** Records with `flags & 2` are weighted
   by `train.adjudicated_value_weight` in `[0, 1]` (default `0.0`, excluding
   them from the value loss while keeping them in the policy loss); the
   weighting is applied to value loss and value accuracy.

### Consequences

- Replay v1 shards are not readable; existing v1 shards must be discarded and
  regenerated (acceptable for pre-campaign smoke data).
- Records grow from 592 to 1108 bytes (~1.9x) to carry the full legal list up
  to 256 moves; realistically most positions store ~20-40 active entries, but
  fixed-size layout keeps indexing O(1) and CRC checking trivial. The viewer,
  tests, docs and Python writer/reader all use v2.
- The policy gradient now includes negative signal on legal non-target moves,
  and confidence/entropy/top-1 metrics reflect the real legal action set;
  numbers are not directly comparable to the old support-only metrics.
- `replay_ratio` ties training work to new self-play volume rather than wall
  clock or a constant; very small generations still take at least one step
  (unless zero positions were added). Recency mixing keeps recent data
  influential while retaining uniform coverage of older replay.

---

## ADR-008 - Credible promotion gate, search batching/FPU, run-safety and tuning options

- **Date:** 2026-12-19
- **Status:** Accepted (supersedes the promotion-gate, publishing-default and
  time-guard details in ADR-006 and the search/trainer notes in ADR-005 where
  they conflict)

### Context

The council review found that a 20-game
point-estimate promotion gate at half the self-play visit budget could not
distinguish 55% from 50% (95% CI ≈ ±0.22), that `_last_eval_generation` was
set before skip/failure checks so finalization never retried a failed eval,
that intra-game batching at 16 leaves with one game per worker starved GPU
batches, that batched MCTS could expand/back up a leaf twice in a pass, and
several run-safety holes: checkpoint resume ignored the train config,
AMP-overflow skips advanced the LR schedule, `publish_only_at_end: true`
defeated crash safety in the Kaggle config, self-play timeouts could overrun
the finalize reserve, zero-step generations still registered checkpoints,
unvisited MCTS children had neutral Q (no FPU), and the optimizer/scaling
knobs (AdamW, gradient accumulation, decay horizon, architecture presets,
init, plane-55 clock/repetition signal) were missing or misleading.

### Decision

1. **Promotion gate (`match_runner.promotion_decision`).**
   `eval.promote_method` selects `sprt` (default in `kaggle_smoke.yaml`):
   a Wald SPRT on the trinomial W/D/L outcome, H0 score 0.5 vs H1
   `promote_score`, with the draw rate held fixed at its observed value so
   draws contribute 0 to the log-likelihood ratio; promotion requires
   LLR >= log((1-beta)/alpha) *and* `promote_min_games` (100 in the Kaggle
   config, with a 200-game block — distinguishing 55% from 50% at
   alpha=beta=0.05 needs hundreds of games), LLR <= log(beta/(1-alpha))
   rejects, otherwise the block ends inconclusive and nobody promotes.
   `ci` instead requires the point score plus a 95% CI clearing 0.5, using
   colour-swapped paired-game CIs when pair scores are available.
   Champion matches run at `eval.visits` aligned with `selfplay.visits`;
   `eval.screening_visits` (0 = `eval.visits`) is a cheaper budget reserved
   for the vs-random block, which never promotes. Config validation requires
   `games_vs_champion >= promote_min_games` (when > 0), alpha+beta < 1, and a
   valid `(0.5, 1)` SPRT `promote_score`; `sprt_alpha`/`sprt_beta` aliases
   canonicalise to `promote_alpha`/`promote_beta`. The full decision dict is
   stored in the eval entry (`promotion`) and therefore in manifests/reports.
2. **Eval retry.** `_last_eval_generation` is set only after every requested
   eval block completes; attempts record `completed|partial|failed|skipped` in
   `_eval_status` (surfaced in the report; `skipped` when the time guard fires,
   `failed` on a match error, `partial` when only some blocks completed), and
   `_finalize` retries any generation whose eval did not fully complete,
   subject to the time guard.
3. **Search.** Configurable FPU (`fpu_reduction` default 0.15:
   unvisited Q = parentQ - reduction clamped to [-1, 1]; `fpu_value` absolute
   Q when reduction is 0) threaded through self-play, matches and the
   Python bridges/CLIs. Batched MCTS deduplicates leaves via a node->request
   map, expands each node at most once (`expandNode` terminal/expanded
   guards), backs up each distinct leaf at most once per pass (duplicate
   paths only release virtual loss), and `searchBatched` loops on actual
   backed-up visits. Multi-game self-play: `SelfPlayConfig.concurrentGames`
   game threads per worker share a coalescing evaluator wrapper whose
   dispatcher merges their leaf batches into single underlying
   `evaluateBatch` calls (<= 256); intra-game `batch_size` defaults drop to
   4 (Kaggle) / 2 (mini). Shipped Kaggle config: 4 workers x 8 games,
   4 concurrent per worker.
4. **Run safety.** Checkpoint resume strictly validates model config plus
   the optimizer-relevant train config (`OPTIMIZER_CONFIG_FIELDS`: LR
   schedule/momentum/nesterov/weight-decay/optimizer/Adam betas/grad-clip/
   accumulation) and reapplies those hyperparameters after
   `optimizer.load_state_dict`; sampling fields (batch size, replay ratio,
   recency) may be retuned between sessions. Checkpoints, manifests and
   reports record `CODE_VERSION` (plus torch version in checkpoints).
   AMP overflow (non-finite loss/gradients or a GradScaler skip) does not
   advance `global_step`, the LR schedule or history; it increments
   `amp_skipped_steps` (checkpointed, per-generation and total in reports)
   and `train_steps` retries with fresh batches under a bounded attempt cap.
   `train_steps` returns successful steps only. `kaggle_smoke.yaml` defaults
   to `publish_only_at_end: false` (periodic crash-safe publishing);
   self-play timeouts are capped to the remaining soft-deadline time with a
   5 s minimum-phase guard that skips phases gracefully; a generation with
   zero successful training steps registers no checkpoint and keeps the
   previous `MODEL_LATEST`. Reports/logs add draw/outcome-reason mix, game
   length, adjudicated fraction/games, replay generation range and
   adjudicated fraction, and eval status by generation.
5. **Tuning/scaling.** `train.optimizer` offers `sgd` (default; comments now
   state PyTorch SGD weight decay is coupled L2, not decoupled) or `adamw`
   (decoupled, with `adam_beta1/2/eps`; use a far lower `lr_max`), plus
   `gradient_accumulation_steps`. Kaggle `decay_steps` drops 200000 -> 20000
   to match realistic campaign step counts (it is denominated in successful
   optimizer steps). Unweighted policy/value losses, weighted terms and the
   weights used are logged, plus `policy_mass_outside_target`. The model
   gains He/Kaiming init, a small-gain (LayerScale-style) second convolution
   per residual block, non-zero init on both policy projections, an optional
   squeeze-excite block (`model.use_se`, default off), and tested
   `mini/base/main` presets (`model_config_for_size`, same configurable
   fields so strict checkpoint loading is unchanged). Plane 55 is reused as
   a halfmove-clock thermometer (bits 0..62, popcount = ceil(63*clock/100))
   plus a threefold bit (bit 63), keeping the 56-plane/448-byte format;
   pre-change shards have a stale zero plane 55 and should be regenerated.
   `gather_action_logits` maps invalid/padding indices (incl. promo class 7)
   to a dummy slot with no promotion bias instead of the knight slot.
   Replay sampling uses an explicit local NumPy `Generator`
   (`make_rng`/`seed_everything` return value) rather than the global RNG.

### Consequences / deferred

- Promotion in a short smoke session will usually (correctly) not happen
  under SPRT; the mini config uses the CI gate so the smoke loop can still
  demonstrate a sweep promotion.
- Duplicate-leaf dedupe changes `simulateBatch(batch)` visit accounting
  (a pass can now back up fewer visits than requested leaves);
  `searchBatched` compensates by looping to the requested additional
  visits, and the forced-move test documents the new counts.
- Deferred with reasons: EMA/SWA champion weights (needs a campaign-scale
  A/B to pick a decay horizon; wiring an unvalidated EMA into promotion
  would be a half-measure), BatchNorm-vs-GroupNorm and wider/value-head
  capacity experiments (need GPU throughput/strength measurements, not
  available pre-campaign), 8-ply history (changes plane count/replay and
  protocol sizes; PLAN already schedules it as an ablation), in-match
  sequential SPRT early stopping (the fixed-block SPRT statistic is valid,
  just without early-stop savings), memory-mapped replay (per-game shards
  are bounded by the ply cap, so the window cap is the operative bound
  until shards grow), overlapping self-play/training phases, and
  temperature-schedule tuning beyond the Kaggle `temperature_plies` 12 -> 20
  step. WDL calibration/temperature tuning likewise awaits real data.

---

## ADR-009 — v1 pivots to supervised-learning-first training (optional self-play RL fine-tuning)

- **Date:** 2026-12-19
- **Status:** Accepted
- **Supersedes in scope:** the self-play-only training and purity constraints
  in ADR-001/ADR-003/ADR-005/ADR-006/ADR-007 and PLAN sections 1–2/10. All
  technical decisions (rules library, encoding, replay v2, model/trainer,
  inference bridge, state/promotion mechanics) remain in force.

### Context

The original plan required a pure-from-scratch, self-play-only AlphaZero-style
loop. That makes training data generation depend on CPU-side MCTS self-play and
GPU inference, so progress is sensitive to scarce or queued Kaggle GPU windows,
and no checkpoint exists until self-play produces usable games. The user's
priority for v1 is to ship a complete working neural chess engine quickly;
further strength/RL research is optional later. Supervised training on public
chess data and/or engine labels is much cheaper per training position
(forward/backward passes over reusable fixed data instead of generating every
target with self-play MCTS) and provides a strong cold start. The existing
Phase 2 pipeline (C++ 56-plane encoding, replay v2, Mini/Base model, trainer,
checkpoints, evaluation matches, inference server and state store) is largely
reusable for both SL and RL.

### Decision

1. **v1 goal:** ship a complete, playable neural chess engine (SL-trained
   policy/value model, evaluation, checkpoints, neural UCI, docs, tests/CI)
   before pursuing large-scale RL. The v1 quality gate is modest: legal sensible
   play and clear wins over random and material placeholders in fixed-visit
   matches; it is not a top-engine claim.
2. **SL first, RL optional afterward:** training starts with supervised policy
   CE and 3-way WDL value CE on prepared data. Self-play RL fine-tuning on the
   same architecture/checkpoint is a post-v1/optional stage. If RL does not
   improve on the frozen SL checkpoint, v1 ships the SL model.
3. **Allowed training data:** public human games (e.g. Lichess database),
   engine-generated labels from a frozen external engine binary (e.g. Stockfish,
   invoked as a separate process), and our own self-play. Record
   source/version/license, deduplicate/filter, and split by game into
   train/validation/test. Keep evaluation matches and SL labeling jobs isolated.
   No third-party neural network weights and no third-party engine code are
   vendored, linked or copied into our engine; the pinned MIT rules library
   remains the only third-party chess code.
4. **Engineering invariants retained:** C++ stays authoritative for 56-plane
   encoding, legal-move lists and canonical policy indices; Python never derives
   legality. SL data is emitted as replay v2-compatible shards (planned C++
   `chessgo-slimport`), reusing `ReplayBuffer`, `Trainer`, checkpoints, metrics
   and evaluation. SL policy targets use the existing sparse policy-target
   layout (e.g. one-hot played/best move or top-k) and value targets use WDL
   from the side-to-move perspective. A planned
   `python/scripts/train_sl.py` handles epochs/validation/checkpointing/HF
   publishing while sharing model and trainer code.
5. **Warm-start RL:** loading the SL weights into a fresh RL init checkpoint
   resets optimizer, AMP scaler, global step and LR schedule (and uses a lower
   LR); self-play then continues with the existing loop. A frozen SL checkpoint
   acts as baseline/champion for promotion decisions.
6. **Playable output:** v1 wires neural evaluation into `chessgo-uci` (via the
   existing CGN1 inference server and a launcher script, or an equivalent
   exported-model path) and ships a checkpoint plus reproducible commands.
   ONNX/TorchScript/INT8 export is post-v1.
7. **Retained advanced track:** the pure self-play/AlphaZero loop, RL scaling,
   attention models and rented-GPU campaigns remain available as optional later
   work; they no longer block v1.

### Consequences

- New v1 implementation work: C++ SL importer and tests, SL trainer
  script/config, SL dataset provenance/splits, neural UCI launcher/wiring, and
  v1 docs/release checklist.
- `PLAN.md` and `README.md` describe the SL-first v1 plan and mark the earlier
  purity/self-play-only statements as superseded for scope; earlier ADR
  technical content stays in force.
- External data introduces provenance, license, quality and leakage risks;
  controlled by source metadata, game-level splits and validation/eval isolation.
- The pipeline can produce a playable v1 even without RL compute; optional RL
  is evaluated strictly against a frozen SL baseline.

## ADR-010 — Local web UI over UCI, with C++-authoritative extension queries (2026-12-20)

### Context

Chessgo is playable only through third-party UCI GUIs or the terminal. We want
a first-party local UI to play the trained bot and watch checkpoint-vs-
checkpoint games, with legal-move hints — without weakening the standing rule
that C++ owns legality/encoding and Python never derives legal moves
(ADR-007/009, PLAN §5.9), and without rewriting the engine in another language.

### Decision

1. **Web UI, local process.** React + Vite + TypeScript frontend
   (`ui/frontend/`, board via MIT-licensed `react-chessboard`; the GPL-3.0
   lichess `chessground` was rejected on license grounds) served by a small
   Python FastAPI backend (`python/chessgo/ui_server.py`, launcher
   `python/scripts/play_ui.py`; UI-only deps isolated in
   `python/requirements-ui.txt`).
2. **UCI is the only engine interface.** The backend spawns real
   `chessgo-uci --evaluator neural` subprocesses (one per colour in
   bot-vs-bot; checkpoint → `model_id` on the existing multi-model CGN1
   `InferenceServer`). No search, encoding or legality moves into Python/JS.
3. **Three non-standard UCI extension queries** in `chessgo-uci`:
   `legalmoves`, `fen`, `status` — replies generated from the engine's own
   `Game` (legal move list, exact FEN, terminal classification, plus a
   side-to-move-in-check flag). GUIs use them for hint dots, board position
   and game-end banners. Unknown commands remain ignored per UCI convention,
   so stock GUIs are unaffected.
4. **Browser chess.js is display-only** (SAN move list, captured pieces). It
   never validates a move or ends a game; every played move is re-synced
   through C++ (`position … moves …`) and illegal lines are rejected by the
   engine's `info string error` path.
5. **Batch matches stay headless** via the existing `chessgo-match` +
   `match_runner.py` (aggregate score/CI/Elo). Recording move lists in match
   details for UI replay is deferred until the match binary emits them.

### Consequences

- Playing/watching needs a current `chessgo-uci` build (extension queries)
  and, for trained play, a checkpoint; the material placeholder remains the
  labelled fallback. Older binaries fail loudly (timeout → "rebuild" hint).
- The UI is a pure consumer: encoding, replay v2 and the CGN1 protocol are
  untouched, and `play_uci.py` remains the terminal/GUI launch path.
- One active game per backend process (local single-user tool); concurrency
  beyond that is out of scope until needed.

---

## ADR-011 — No-history 20-plane featureset; replay v3 (clean break)

- **Date:** 2026-12-21
- **Status:** Accepted
- **Supersedes:** the 56-plane layout, 4-ply history planes and replay v2
  record size in ADR-004/ADR-007 and `docs/encoding.md`/`docs/replay.md`.
  Encoding orientation, policy indices and all other technical decisions
  remain in force. Data-side context: the Stockfish-labelled position dataset
  (≥7M positions, replaces human-game SL labels per ADR-009's allowance for
  engine-labelled data; layout/provenance in `DATASET.md`).

### Context

The v1 SL dataset is switching from human PGN games to Stockfish-labelled
positions (FEN + best move + evaluation, no preceding moves). The 56-plane
encoding fed 4 history snapshots (planes `0..47`); position datasets have no
history, so training would see those planes permanently zero while UCI/MCTS/
self-play inference feeds real history — a train/play mismatch whose dead
first-conv weights receive no gradient and stay near random init. Chess is
Markov in (board, castling, en-passant, halfmove clock, repetition counts):
threefold/2-fold state is already carried by planes 18/19 from the board's
own move history and decided by the rules layer in search, so history
snapshots added little beyond that.

### Decision

1. **20-plane single-position encoding.** Planes `0..5` side-to-move pieces,
   `6..11` opponent pieces, `12..15` castling, `16` en-passant, `17`
   halfmove>=50, `18` twofold, `19` clock thermometer + threefold bit
   (unchanged semantics, renumbered from `48..55`). Packed size 160 bytes.
   `PositionHistory`/`PositionSnapshot` encoder plumbing is removed; MCTS,
   UCI, self-play, match and both SL importer modes encode the current
   board only. Repetition detection is unaffected (it reads the board's
   internal move history, not snapshots).
2. **Replay v3 (clean break).** Version `3`, record size `820` (160 plane
   bytes; fields after the planes shift -288 vs v2), CRC offset `816`.
   V1/v2 shards are rejected, not migrated; SL/self-play shards are
   regenerated. `CGN1` frames carry 160 plane bytes per position.
3. **Checkpoint invalidation by design.** Input shape changes (stem conv
   derives channels from `INPUT_PLANES`/`kInputPlanes`), and `CODE_VERSION`
   bumps to `chessgo-council-3456-v2`, so strict resume rejects 56-plane
   checkpoints rather than silently mis-loading them.

### Consequences

- Smaller shards (820 vs 1108 bytes/record; ~5.7 GB per 7M positions) and
  less dead input compute for Mini/Base models.
- The network can no longer use snapshot differences to spot immediate
  repetition cycles; planes 18/19 plus in-search threefold handling cover
  the rules-relevant part. History-aware play (e.g. preferring not to repeat
  when winning) must come from search/legal outcome modelling, as with
  stateless NNUE evaluators.
- Re-adding history later (e.g. an 8-ply ablation) is again a versioned
  format change across encoding/replay/CGN1/model/tests/docs.

## ADR-012: RL self-play re-added as fresh lean loop on dec27 (2026-12-29)

### Context

v2 removed the RL loop (commit `b871d34`, ADR-009's SL-first stage). The
learning core survived (MCTS, replay v3, trainer warm-start, coalescing
inference, SPRT gate); only generation/orchestration was deleted.

### Decision

1. **Fresh lean RL layer, no restore of the deleted orchestrator.** New
   `chessgo-selfplay` binary (workers with per-thread NeuralClient/MCTS,
   server-side coalescing for GPU batching) plus a minimal session runner
   (`rl_session.py`): generate -> train -> SPRT gate vs champion -> promote
   or discard. Typed start pools/quota sampler/probe are deferred.
2. **Reward/targets (frozen by the user 2026-12-29).** Terminal outcome only
   (+1/-1 mate, 0 other terminals/adjudicated ply-cap, no shaping, no
   discount, no resign); pi = normalized MCTS root visits; root_q = search
   root mean value, blended into the value target at
   `train.q_value_ratio=0.15` (0.85 outcome + 0.15 WDL(root_q)). Generation:
   256 visits default, tau=0.8 decaying x0.93 every 2 plies, Dirichlet
   alpha=0.2/epsilon=0.25.
3. **root_q travels in a sidecar.** The 820-byte replay-v3 record stays
   frozen; `chessgo-selfplay` writes `<shard>.cgr.q` (one little-endian
   float16 per record). Missing sidecar -> NaN root_q -> outcome-only loss
   (exact legacy behaviour).
4. **Base checkpoint dec27.pt (128ch x10)**, warm-started weights-only with
   planes 17-19 stem zero-init (`history_unmask`); RL checkpoints declare
   `inference_zero_planes=[]`. Frozen SL checkpoint remains the initial
   champion/promotion baseline per ADR-009.
5. **Speed without quality loss:** parallelism/batching only (workers,
   concurrent leaf batches coalesced server-side, eval cache, PEXT/native
   builds, FP16/channels_last on T4). Visit budgets and model size are
   quality knobs and are never traded for throughput.

### Consequences

- Self-play data is the only source of real halfmove/repetition history for
  planes 17-19; eval/match games never enter training shards (ADR-009).
- A future format change for root_q (if ever) remains a separate
  clean-break decision; the sidecar keeps v3 readers/writers untouched.
