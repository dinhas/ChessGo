# Council Review Report — Chessgo Brain and Training

**Date:** 2026-12-19
**Scope:** Neural network architecture (`python/chessgo/model.py`), training loop (`python/chessgo/trainer.py`), replay pipeline (`python/chessgo/replay.py`, `cpp/src/encoding.cpp`), MCTS/self-play (`cpp/src/mcts.cpp`, `cpp/src/selfplay.cpp`), inference server, evaluation/promotion gate, and session orchestration.
**Status:** Review only — no code changes made.

---

## Verdict

**Engineering practices are strong, but the training and evaluation recipe is not yet best-practice AlphaZero for strength.**

Four high-impact gaps — the policy objective, replay ratio/sampling, promotion gate, and search batching — matter much more than optimizer choice right now. Fix those before scaling the network beyond the Mini configuration.

**Council process:** Two independent reviews were run (DeepSeek V4.1 Flash at max thinking, and Big Pickle), alongside a direct pass over the codebase. All 27 CPU tests pass (2 skipped). One Big Pickle headline finding — that `x = x.float()` disables AMP — was verified with a live autocast test and rejected: PyTorch autocast still runs the convolutions in reduced precision, so that item was excluded from this report.

---

## Already at best practice

- **Clean C++/Python contract:** C++ is authoritative for the 56-plane side-to-move encoding and 16-bit policy indices; Python validates and unpacks. Fixed 592-byte replay records, CRC32 per shard, atomic writes.
- **Solid stateless-session plumbing:** atomic checkpoints with optimizer/scaler/RNG state, manifest compare-and-swap publishing, restore verification, deterministic LR as a function of global step.
- **Sensible Mini baseline network:** pre-activation residual CNN + GroupNorm (stable at eval and batch size 1), 3-way WDL value head with zero-initialized output (`Q = 0` untrained), 397,239 parameters for the default Mini config, compact factorized policy head with legal-move-only softmax at inference.
- **Search fundamentals:** PUCT, root Dirichlet noise, virtual loss, leaf dedup, tree reuse, temperature sampling then argmax.
- **Clean evaluation hygiene:** evaluation is isolated from training data, uses colour-swapped paired games, and only feeds reports and the promotion gate — never replay targets.

---

## P0 — Fix before running real campaigns

### 1. Policy loss ignores every move outside the top-32 support

**Evidence:** `python/chessgo/trainer.py:177-199` computes `log_softmax` only over the 32 stored target slots. At inference (`python/chessgo/model.py:131-145`) the model softmaxes over **all legal moves**. The top-32 limit is baked into the C++ target writer (`cpp/src/encoding.cpp:255-279`).

**Impact:** A legal move outside the target support receives zero gradient and unpenalized probability mass. The logged policy accuracy, confidence, and entropy metrics are also computed over the 32-slot support (`trainer.py:192-199`), not the legal distribution the engine actually samples from. This is a real deviation from AlphaZero-style full legal-move cross-entropy.

**Fix:**
1. Add a replay v2 field holding the legal action index list/mask for each position (or a dense full-vocabulary mask as an immediate stopgap).
2. Compute cross-entropy over all legal moves, assigning target probability 0 to non-target legal moves.
3. Compute policy accuracy/confidence/entropy over the same full legal action set.
4. `encoding.cpp:255-279` will need matching changes to emit legal moves alongside the top-k target.

### 2. Replay ratio and sampling are far from the plan

**Evidence:** `configs/kaggle_smoke.yaml` runs 3 workers × 4 games per worker = 12 games/generation. At roughly 100 plies/game that is ~1,200 new positions (still only ~6,144 at the 512-ply cap), yet training runs `80 × 512 = 40,960` samples per generation — roughly **34 presentations per new position** at 100 plies (still ~6.7× at the 512-ply cap). `PLAN.md` targets 2–4.

Additionally, `ReplayBuffer.sample_batch()` (`python/chessgo/replay.py:412-441`) samples uniformly with replacement across the entire buffer and drops `flags`, `generation`, `game_id`, and `ply`. Once the 4M-position buffer fills, new data is a negligible share of batches.

**Fix:**
- Make `train_steps_per_generation` dynamic: `ratio × new_positions / batch_size`, targeting 2–4 presentations per new position.
- Implement recent + uniform mixture sampling (e.g. 50–70% of each batch from the last N generations, remainder uniformly from older replay).
- Return metadata arrays (`flags`, `generation`, `game_id`, `ply`) from `sample_batch`.
- Exclude or downweight adjudicated `max_plies` records (`flags & 2`).
- Consider shuffled epoch-style sampling (without replacement within a training window) rather than uniform with replacement.

### 3. Promotion gate cannot distinguish real strength

**Evidence:** `configs/kaggle_smoke.yaml:68-78` evaluates 20 games vs champion at 32 visits (self-play uses 64), promoting when games ≥ 16 and score ≥ 0.55.

**Impact:** Standard error at 20 games is ~0.112, giving a rough 95% interval of ±0.22 — the 0.55 threshold sits entirely inside sampling noise. `ADR-006` acknowledges the gate is noisy. Also, `_last_eval_generation` is set **before** skip/failure checks (`python/chessgo/orchestrator.py:662` vs `:1051`), so finalization never retries a skipped or failed evaluation.

**Fix:**
- Replace the point-estimate threshold with SPRT or paired-game confidence intervals (distinguishing 55% from 50% at typical α/β needs hundreds of games, not 16–20; color-swapped opening pairs reduce variance but 20 games is still not credible).
- Evaluate at the self-play visit budget (64), or at least separate the cheap 32-visit pass from promotion decisions.
- Set `_last_eval_generation` only after an evaluation actually completes; track skipped/failed state separately.
- Validate in config that `eval.games_vs_champion >= eval.promote_min_games`.

### 4. Search batching contradicts `PLAN.md`’s own warning

**Evidence:** `configs/kaggle_smoke.yaml:54-57` runs 3 workers, each playing one game at a time, with **intra-game `batch_size: 16`** at 64 visits. `PLAN.md:318` explicitly warns that 16-way intra-game parallel search at low visits was measured around **235 Elo worse**, and recommends batching across independent games with 1–2 intra-game paths early.

**Impact:** Actual inference batches are at most ~48 positions per forward pass against `max_forward_batch: 512`, so GPU inference is underutilized and search quality suffers.

**Fix:**
- Implement multi-game batched self-play workers (interleave several games per worker) or run many more concurrent games.
- Lower intra-game batch size toward 2–4 early.
- Measure `meanBatchPositions`, inference latency, and strength at fixed visits before raising visits to 128+.

---

## P1 — Correctness and run-safety issues

- **Adjudicated draws stored as clean 0s:** `max_plies` cuts off with `flags |= 2` (`cpp/src/selfplay.cpp:138-140`), but `flags` are dropped and `trainer.py:201-204` trains them as ordinary draw class. Expose metadata and exclude or downweight adjudicated records from value loss; later consider value bootstrapping from root MCTS values.
- **Checkpoint resume doesn’t validate train config:** `python/chessgo/trainer.py:334-359` checks only `model_config`; `optimizer.load_state_dict` silently restores saved `momentum`/`weight_decay`/`nesterov`, and `_apply_lr` only fixes the learning rate. The manifest config hash is stored but not checked on restore, and no code commit/version is recorded. Strict-check or reapply train config, and save a code/version identifier.
- **AMP overflow advances `global_step`:** `trainer.py:228-256` increments `global_step` and advances the LR schedule even when `GradScaler` skips the optimizer update on inf/nan. Only count successful steps, track skips separately, and avoid logging NaN metrics.
- **`publish_only_at_end: true` defeats crash safety:** `configs/kaggle_smoke.yaml:12-16` makes periodic publishing inert (`orchestrator.py:1035-1036`); a Kaggle timeout or crash loses the entire session. Keep periodic checkpoint/replay publishing on for real runs, with final publish as an extra.
- **Self-play can overrun the finalization reserve:** self-play worker timeout is 1800 s vs a 300 s reserve (`kaggle_smoke.yaml:11,64`). Eval is budget-capped (`orchestrator.py:688`) but self-play is not (`orchestrator.py:1040-1046,1202-1207`). Cap self-play timeout to remaining time and add a minimum-time guard. Update the stale ADR (it references a 120 s reserve).
- **Batched MCTS can back up the same leaf twice in one pass:** virtual loss discourages but does not prevent duplicate selection; evaluation requests are deduplicated, but every `Leaf` entry is backed up (`cpp/src/mcts.cpp:184-292`). Dedupe backups or mark nodes pending. Also add an already-expanded/terminal guard in `expandNode()` (`mcts.cpp:127`).
- **Minor:** `_run_training` registers a checkpoint even when zero steps ran due to the deadline (`orchestrator.py:615-635`).

---

## P2 — Medium and long-term improvements

### Input representation
- 50-move clock is a single binary `>=50` plane (`cpp/src/encoding.cpp:166`); continuous normalized signal would help conversion/fortress play.
- Repetition is a single binary `isRepetition(1)` plane (`encoding.cpp:167`), with no count or threefold context.
- Plane 55 is unused padding (`encoding.cpp:168`); reuse it for clock/repetition metadata.
- Current history is 4 plies (56 planes); modern engines typically use ~8 plies. Extend later if capacity allows.

### Architecture and scaling
- Only the Mini architecture exists; no tested Base 8×96 or warm-start/conversion tooling, and strict `model_config` equality on checkpoint load blocks architecture changes.
- GroupNorm is defensible for batch-size-1 inference, but benchmark BatchNorm at batch 512 before scaling.
- Add SE/attention blocks once the baseline is stable.
- Policy head capacity is limited: from/to rank is at most 16 and promotion is only 4 global, context-free biases. At Mini scale this is a reasonable speed tradeoff; at Base scale increase rank or use a richer head.
- Value head is small (`64→16→64→3`); consider wider value trunk and auxiliary heads (moves-left) later.
- Pre-activation residual blocks usually benefit from He/Kaiming init and zero-init or LayerScale on the residual branch. Avoid zero-initializing both policy embedding projections simultaneously (bilinear product can get stuck at zero).

### Search quality and memory
- **No first-play urgency (FPU):** unvisited children have `Q = 0`, treated as neutral rather than worse than parent estimate (`mcts.cpp:77-99`), wasting visits. Add configurable FPU reduction.
- Tune `c_puct`, root temperature, and `temperature_plies` (12 is on the short side; Leela/AlphaZero use longer schedules or a temperature floor).
- **MCTS memory:** every `Node` embeds a full `Board` (whose `prev_states_` reserves 256 states, ~6 KB capacity) plus `PositionHistory` (`cpp/include/chessgo/mcts.hpp:106-108`, `third_party/chess-library/chess.hpp:1990`). Tree reuse retains all nodes for the whole game — potentially hundreds of MB per worker on long games, plus copy overhead. Profile and consider compact node state, a repetition service, or arena reset.

### Optimizer and schedule
- SGD + Nesterov is legitimately AlphaZero-style; keep it as the baseline, but fix the misleading “decoupled weight decay” comment (SGD weight decay is coupled L2) and consider offering AdamW as an A/B option.
- `decay_steps: 200000` (`kaggle_smoke.yaml:44`) exceeds the maximum possible steps in a campaign (1000 generations × 80 steps = 80,000, and the 110-minute cap makes it far lower), so LR effectively stays near `lr_max`. Align `decay_steps` with expected total optimizer steps or express it in epochs/data.
- Consider gradient accumulation for larger models and EMA/SWA weights for the evaluation champion.

### Replay storage and observability
- `read_replay_shard` loads entire shards into memory (4M × 592 B ≈ 2.37 GB); `_trim` always keeps at least one shard so a single giant shard can exceed the cap. Consider memory-mapped/streaming storage as the window grows.
- Log full-legal policy metrics after the objective fix; also log adjudicated fraction, draw-reason mix, game length, replay age distribution, WDL calibration, and evaluation confidence intervals.
- Target entropy vs predicted entropy and policy mass outside top-K are useful diagnostics for replay quality.

### Throughput
- Phases run sequentially with trainer on `cuda:0` and inference on `cuda:1`, so one GPU idles during each phase. Overlap self-play and training later to improve utilization.

### Minor footguns
- `gather_action_logits` maps invalid/padding promotion class 7 to the knight-bias slot before masking (`python/chessgo/model.py:151-172`) — safe only because all current callers mask invalid indices; consider a sentinel or explicit validation.
- `seed_everything` seeds global NumPy while the trainer samples with a local `default_rng`; orchestrator currently seeds both, but the split is easy to misuse.
- `total_loss` is a weighted composition of components; log unweighted components and weights alongside it for cleaner comparisons.

---

## Suggested order of work

1. **Full legal-move policy CE** + replay v2 + corrected policy metrics.
2. **Replay ratio and sampling** + metadata handling (recency mixing, adjudication downweighting).
3. **Promotion gate** (SPRT/paired CI, visit alignment, eval retry fix).
4. **Search fixes:** multi-game batching, lower intra-game batch size, FPU, duplicate-leaf and expand guards.
5. **Run-safety fixes:** resume train-config validation, AMP skipped-step accounting, periodic publishing, self-play budget cap.
6. **Then tune** optimizer/LR schedule, input encoding, architecture, and scale beyond Mini.

---

## Bottom line

The codebase is unusually disciplined for an early build: encoding contract, checksums, atomic checkpoints, stateless sessions, and evaluation isolation are all solid foundations. The gap is in the learning recipe, not the plumbing. Fixing P0 items before any long training campaign will improve strength per generated game far more than changing the network size or optimizer.
