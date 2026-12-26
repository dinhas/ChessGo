# RL Fine-Tuning of v3 (`dec23.pt`) — Implementation Specification (FINAL)

> **Status:** Frozen design. Audited over 8 sequential think-only critic
> rounds (DeepSeek V4.1 `#max`, one subagent at a time). Round 8 verdict:
> **VERDICT: NOTHING WRONG** — no reward changes demanded; 8 MINOR polish
> items folded in (§12). This document is the complete handoff spec: an
> implementer who reads only this file (plus the cited source files) should
> be able to build the system correctly without re-deriving decisions.
>
> **Scope:** frozen implementation specification. The code implementing it
> landed 2026-12-24/25 and the RL v3 campaign completed 12,000 optimizer steps
> across 161 generations (assets/provenance in `DATASET.md`). Line numbers
> cited were verified at time of writing; they drift - trust function/class
> names over numbers.
>
> **How to use:** §1 context → §2 current-code inventory (what exists) →
> §3 frozen decisions → §4–§9 component specs with exact touchpoints →
> §10 gates/probe/cost/runbook → §11 file-by-file change list →
> §12 tests → §13 risks/acceptance → appendices (config, formulas).

---

## 1. Context

### 1.1 The three models

| Nickname | File | Arch | Trained on | Notes |
|---|---|---|---|---|
| v1 | `models/best.pt` | 64ch × 6 blk, 56-plane-era lineage | human games (`dddddfdssaer/elitechessmoves`) | CODE v1, legacy history featureset possible |
| v2 | `models/finalstockfish.pt` | 96ch × 8 blk, 20-plane | ~7M Stockfish-labelled positions from `Lichess/chess-position-evaluations`, FEN counters exported as `0 1`, no move history | Global step 39842-class run, best val loss ≈2.369 |
| v3 | `models/dec23.pt` | identical shape/provenance to v2 | **same imported shards** (same dataset-manifest SHA `e1b2cf0e…` as v2) | retrain of the v2 pool; beats v1 and v2 head-to-head |

All three are `chessgo-checkpoint-v1` format, `CODE_VERSION =
"chessgo-council-3456-v2"` (`python/chessgo/trainer.py:60`), 20-plane
input for v2/v3 (`stem = Conv2d(20, 96, 3, 3)`,
`python/chessgo/model.py` `ChessNet.__init__`).

**The plane-17/18/19 trap (load-bearing for this whole design):** because
v2/v3 training FENs had counters fixed at `0 1` and no history, input
planes 17 (halfmove ≥ 50), 18 (twofold repetition), 19 (halfmove
thermometer + threefold bit) were **always zero** in training. Their stem
weight slices therefore received zero data gradient during SL. In real
games these planes vary, so naive play/self-play feeds never-seen inputs.
A per-model inference-time mask exists (§2.9) and is currently how v3 is
played in the Web UI. This RL design must fix the mismatch at the root
(§4.3) rather than mask forever — the critic rounds established that
permanent masking makes targets history-dependent but inputs
history-blind, i.e. unlearnable/non-Markovian.

### 1.2 Observed v3 weaknesses (the requirements traceability list)

From played games (v3 as White vs v2, one observed win; plus untested areas):

1. Tempo waste in opening (same bishop moved 3 extra times; slow `h3`).
2. King safety neglected: never castles; `Ne2` opens the king (`Qa5+`).
3. Hangs a free pawn (`Qc3` leaves `a2`; `Ra1??` fails to `Qxa1+`).
4. Pointless queen shuffles early (`Qb3/Qc3/Qd2`).
5. Self-inflicted pawn push (`h4`)116 kicks own knight to the back rank.
6. Aimless loops (`Nc3–Na4–Nc3–Nce2`, 4 moves, net zero progress).
7. Allows strong enemy outpost (`…Nc4+`).
8. Passive endgame king (`Ke1` retreat instead of `Kd3`).
9. Imprecise conversion (`Kd3` vs `b6!`; `Kg6` vs `Kg7`).
10. Untested as Black.
11. Untested opening variety (only London System observed).
12. Untested sharp queen-on middlegame / king-hunt positions.
13. Untested defence when worse / under attack.
14. Weak-opponent blindness (v2 hides blunders).
15. Rules edge cases unverified neurally: threefold, fifty-move,
    stalemate-when-winning, en passant, underpromotion.

§13 maps every weakness to its mechanism and gate (honest partials marked).

### 1.3 Hard constraints (do not violate)

- **No paid services.** Compute = free Kaggle (2×T4, ~20 GPU-h/week) +
  this laptop (no local CMake/C++ toolchain; CI is authoritative for C++
  verification — see repo `AGENTS.md`). This laptop's PyTorch install is
  currently broken at import (`torch.autograd.anomaly_mode` missing);
  Python tests that import torch may fail locally for that pre-existing
  reason — verify in CI / Kaggle.
- **ADR-009 data policy:** no third-party neural weights; no
  Stockfish/Lc0 code linked or copied in. A frozen Stockfish binary may
  run only as a separate process (diagnostics/labels/opponent);
  evaluation games never enter training targets. Downloaded engine
  binaries live outside git (`engines/`, `third_party/bin/` gitignored).
  External data must keep source/license records.
- **C++ is authoritative** for encoding, legal moves, policy indices,
  terminal classification. Python never derives legal moves or re-encodes
  boards; it decodes C++ bytes. SL data enters only via
  `chessgo-slimport` (existing shards are reused as-is for the SL
  reservoir; no new import path is introduced by this design).
- **Wire formats are shared constants** across C++ headers,
  `python/chessgo/constants.py`, and `docs/`. Replay format is **v3,
  820-byte records** (current code; older 1108-byte v2 shards are legacy).
  Any semantics change to a field must update C++, Python, docs, tests
  together (§5.1 touches `reserved` semantics only — no size/layout change).
- **Session state is stateless/resumable**; the HF/local manifest is the
  single commit point (`python/chessgo/state.py`). No side-channel state
  files that bypass it. Secrets only via env/Kaggle Secrets, never git.
- The user previously instructed **not to push the newly trained SL model
  to Hugging Face**. Session *state* (private HF dataset repo holding
  checkpoints+replay for resume) is a different thing from publishing a
  model — but confirm the state repo choice with the user before the
  campaign (§10.4).

---

## 2. Current-code inventory (verified — what exists today)

### 2.1 Session loop and training entry points

- `python/scripts/run_session.py` — CLI: `--config`, `--set dotted=value`
  (JSON-parsed), `--selfplay-bin/--match-bin` or `CHESSGO_SELFPLAY`/
  `CHESSGO_MATCH` env, `--work-dir`, `--state-dir`, `--hf-repo`,
  `--max-generations/--max-minutes/--seed`, device overrides. Resolves
  HF token from env (`HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`/
  `CHESSGO_HF_TOKEN`) or Kaggle Secrets. Constructs
  `SessionRunner(config, Binaries, store, work_dir, report_path)`.
- `python/chessgo/orchestrator.py` — `SessionRunner`:
  - `_restore_or_initialise()` (line ~352): fresh state → builds
    `Trainer`, applies `train.init_checkpoint` via
    `trainer.load_weights_only(...)` **only on fresh init** (ignored on
    resume, with a log line), saves `gen_000000_init.pt`, publishes init
    manifest unless `publish_only_at_end`. Resume path: downloads
    checkpoint + replay shards (tar bundles supported), strict-loads
    trainer, restores champion.
  - `_make_replay_buffer()` (~312): `ReplayBuffer(max_positions=
    config.state.max_replay_positions, recent_fraction,
    recent_generations)` from train config.
  - `_start_inference_server()` (~579): registers `MODEL_LATEST=0`,
    `MODEL_CHAMPION=2` (reuses latest object if champion == latest).
  - `_run_selfplay(generation)` (~630): **one uniform** `make_worker_specs`
    call (all workers same visits/temp/max_plies), runs workers, verifies
    sidecars (`load_sidecar_entries`), adds shards to replay buffer,
    counts `new_positions` from shard headers (RL only — correct already),
    aggregates outcome/draw-reason mixes and game lengths into the report.
  - `_run_training(generation, new_positions)` (~772): steps =
    `training_steps_for_generation(new_positions, tr)`; calls
    `trainer.train_steps(self.replay, steps, batch_size=..., should_stop=
    soft-deadline)`; saves checkpoint with
    `extra={"run_id","session","kind":"latest"}`; re-registers latest.
    Zero successful steps ⇒ keeps previous checkpoint.
  - `_run_eval(generation)` (~846): vs-random screening block +
    vs-champion block via `run_match`, `paired_candidate_scores`,
    `promotion_decision` (SPRT). Promoted ⇒ champion := latest object.
  - `_run_generation` (~1265) / `run()` (~1462): loop while
    `generation < config.max_generations` and before soft deadline
    (`max_minutes − finalize_reserve_seconds`); stop reasons
    `time_budget` / `max_generations`. **There is no stop-by-global-step
    today — §8.3 adds it.**
  - Publish: `_build_manifest_and_uploads` persists per-shard manifest
    entries with keys `path, bundle, records, crc32, generation,
    worker_id, game_id, seed, result, reason, adjudicated, plies`
    (the exact tuple at ~line 1105). New source/epoch fields must be
    added to that tuple (§6.4) or they will silently not persist.

### 2.2 Trainer (`python/chessgo/trainer.py`)

- `TrainConfig` (line ~83): `batch_size, lr_max, lr_min, warmup_steps,
  decay_steps, momentum, nesterov, weight_decay, optimizer,
  adam_beta1/2/eps, gradient_accumulation_steps, value_weight,
  policy_weight, grad_clip, amp, replay_ratio,
  min_train_steps_per_generation, recent_fraction, recent_generations,
  adjudicated_value_weight, init_checkpoint`. `from_dict` silently drops
  unknown keys; `to_dict` = `asdict`.
- `OPTIMIZER_CONFIG_FIELDS` (line ~65): strict-resume-checked subset.
  Sampling/session fields may be retuned between sessions; optimizer
  fields may not.
- `training_steps_for_generation(new_positions, config)` (line ~123):
  `floor(replay_ratio·new/(batch·accum)+0.5)`, min-clamped. **The
  `new_positions` argument is whatever the caller passes** — in session
  mode it is RL shard positions only (correct); SL reservoir seeding must
  never be folded into it (§6.5).
- `compute_losses(...)` (line ~351): policy CE over stored legal set
  (one-hot fast path when target width k==1, else sparse top-k);
  value = **3-way WDL cross-entropy** (`target_class = value+1`),
  per-row weights from `flags & 2` (adjudicated) ×
  `adjudicated_value_weight`, normalized by `value_weight_sum` (line ~471,
  clamped ≥1e-12 — all-zero weights yield loss 0.0, existing guard).
  Policy loss is currently an **unweighted mean** over rows.
- `_batch_tensors` (line ~495) forwards planes/policy/value/flags only.
  Source tags require plumbing: sampler → batch dict → `_batch_tensors`
  → `compute_losses` (§6.3).
- `train_steps(replay, steps, ...)` (line ~673): calls
  `replay.sample_batch(size, rng=self.numpy_rng)` (accum==1 path line 697,
  accumulation path line 715). **Any replacement sampler must keep this
  exact signature** and return at least the current batch keys.
- `save_checkpoint(path, generation, extra)` (line ~761): payload keys
  include `model_config, train_config, model_state, optimizer_state,
  global_step, generation, extra` (extra is caller-supplied verbatim).
- `load_weights_only(path, strict_model_config=True)` (line ~916):
  loads `model_state` only, resets `global_step=0`, scaler, history;
  returns source metadata incl. `extra`. **This is where stem zeroing
  hooks in (§4.3).**
- `load_checkpoint(..., strict_config=True)`: validates model_config
  equality and `OPTIMIZER_CONFIG_FIELDS` equality.
- `read_checkpoint_metadata(path)` (line ~1000): returns
  format/code_version/input_planes/featureset/model_config/train_config/
  generation/global_step/extra. UI mask logic and the new
  metadata-preference rule (§4.3) read `extra` from here.
- `infer_input_planes(payload)`: stem weight shape is authoritative for
  featureset width (legacy 56-plane handling).

### 2.3 Replay format (`cpp/include/chessgo/replay.hpp`, `python/chessgo/replay.py`, `python/chessgo/constants.py`)

- Format **v3** (`REPLAY_VERSION=3`), record size **820 bytes**
  (`REPLAY_RECORD_SIZE=820`, `ENCODED_BYTES=160`): planes 160 +
  policy_index 64 + policy_probability 64 + metadata 16 + legal indices
  512 + crc32 4. Header 64 bytes ("CGR1", version, counts, generation,
  worker/game/seed, whole-payload CRC32).
- `ReplayRecord` fields (C++ struct order = Python `RECORD_DTYPE` offsets):
  `planes[160] @0, policyIndex[32]u16 @160, policyProbability[32]u16 @224,
  value i8 @288, ply u16 @289, flags u8 @291` (bit0 black-to-move,
  bit1 adjudicated-cap), `gameId u32 @292, generation u32 @296,
  legalMoveCount u16 @300, reserved u16 @302, legalMoveIndex[256]u16
  @304, crc32 u32 @816`.
- **Current validation rejects non-zero `reserved`**:
  `replay.py:_validate_replay_records` (~line 178) raises
  `ReplayFormatError("non-zero reserved field…")`; Python writer
  `write_replay_shard` hard-sets `records["reserved"]=0` (line ~390);
  C++ self-play sets `record.reserved = 0` (`cpp/src/selfplay.cpp:255`).
  Using `reserved` for startType (§5.1) must relax the validator to
  `reserved ≤ 7`, add a writer parameter, and keep CRC behaviour
  (reserved is inside the CRC'd bytes — new shards just have different
  CRCs, which is correct and self-consistent).
- `ReplayBuffer` (line ~493): shard-addressed in-memory/mmap window;
  `_sampling_pools()` splits recent vs older **by shard header
  generation** (`info.generation >= max_gen-recent_generations+1`);
  `sample_batch` mixes `recent_fraction` with shuffle passes (multiple
  passes when a pool is smaller than the draw). It has **no source or
  type awareness** and `_trim()` drops oldest shards at
  `max_positions` — both facts drive the §6 sampler design (separate
  quota sampler; RL-pool trimming must not evict the SL reservoir).
- `SLDataset` (line ~709): epoch-oriented reader used by `train_sl.py`
  only. **Do not touch its behaviour**; campaign SL reservoir rows are
  fed through the session sampler, not SLDataset.
- Sidecars (`*.cgr.json` written by C++ `writeSidecar` in
  `cpp/src/selfplay.cpp:25`): `{file, records, crc32, generation,
  worker, game, seed, result, reason, adjudicated, plies}`. Start
  metadata is added here (§5.2).

### 2.4 MCTS (`cpp/include/chessgo/mcts.hpp`, `cpp/src/mcts.cpp`)

- `MctsConfig`: `cPuct, fpuReduction, fpuValue, mateDiscount,
  dirichletAlpha, dirichletEpsilon`. `mateDiscount` semantics today:
  `discountedTerminalValue` (`mcts.cpp:~25`) scales terminal values by
  `mateDiscount^depthFromRoot` at backup (line ~332). Session/CLI layers
  set 0.99; library default 1.0.
- `Node` (mcts.hpp:~124): `board, history (PositionHistory), move,
  parent, children[], prior, valueSum, visits, virtualLoss, expanded,
  terminal, terminalValue`. Tree is `std::deque<Node>` (index-stable).
- `expandNode` (~157): sanitizes/normalizes priors, then materializes
  **one child per legal move**, each child = parent board copy +
  `makeMove<true>(legal[i])` (comment at ~193: child owns board copy
  "including its move history for repetition detection"). Tree-only:
  no transposition table/merging exists.
- `expand` (~123) / `simulateBatch` leaf classification (~249–261):
  terminal detection via free `terminalStatus(board, legal)` at
  expansion/leaf time.
- `simulateBatch` (~215): collects ≤batchSize leaves with virtual loss on
  path nodes (except root), dedupes evaluations, expands leaves, then
  backs up each distinct leaf **once**: the path loop at ~342–353
  (`visits+=1; valueSum+=backedUpValue; negate; parent…`) is the exact
  hook where proven-state recomputation must live (§4.1).
- `selectChild` (~88): PUCT with FPU for unvisited children; virtual
  loss folded into child visits/Q.
- `rootStats()` (~382) → `RootChildStats{move, visits, prior, q}` —
  proven fields are added here (§4.1). `bestMove()` (~401): most-visits,
  tie → prior → child order. `sampleMove(temp)` (~422): visits^(1/T),
  prior fallback when zero visits. `addDirichletNoise()` (~468).
  `advanceRoot(move)` (~503): re-roots at the exact child, returns bool;
  self-play falls back to `mcts.reset(game.board())` when it returns false.

### 2.5 Rules (`cpp/include/chessgo/game.hpp`, `cpp/src/game.cpp`)

- `terminalStatus(board, legal)` priority (game.cpp:~84 + header comment):
  **checkmate → stalemate → fifty-move → insufficient material →
  threefold**. Mate delivered on the 100th halfmove is a win. This order
  is the frozen contract proven-state tests must encode (§4.1).
- `Game` wrapper: validates FEN (`boardFromFen` — kings, pawns-on-back-rank,
  side-not-to-move-in-check, counts), `play(move)` via
  `board.makeMove<true>` (exact en-passant semantics), `playUci(string)`,
  `fen()`, `sideToMove()`, `ply()`, `legalMoves()`, `terminalStatus()`.
  **All start construction goes through `Game`** (§5.3).

### 2.6 Encoding (`docs/encoding.md`, `cpp/include/chessgo/encoding.hpp`)

- 20 planes, side-to-move orientation, 160 packed bytes. Planes 0–11
  pieces, 12–15 castling, 16 en-passant square (exact semantics),
  **17 halfmove≥50, 18 twofold (`isRepetition(1)`), 19 thermometer bits
  0..62 ∝ halfmove/100 + bit63 threefold-available (`isRepetition(2)`)**.
  All metadata derives from the current `board` and its internal history.
- Policy index `(promoClass<<12)|(from<<6)|to` (oriented squares),
  valid 0..20479, `0xFFFF` padding. `makePolicyTarget` /
  `makeLegalMoveIndices` in `cpp/src/encoding.cpp` (~287/~352),
  declared `encoding.hpp:167/175`; used by self-play
  (`cpp/src/selfplay.cpp:243/253`) and slimport.

### 2.7 Self-play / match binaries and bridges

- `cpp/src/selfplay.cpp`: `playSelfPlayGame` plays **only from standard
  startpos** (`Game game;` default, line ~198). Per ply: optional
  Dirichlet noise (`useNoise`, every move), `searchBatched(visits,
  batch)`, record from `encodePosition(game.board())` + visit target,
  sample (`ply < temperaturePlies`) or `bestMove()`, `advanceRoot` with
  reset fallback. Outcome filled into all records at end; cap ⇒
  adjudicated flag bit1, value 0. `runSelfPlay` supports concurrent
  games via `CoalescingEvaluator`.
- `cpp/src/selfplay_main.cpp`: CLI flags `--games, --concurrent-games,
  --visits, --batch, --temperature-plies, --temperature, --c-puct,
  --dirichlet-alpha/epsilon, --fpu-reduction/value, --mate-discount,
  --max-plies, --seed, --worker-id, --generation, --output-dir,
  --no-noise, --no-shards, --evaluator uniform|material|neural,
  --host/--port/--model-id/--timeout-ms`. Unknown flags throw.
- `python/chessgo/selfplay_bridge.py`: `SelfPlayWorkerSpec` dataclass
  (mirrors CLI), `build_selfplay_command`, `make_worker_specs`
  (splitmix64 per-worker seeds from base+generation+worker+session_salt),
  `run_selfplay_workers` (thread-pool subprocesses, JSON summary parse,
  required summary keys enforced).
- `cpp/include/chessgo/match.hpp` + `cpp/src/match.cpp`: `MatchConfig`
  has `randomOpeningPlies` (uniform random legal moves, shared per
  colour-swapped pair, seed-derived). **No start-position file support.**
- `python/chessgo/match_runner.py`: `MatchSide.kind ∈ {random, uniform,
  material, neural}` only — **no external/UCI engine kind exists**.
  `paired_candidate_scores` (line ~144) already computes per-pair sums
  0..2 from match details; `promotion_decision` (line ~180) implements
  trinomial SPRT + paired-CI method. New gates (§10) build on
  `paired_candidate_scores` but use their own bootstrap decisions.

### 2.8 Inference, UI, external engines

- `python/chessgo/inference_server.py`: multi-model TCP server
  (`latest=0, champion=2` convention is the *caller's*), per-model
  `zero_planes_by_model` + `set_zero_planes/get_zero_planes` (already
  implemented in the working tree — see §2.9), coalescing batches.
- `python/chessgo/ui_server.py`: `ModelRegistry` applies the legacy
  mask rule — `zero_planes_for_checkpoint(path, planes, source)`
  (line ~377) + `_checkpoint_source` (line ~397): 20-plane AND
  (filename `finalstockfish.pt` OR `extra.source` contains
  `Lichess/chess-position-evaluations`) ⇒ mask `(17,18,19)`.
  `scan_checkpoints` also surfaces `zero_planes` per checkpoint.
  **The metadata-preference rule (§4.3) modifies this decision.**
- `UciClient` lives in `ui_server.py` (line ~143): generic UCI subprocess
  client (`handshake`, `sync_position(start_fen, moves)` using
  chessgo-uci extension commands `legalmoves/fen/status`,
  `go(nodes=…)` used at line ~929). It is generic enough for Stockfish
  `go nodes N`, but the chessgo-specific `sync_position` extension
  queries must not be assumed for SF. §9.3 specifies extracting a
  minimal generic client to `python/chessgo/uci_client.py` and keeping
  `ui_server` importing it (no behaviour change for the UI).

### 2.9 Already-present working-tree changes (do not redo)

Plane-masking for UI serving is already implemented but **uncommitted**
at time of writing: `inference_server.py` zero-planes support,
`ui_server.py` registry mask + scan surfacing, `play_ui.py` always-start
inference server, frontend label, tests
(`test_registry_masks_*`, `test_inference_server_zero_planes_*`), and
`docs/ui.md` note. This design builds on it (§4.3 changes only the
*decision rule* to prefer checkpoint metadata). Commit or keep as-is —
either way, do not re-implement.

### 2.10 Config system (`python/chessgo/config.py`)

- Dataclasses `SessionConfig { state, model, train, selfplay, eval }`,
  strict unknown-key rejection, `config_from_dict` +
  `apply_overrides(--set)` + `validate_config` + `config_hash`
  (SHA256 of canonical JSON of the full config dict — **any new field
  automatically enters the hash**, which is what strict resume wants).
- Existing configs: `configs/rl_kaggle_gpu.yaml` (96×8, AdamW 3e-4→3e-5/
  60000, bs512, replay_ratio 3, recent 0.6/4, adjudicated_value_weight 0,
  selfplay 4×16 games @256v temp20 mate_discount 0.99, eval SPRT 55%@200),
  `configs/mini_smoke.yaml` (tiny CPU smoke, SGD), `configs/kaggle_smoke.yaml`.
  `SelfPlaySettings.mate_discount` default is **0.99**, `EvalSettings`
  likewise — §4.4 changes defaults to 1.0 and updates configs/tests
  (`python/tests/test_state_config.py` currently asserts 0.99).

---

## 3. Frozen decisions (summary; details in §4–§10)

1. **Reward:** terminal-only ±1/0, no shaping, no resign. Capped games:
   policy weight 1, value weight 0. (§4.4, §6.3)
2. **Mate ordering:** lexicographic proven-outcome search; scalar mate
   discount removed (hard error if ≠1.0). (§4.1–4.2)
3. **Features:** unmask planes 17–19 for RL via zero-init + metadata
   contract; never train on hidden-history targets. (§4.3)
4. **Data:** per-type start mixture with batch-enforced record quotas;
   SL reservoir fixed 20% (policy-only); targeted weakness sets 6% inside
   that quota. (§5–§6)
5. **Exploration:** conditioned by start type; no root noise on
   sharp/endgame/history types; temperature-only exploration copies on
   disjoint starts. (§5.4)
6. **Admission:** 700-game probe with per-type go/no-go before any
   training generation; probe may seed gen 0 only under §10.1 rules.
7. **Gates:** step-fraction looks {2400,4800,7200,9600,12000}, alpha-matched
   CIs, frozen anchor, canonical suite table, fixed-set ECE, ship rule at
   final look only. (§10.2)
8. **Phase B:** calibrated, interleaved (≤25%), non-absorbing strong-
   opponent generations with explicit entry/exit state machine. (§10.3)
9. **Stop:** by global steps (12000), not generations. (§8.3)

---

## 4. Core learning changes

### 4.1 Proven-state MCTS (`cpp/include/chessgo/mcts.hpp/.cpp`)

**Node additions** (private struct, no ABI impact):

```text
enum class Proven : uint8_t { Unknown, Win, Loss, Draw };
Proven proven = Unknown;   // from THIS node's side-to-move perspective
uint16_t provenDist = 0;   // plies to mate (witness distance), Win/Loss only
```

**Terminal classification** (in `expand()` / leaf classification in
`simulateBatch`, i.e. wherever `terminalStatus` currently sets
`node.terminal/terminalValue`):

- `Checkmate` ⇒ `proven=Loss, dist=0` (side to move is mated).
- `Stalemate | FiftyMoveRule | InsufficientMaterial |
  ThreefoldRepetition` ⇒ `proven=Draw`.
- Terminal value backup becomes **undiscounted** `terminalValue` (±1/0);
  delete the `discountedTerminalValue` call (keep the function deleted,
  not bypassed — see §4.4 for config handling).

**Recurrence** — recomputed bottom-up along the backed-up path after
each leaf backup (hook: the existing path loop in `simulateBatch`,
after visits/valueSum update, walking leaf→root; recomputation must be
idempotent and only ever *strengthen* within a fixed root history):

```text
recompute(node):
  if node.terminal: proven/dist already set from classification; return
  if !node.expanded or node.children.empty(): proven = Unknown; return
  # move projection: childWin  = child.proven == Loss   (that move wins for us)
  #                  childLoss = child.proven == Win    (that move loses for us)
  if any child.proven == Loss:
      proven = Win; dist = 1 + min(dist of Loss children)
  elif all children proven==Win:
      proven = Loss; dist = 1 + max(child.dist)
  elif all children proven in {Win, Draw} and any child.proven == Draw:
      proven = Draw
  else:
      proven = Unknown
```

Notes an implementer must honour:

- `Loss`/`Draw` proofs require **all** legal children materialized
  (`expanded==true`); `expandNode` already materializes every legal move,
  so the guard is the `expanded` flag plus non-empty children. An
  unexpanded node must read `Unknown` even if one child is proven.
- Distances are **witness distances**: once any WINNING move exists,
  selection stops exploring siblings, so a faster undiscovered mate may
  exist. Do not label or test them as optimal DTM. Conversion speed is
  gated behaviourally instead (§10.2).
- Virtual loss (`node.virtualLoss`) affects **only** PUCT scoring among
  DRAW+UNKNOWN moves (below). It must never feed `recompute`. Proof is
  computed solely from completed backups. Multiple in-flight simulations
  into a proven-WINNING line may duplicate work — accepted, must not
  corrupt state (recompute is a pure function of children states).
- `advanceRoot`: reused subtree nodes keep their board clones (exact
  history prefix of the new root path) — proofs remain valid. Self-play's
  reset fallback (`reset(game.board())` when `advanceRoot==false`) must
  preserve history equally (precondition test below).

**Selection** (`selectChild(parent)`): compute move classes from child
proven states, in this order:

1. Any WINNING child (child `Loss`): restrict candidates to those;
   pick min `dist+1`, tie-break by PUCT score.
2. Else if **all** children LOSING (child `Win`): pick max `dist+1`
   (delay the mate), tie-break visits/prior. (No PUCT exploration —
   every move loses provably.)
3. Else: PUCT exactly as today, but **only over DRAW+UNKNOWN children**
   (proven-LOSING children are excluded from selection; they can never
   lead anywhere better, and exploring them wastes the budget that
   should discover WINNING/DRAW proofs).

**Root choice** (`bestMove()`): WINNING min-dist > DRAW (most visits,
tie prior) > UNKNOWN (most visits, tie prior — current behaviour) >
LOSING max-dist (tie visits/prior). Terminal/empty root ⇒ `NO_MOVE`
(existing contract kept).

**History precondition + fallback.** Tree nodes are path-specific (no
transposition merging), and `expandNode` copies the parent `Board`
(including chess-library's internal repetition/halfmove state) before
`makeMove<true>` — so in-tree terminal classification is path-consistent
*provided* a board passed to `reset()` retains its history. Before
enabling proofs, add this gate test and branch on its result:

- Test: build a `Game`, play a knight-shuffle cycle to a twofold
  position and advance the halfmove clock; `MCTS::reset(game.board())`;
  assert search-side `terminalStatus` sees threefold at the third
  occurrence and fifty-move at clock 100 along crafted lines.
- If the library board copy loses internal history: implement fallback
  node state — per-node explicit `halfmoveClock` (inherited, updated per
  move: reset on pawn move/capture else +1) and a repetition-count map
  keyed by an exact position key (piece placement + side + castling +
  exact-ep semantics mirroring the library's `isRepetition`, seeded from
  the pre-root `Game` history). Terminal classification in search then
  augments `terminalStatus` with these. **The full proof/terminal test
  list below must pass parametrically on both engines** (library-board
  path and fallback) before freeze; do not ship proofs gated on only one.

**Required MCTS tests** (`cpp/tests/test_mcts.cpp`, stub evaluators —
extend existing patterns; existing `mcts_mate_discount_scales_terminal_value`
test is replaced):

1. Mate-in-1 winning move chosen over a non-terminal line whose stub
   value is 0.999 (proven beats unproven regardless of scalar Q).
2. Mate-in-3 preferred over mate-in-7 (both proven; shorter wins even if
   the slower has more visits).
3. All-losing node delays longest (mate-in-9 chosen over mate-in-2).
4. UNKNOWN move with 1 visit beats proven-LOSING move with 200 visits
   at the root (target and bestMove).
5. Defender repetition breaks a mate proof: mating line where the
   defender can force threefold ⇒ that child is DRAW, node not WIN.
6. Clock priority: halfmove 99 + quiet mating move ⇒ child checkmate
   `Loss(0)`; node already at halfmove 100 ⇒ terminal DRAW, no expansion;
   mating move that simultaneously creates the third repetition ⇒ mate
   wins (priority order §2.5).
7. Unexpanded sibling prevents parent `Loss`/`Draw` proof.
8. `advanceRoot` reuse: play a shuffle cycle in a game, reuse subtree,
   proofs/terminals still correct after re-rooting.
9. Batched search: proof monotonicity within one search (once a node is
   proven at fixed root history it never reverts), virtual loss never
   creates a proof (assert proven==Unknown for nodes only touched by
   in-flight simulations mid-batch — test via deterministic stub).
10. Root with proven DRAW child + higher-visit UNKNOWN child: root picks
    DRAW (conservative lexicographic choice, by design).

### 4.2 Proof-aware policy targets (`cpp/src/encoding.cpp`, `cpp/include/chessgo/encoding.hpp`, `cpp/src/selfplay.cpp`)

Today: `makePolicyTarget(moveVisits, perspective, topK)` weights moves by
visits (prior/uniform fallbacks), sorts desc, top-32, renormalizes,
quantizes (`docs/encoding.md` §5). Self-play builds `MoveVisit{move,
visits, prior}` from `rootStats()` (selfplay.cpp ~237) and stores the
target; the *played* move comes separately from `sampleMove`/`bestMove`.

Change: extend `RootChildStats` with `proven` + `provenDist` (root
perspective already — `q` is root-perspective; proven fields must be the
**move projection**: WINNING/LOSING/DRAW/UNKNOWN for the mover at root,
dist in plies from root). Add one shared function used for **both** the
record target and move sampling, e.g.:

```text
adjustedWeights(rootStats) -> weights aligned with stats, by class:
  any WINNING:        mass only on min-dist WINNING moves
                      (split ∝ visits if total>0 else equal)
  elif any DRAW:      mass only on DRAW moves (∝ visits; equal if 0 visits)
  elif any UNKNOWN:   mass only on UNKNOWN moves (∝ visits^(1) here;
                      if all zero visits fall back to priors among UNKNOWN,
                      then equal)
  else (all LOSING):  mass only on max-dist LOSING moves (∝ visits; equal if 0)
```

Then: record target = existing quantize/top-k pipeline over
`adjustedWeights` (implement as new `makeAdjustedPolicyTarget(stats,
perspective, topK)` reusing the quantizer; keep old `makePolicyTarget`
for slimport/tests unchanged), and `sampleMove`/`bestMove` in
`mcts.cpp` select from the same adjusted support (temperature sampling
weights = visits^(1/T) restricted to the adjusted class; if the class
weights are all zero, fall back to the class tie-breaks in §4.1).
Tests (in `test_mcts.cpp`/`test_selfplay.cpp`/`test_encoding.cpp`):
1-visit proven-WINNING move vs 200-visit UNKNOWN ⇒ target 100% on the
mate move and sampled move is the mate move; LOSS-exclusion test (§4.1.4);
DRAW-over-UNKNOWN target test; all-LOSING longest-delay target test;
zero-visit WINNING ⇒ equal split, bestMove by dist→prior→child order.

### 4.3 Unmasking v3 for RL (trainer + checkpoint metadata + UI rule)

1. `Trainer.load_weights_only(path, *, strict_model_config=True,
   zero_input_planes: tuple[int,...] = ())`: after `load_state_dict`,
   if non-empty, zero `model.stem.weight[:, list(zero_input_planes)]`
   under `no_grad` (stem weight shape `[out_ch, in_planes, 3, 3]`).
   Return dict gains `"zeroed_input_planes"`. Default `()` ⇒ zero
   behaviour change everywhere else.
2. Orchestrator fresh-init path (`_restore_or_initialise`, ~line 369):
   pass `zero_input_planes=(17,18,19)` **iff** config says so (new
   SessionConfig-level flag, §11 Appendix A: `train.history_unmask=true`
   for the campaign config; default false). Record in init checkpoint
   `extra`: `zeroed_input_planes`, plus a `source` string identifying
   the warm-start file.
3. `TrainConfig.inference_zero_planes: tuple[int, ...] = ()` (new field,
   in config hash). `save_checkpoint` merges
   `extra["inference_zero_planes"] = list(self.train_config.
   inference_zero_planes)` when the caller didn't supply the key
   (caller wins). Campaign config sets `()` explicitly; SL configs
   trained on fixed-counter FENs *may* set `(17,18,19)` (optional,
   future SL runs only). Legacy checkpoints lacking the key are handled
   by the UI fallback (below), so no migration is needed.
4. `read_checkpoint_metadata` already returns `extra`; add top-level
   convenience key `inference_zero_planes` (value or `None` if absent)
   so callers don't dig.
5. Shared mask decision — new `python/chessgo/checkpoint_mask.py`:
   `mask_for_checkpoint(path) -> tuple[int,...]` implementing precedence:
   (a) metadata `inference_zero_planes` present (even `[]`) ⇒ that tuple;
   (b) else legacy rule: 20-plane AND (filename `finalstockfish.pt` OR
   `extra.source` contains `Lichess/chess-position-evaluations`) ⇒
   `(17,18,19)`; (c) else `()`. `ui_server.zero_planes_for_checkpoint`
   delegates to it (keep its signature for existing tests);
   orchestrator `_start_inference_server` applies it per model via
   `server.set_zero_planes(model_id, mask)` — **this is what makes the
   frozen-dec23 anchor play masked while the RL candidate plays
   unmasked inside session eval matches** (different model ids, masking
   is per-model in `InferenceServer`). `serve_model.py`/`play_uci.py`
   should apply the same helper when registering by path (small,
   optional in campaign scope — required for standalone correctness).
6. Contract tests: zeroed-stem checkpoint output identical with
   planes 17–19 all-zero vs all-one at warm-start instant; after one
   optimizer step on history-varying data the stem slices are non-zero
   (gradient flow); renamed-file metadata precedence (RL `best.pt` with
   `inference_zero_planes=[]` is NOT masked despite SL-ish name);
   legacy dec23 (no key) IS masked; masked/unmasked identical-weights
   pair in one server diverges only via mask (reuse existing
   inference-server test patterns).

### 4.4 Mate-discount removal (config + CLI surface)

- `MctsConfig.mateDiscount`: remove the field and
  `discountedTerminalValue` entirely (backup uses raw terminal value).
  Touchpoints: `mcts.hpp`, `mcts.cpp` (backup line ~332), `selfplay.hpp/
  .cpp` (`mateDiscount` plumbing), `match.hpp/.cpp`, `uci_main.cpp`
  (`--mate-discount` parse), `selfplay_main.cpp`, `match_main.cpp`.
- CLI compatibility: `--mate-discount` flags **hard-error if value ≠ 1.0**
  with a message that proven ordering replaces it; `1.0` accepted no-op
  for one release (then remove). Python: `SelfPlaySettings.mate_discount`
  and `EvalSettings.mate_discount` defaults 0.99 → 1.0;
  `validate_config` raises when either ≠ 1.0;
  `selfplay_bridge` keeps sending the flag (now always 1.0) until the
  CLI accepts removal; `MatchSettings.mate_discount` default → 1.0.
- Update configs (`rl_kaggle_gpu.yaml`, `mini_smoke.yaml`,
  `kaggle_smoke.yaml`: set 1.0 with comment) and tests asserting 0.99
  (`test_state_config.py`, any match/selfplay CLI tests). Docs:
  `configs/rl_v3_kaggle.yaml` extends these to the RL v3 campaign (see
  `docs/rl-v3-design.md`).

---

## 5. Starts: pools, file format, C++ plumbing

### 5.1 Record `reserved` = startType

- C++ `playSelfPlayGame`: `record.reserved = config.startType` (new
  `SelfPlayConfig.startType`, default 0). Values: 0 startpos, 1 opening,
  2 sharp, 3 worse, 4 conversion, 5 endgame, 6 history, 7 phaseB.
- Python: `_validate_replay_records` accepts `reserved ≤ 7` (error text
  updated); `write_replay_shard(..., reserved: np.ndarray|int|None=None)`
  param (default 0, preserving all current callers/tests);
  `make_synthetic_shard` gains passthrough kwarg. `docs/replay.md`
  documents the semantics. No layout/size change.
- SL-imported shards keep `reserved=0`; they are distinguished by
  **manifest source tag**, never by reserved (§6.4). RL type-0
  (startpos) also writes 0 — the sampler separates sources first (§6.2),
  so no ambiguity.
- Trainer index validation: RL-source records must have reserved ≤7
  (hard error otherwise — corrupt/foreign shard); SL-source reserved is
  ignored.

### 5.2 Start file format and selection (deterministic, no-replacement)

One JSONL file per pool (per type, per partition). Each line:

```json
{"fen": "<full FEN or null>", "moves": ["e2e4", "e7e5"],
 "type": 2, "eval_cp": -35, "mate_n": null, "source": "lichess-eval:shard51",
 "pool_key": "<base-board hash hex>"}
```

Exactly one of `fen` / `moves`-from-startpos styles per line is
*interpreted* as: start from `fen` if present (RESET-tagged, §5.3),
else `position startpos` + replay `moves`. Lines with both: `fen` is the
*expected resulting FEN* for validation only (C++ asserts equality after
replay; mismatch ⇒ line rejected at load, counted, not silently played).

- **Selection lives in Python.** The orchestrator's pool manager
  (`python/chessgo/rl_pools.py`, new) owns per-type cursors persisted in
  the session manifest (`start_cursors: {type: count_consumed}`).
  Per generation and per type it *materializes* a per-worker starts file
  containing exactly `games_for_this_worker` entries (sampled without
  replacement from the pool, cursor advanced, persisted atomically with
  the generation's manifest publish). C++ merely consumes entry
  `gameIndex` within its worker run. This gives campaign-wide
  no-replacement + resumability without cross-process state in C++.
- Probe/games use the same mechanism (probe starts drawn from the same
  pools, cursors advanced — probe games are gen-0 seeds when accepted,
  §10.1, so consuming starts for them is correct, not waste).
- Colour balance: self-play is one net both sides, so "balance" = the
  pool itself is built 50/50 side-to-move per type (pool builder enforces;
  builder reports parity). For match/eval starts (§9.2) colour-swapped
  pairs already exist in `chessgo-match` semantics.

### 5.3 C++ start loading (`cpp/include/chessgo/starts.hpp` new, or extend `game.hpp`)

```text
struct StartPosition { Game game; int type; std::string fen; };
std::vector<StartPosition> loadStarts(path);  // throws on malformed file
```

- For `moves` lines: default `Game`, `playUci` each move; any illegal
  move ⇒ throw at load (fail fast, pools are pre-validated artifacts).
- For `fen` lines: `Game(fen)` (existing validation). Tag RESET in
  sidecar (§5.4) — repetition history starts empty, halfmove from FEN.
  Pool-builder rules (§9.4) restrict RESET lines to fifty-insensitive
  uses.
- Terminal starts (mate/stalemate/draw on load) ⇒ rejected at load with
  count reported (playSelfPlayGame already breaks on terminal-before-move).
- `playSelfPlayGame(evaluator, config, gameId, gameSeed, result,
  const Game* startGame = nullptr)`: when provided, use it instead of
  default `Game`; `mcts.reset(game.board())` unchanged (history carried
  by board per §4.1 precondition). `runSelfPlay` iterates
  `config.startPositions[gameIndex]` when the vector is non-empty
  (size must equal `config.games` if provided — hard error otherwise).
- SelfPlayConfig additions: `std::vector<Game> starts; int startType=0;
  int noisePlies = INT_MAX;` (Dirichlet only while `ply < noisePlies`).
- Match: `MatchConfig.startsFile` (path) + shared loader; pair `i`
  (games 2i, 2i+1 colour-swapped) both load `starts[i % starts.size()]`
  (pools sized ≥ pairs; loader hard-errors if exhausted — no silent
  reuse). `MatchGameResult` gains `startType`? Keep minimal: sidecar-free
  details JSON already carries opening seed; add `startIndex` to details
  via match_main output if trivially available, else omit (eval pools are
  held-out by construction, §9.4).

### 5.4 Self-play loop changes (`cpp/src/selfplay.cpp`, CLI, bridge)

Per game, exploration from `(type, ply)` — parameters arrive via CLI
worker spec (Python launches **per-type worker batches**, §8.1), so C++
needs only `noisePlies` + existing fields:

| Type | tempPlies | temperature | Dirichlet ε | noisePlies |
|---|---|---|---|---|
| 0 startpos | 20 | 1.0 | 0.25 | ∞ (all plies, legacy) |
| 1 opening (post-prefix) | 0 | — | 0.10 | 6 |
| 2 sharp / 3 worse / 4 conversion / 5 endgame / 6 history (clean copies) | 0 | — | 0 (`useNoise=false`) | 0 |
| 2–6 exploratory copies (20% of those types' games) | 8 | 0.8 | 0 | 0 |
| 7 phaseB | 0 | — | 0 | 0 |

Exploratory copies are *different pool entries* (pool manager flags
`explore:true` per assigned start in the worker starts file — add
optional `"explore": true` line field; C++ per-game temp override =
`explore ? 8 : config.temperaturePlies`, temp 0.8). Root noise is never
applied on types 2–7 (targets stay clean; exploration is move sampling
from clean-search visits only).

Sidecar additions: `startType`, `startIndex` (line index in worker file),
`startSource` (the line's `source` string or pool name), `resetClock`
(bool). Summary JSON gains per-type counters only if bridge needs them —
orchestrator already re-derives mixes from sidecars (§2.1), so sidecar
fields suffice; keep worker summary schema unchanged.

CLI (`selfplay_main.cpp`): `--starts-file PATH`, `--start-type N`,
`--noise-plies N`, `--explore-temp-plies N` (default -1 = unused),
`--explore-temperature F`. `selfplay_bridge.SelfPlayWorkerSpec` gains
matching fields (defaults preserve current command output for existing
tests — assert exact command in `test_selfplay_bridge`-style tests if any).

---

## 6. Python training data path: reservoir, quotas, loss weighting

### 6.1 SL reservoir seeding (orchestrator, fresh-init only)

- Config: `state.sl_seed_dir` (dir of existing SL `.cgr` shards),
  `state.sl_seed_max_positions` (default 1,000,000), optional
  `state.sl_targeted_dir` (targeted-set shards, §9.4).
- In `_restore_or_initialise` fresh branch only (after replay buffer
  creation), call `_seed_sl_reservoir()`:
  - Compute `seed_id = sha256(sorted[(name,size,crc32)…])` over seed dirs.
  - If manifest/state already records this `seed_id` (resume), skip —
    seeding is idempotent; restored pools come from the manifest anyway.
  - Copy (not symlink — portability across Kaggle/HF restore) selected
    shards into `work_dir/replay/` until the position cap, register in
    replay buffer + `shard_meta` with `source="sl-general"|"sl-targeted"`,
    `pool_epoch=1`. Shard selection: deterministic order (sorted names,
    round-robin across files to avoid single-game-type bias), stop at cap.
  - Held-out SL validation slice (§9.4) is *excluded by hash before
    selection* — builder guarantees disjointness; seeder asserts no
    overlap via manifest-recorded held-out hash set file if provided.
- Seeded SL positions **never** count toward `new_positions`/step
  accounting (§6.5). First training generation's steps come from real
  gen-1 RL positions (+ probe gen-0, §10.1) only.

### 6.2 Quota sampler (new `python/chessgo/quota_sampler.py`)

Class `QuotaReplaySampler` with the `ReplayBuffer.sample_batch(size,
rng)` signature (so `Trainer.train_steps` is untouched) plus:

- Construction: `QuotaReplaySampler(shards=[ShardRef(path, source,
  pool_epoch)], quotas={...}, recent_fraction=0.6, recent_generations=4)`
  where `shards` come from the session manifest (source-tagged).
  Builds per-`(source, startType)` generation-sorted index arrays
  (record refs = (shard_idx, local_idx); generation from shard header —
  all records in a shard share the header generation by construction).
- `sample_batch(size, rng)`: exact quotas ±1 via largest-remainder:
  SL-general 14%, SL-targeted 6%, RL types {0:24, 1:16, 2:12, 3:8, 4:8,
  5:8, 6:4}% of batch (i.e. RL 80% split 30/20/15/10/10/10/5).
  All fractions are config fields (§11) — never hard-coded.
  Within RL type t at training generation g: recent bucket = last 4
  distinct generations *of that type* present in the pool (incl. current
  generation's shards if already added); older = rest. Split 60/40 by
  largest remainder; empty older ⇒ 100% recent; empty recent ⇒ 100%
  older (quota preserved, logged in `last_batch_stats`); type totally
  empty ⇒ deficit redistributed ∝ other RL quotas (logged); SL deficit
  ⇒ `RuntimeError` (hard fail by design).
  Sampling within a bucket: with replacement (rng.choice with
  replacement across passes) — batch sampling is with-replacement;
  no-replacement applies to *start selection* only (§5.2).
- Returns current keys **plus** `"source"` (int8: 0=rl, 1=sl-general,
  2=sl-targeted), `"reserved"` (startType), `"start_type"` alias.
  `last_batch_stats`: achieved counts per (source,type), deficits,
  recent/older fills — orchestrator logs per generation (extend
  `_aggregate_train_metrics` mean keys or generation report).
- `total_positions` property = RL positions only (step accounting);
  `sl_positions` separate. RL-pool trimming at
  `state.max_replay_positions` drops oldest **RL** shards only;
  SL reservoir is never trimmed by the RL cap (separate cap at seed time).
- Unit tests: exact quota counts at batch sizes 512/100/7 (largest
  remainder), empty-bucket renormalization, forced type deficit
  redistribution, SL deficit raises, resume rebuild yields identical
  index counts, per-type recency windows incl. sparse type-7.

### 6.3 Loss weighting by source (trainer)

- `TrainConfig.sl_value_weight: float = 1.0` (new; validated [0,1] in
  `config.py:validate_config`; enters config hash automatically;
  campaign sets 0.0; `train_sl.py` path never sets it ⇒ SL training
  unchanged).
- `compute_losses(..., sl_value_weight=1.0, source: Tensor|None=None)`:
  after computing adjudicated weights, multiply rows where
  `source∈{1,2}` by `sl_value_weight`. Normalization stays
  `value_weight_sum` (existing) ⇒ with weight 0, SL rows contribute
  exactly 0 to value loss/accuracy (test: targeted-SL-only batch ⇒
  value grad zero, policy grad non-zero; all-SL batch ⇒ value_loss 0.0
  via clamp guard, no NaN).
- Policy loss stays unweighted (campaign weights are 1.0 for all sources;
  do not invent per-source policy weights in this campaign).
- `_batch_tensors` forwards `"source"` when present; `_forward_losses`
  passes `cfg.sl_value_weight`. `_aux_metrics`: add
  `sl_fraction`, `history_plane_nonzero_fraction` (batch planes
  17/18/19 any-nonzero share — cheap numpy check pre-tensor, guards the
  unmasking actually trains those planes).

### 6.4 Manifest provenance + epoch/quarantine

- `shard_meta` entries gain `source` (`rl|sl-general|sl-targeted`) and
  `pool_epoch`. The publish tuple in `_build_manifest_and_uploads`
  (~line 1105) must include both keys (they persist only if listed).
- Restore: entries are re-added with their manifest source; entries
  with `pool_epoch` absent/0 **and** source `rl` in a campaign manifest
  (`pool_epoch≥1` at top level) are **quarantined**: skipped from the
  sampler, logged with count, left in place (never silently relabelled
  as type-0). Pre-campaign SL seed shards enter *only* via §6.1 seeding
  (fresh explicit tagging), never by directory scan.
- Top-level manifest gains `pool_epoch` + `rl_design: "v3"` markers;
  state format check stays `STATE_FORMAT` (additive fields only).

### 6.5 Step accounting (no SL inflation)

`training_steps_for_generation` itself is unchanged. Orchestrator passes
`new_positions` = RL shard records added this generation (§2.1 already
does this) **plus**, exactly once at the first training generation,
probe-seeded RL positions if the probe seeded gen 0 (§10.1: probe
records carry generation 0 and are added at seed time but counted in
that generation's `new_positions`, then never again). SL reservoir adds
0. `_run_training` caps steps at `target_global_steps` (§8.3).

---

## 7. Numbering note

Sections 8 (orchestrator), 9 (pools/harnesses), and 10 (probe/gates/
Phase B/cost/runbook) follow; §7 is intentionally left as a placeholder
so cross-references from the critic rounds (§8.1, §9.3, §10.2 …) in
earlier drafts remain unambiguous.

## 8. Orchestrator changes

### 8.1 Per-type self-play (`_run_selfplay`)

Replace the single uniform spec call with a loop over the config's
per-type games table (`selfplay.games_by_type`, §11): for each type with
games>0, materialize worker starts files (§5.2), build specs with that
type's visits/temp/noise params (per-type visits table in config;
defaults: all 256 except types raised by probe L2), run workers
(concurrency across types is sequential batches — GPU is filled by
`concurrent_games` within workers; note wall-time logging per type).
Aggregate sidecar mixes **per type** into the generation report
(`byType: {2: {games, positions, matePct, capPct, …}}`) — probe metrics
(§10.1) reuse exactly this aggregation. Output dir per generation must
not pre-exist (existing guard) — per-type subdirs `gen_XXXX/type_N/`.

Phase-B generations (§10.3): `_run_selfplay_phaseb(generation)` — same
loop shape, one type (7), opponent-evaluator binary mode (§9.3).

### 8.2 Inference-server model registration (anchor + masks)

`_start_inference_server`: register latest(0), **anchor(1)** = frozen
dec23 checkpoint (config `eval.anchor_checkpoint` path; required when
gates mode is rl_v3), champion(2). After each registration apply
`checkpoint_mask.mask_for_checkpoint(path)` via `set_zero_planes`.
Anchor file is downloaded/copied into work dir at restore (path from
config, may be a Kaggle input path read-only — copy for uniformity).
Champion promotion logic unchanged (object swap), anchor never changes.

### 8.3 Stop-by-steps + step-capped final generation

- New `SessionConfig.target_global_steps: int = 0` (0 = legacy
  max_generations behaviour, all existing configs/tests unaffected).
- `_run_training`: `steps = min(steps, target - trainer.global_step)`
  when target>0. `_run_generation`/`run` loop: break with
  `stop_reason="target_steps"` after publishing the generation in which
  `global_step` reaches target. Gate looks (§10.2) fire inside
  `_run_generation` after training when `global_step` crosses each
  threshold (checked against persisted `last_look_step` in manifest/
  run state so resuming mid-campaign doesn't re-fire or skip looks).

### 8.4 Eval overhaul behind a mode flag

`EvalSettings.gates_mode: str = "legacy"` (default preserves current
SPRT behaviour + all existing tests). `"rl_v3"` builds the §10.2 gate
runner (`python/chessgo/gates.py`, orchestrated from a new
`_run_gates(generation, look_index)` method) and **skips** the legacy
vs-random/vs-champion blocks in that mode. Legacy path code stays
untouched otherwise.

---

## 9. Pools, suites, and engine harnesses

### 9.1 Pool builder (`python/scripts/build_rl_pools.py`, new)

One offline script (run on laptop/Kaggle CPU, outputs JSONL pools +
a `pools_manifest.json` with counts, source/license records, hash
partition ranges, parity checks, capacity table). Inputs:

- **Labelled pool sample**: from `Lichess/chess-position-evaluations`
  (HF, CC0 — record revision in manifest). Required columns vary by
  dataset revision — builder must inspect and map: FEN (with side/
  castling/ep; counters may be `0 1` — treated RESET, §5.3), eval
  (cp or mate, White-perspective ⇒ flip for Black-to-move; store pawns),
  best line (first UCI = best move). Filter/stream, do not download all.
- **SL shards**: existing recovered `.cgr` shards (input dir param;
  the 7M-position pool from the prior Kaggle run / HF revision) — used
  (a) as the SL reservoir seed (§6.1), (b) source for targeted sets and
  conversion/sharp start *candidates* (FENs decoded from planes is NOT
  allowed — Python never re-encodes; builder reads FENs from the
  labelled pool directly, and cross-checks shard membership by hash of
  the *source* FEN list the importer used, recorded in its manifest).
- **Opening lines**: `configs/opening_lines.json` (author ~80–120 UCI
  lines, 6–16 plies, ECO-diverse: e4/d4/c4/Nf3 families, Sicilian,
  French, Caro-Kann, Scandinavian, KID, Grünfeld-adjacent structures,
  London + London anti-lines, English). Builder expands each line into
  both-colour-counted entries (prefix parity is what it is — parity
  report required, target 40–60% Black-to-move across the type).
- **Procedural endgames**: generated legal FENs (K+P v K opposition/
  races incl. rook-pawn corner cases, KR v KP, KQ v K, KR v KR,
  KRR v K, queens-off king-activation sketches) with counters `0 1`,
  validated by construction + a chess library in the builder (builder
  may use python-chess *offline* for generation/validation only —
  runtime paths never derive legality in Python; generated FENs are
  re-validated by C++ `boardFromFen` at load).
- **Legal-history starts**: UCI sequences from startpos (quiet knight/
  bishop shuffles to reach halfmove 80–99 without threefold firing;
  one-cycle and two-cycle repetition setups ending at twofold-present;
  fifty-move defence/conversion sketches). Sequences are hand templates
  + seeded random quiet-move walks validated by replay in `Game`
  (builder shells to a tiny validation mode? Simpler: builder validates
  with python-chess offline, C++ re-validates at load — mismatch =
  load error, by design §5.3).
- **Targeted distillation sets** (SL-format rows): categories via FEN
  heuristics + eval fields (hanging piece: opponent capture available
  winning material & only-move saves it per SF best-line field;
  king-safety: uncastled king + ≥2 enemy pieces in king zone;
  conversion: mate_n ≤ 15 or eval ≥ +3; defence: eval ∈ [−1.2,−0.3]
  pawns). Builder emits *start lines* for these categories; converting
  them to SL rows reuses the **existing** `chessgo-slimport` FEN-TSV
  path (out of scope to change) — builder outputs TSVs, operator runs
  slimport into `sl-targeted/` shards. Dedup/partition by base-board
  hash (§9.4) across *all* outputs.

### 9.2 Match/eval starts

`chessgo-match` gains `--starts-file` (§5.3). Eval pool file (held-out
partition) mixes types in §4 proportions + startpos; pairs share a start
(colour-swap existing semantics). `match_runner.MatchSettings` gains
`starts_file: str|None`; `opening_plies` kept for legacy mode.

### 9.3 Engine harnesses (`python/chessgo/uci_client.py` extraction + `python/chessgo/engine_harness.py`)

- Extract `UciClient` from `ui_server.py` into `uci_client.py` verbatim
  (generic parts); `ui_server` imports it back (keep `UciClient` name
  importable from `ui_server` for existing tests). Add generic helpers:
  `set_option(name,value)`, `go_nodes(n) -> (bestmove, info_lines)`,
  `go_depth(d)`, `analyse(fen_or_moves, nodes|depth) -> {bestmove,
  score_cp|mate}` parsing `info … score cp X|mate Y … bestmove`.
  Chessgo-specific extension calls (`legalmoves` etc.) stay in
  `ui_server` subclass/wrapper.
- Candidate side in all Python harnesses = `chessgo-uci --evaluator
  neural` subprocess connected to the session inference server
  (same pattern as `play_uci.py`; stdout is pure UCI, logs to stderr).
  Visits via UCI `go nodes N` is **not** MCTS visits for chessgo-uci —
  check `chessgo-uci` option surface at implementation time
  (`--visits` CLI / per-move settings in `uci_main.cpp`); the harness
  must set candidate search budget by whatever mechanism chessgo-uci
  actually exposes and *record it in results JSON*. (UI uses
  `engine.go(nodes=visits)` at ui_server ~929 against chessgo-uci, so a
  nodes-mapped budget exists — verify semantics, don't assume.)
- Harnesses:
  1. `run_sf_diagnostic(...)`: candidate vs frozen SF (separate process,
     Threads/Hash/nodes set via UCI), colour-balanced games from eval
     starts, returns W/D/L + Wilson intervals. Games are eval-only.
  2. `run_move_choice_suite(...)`: per position — candidate bestmove
     @200 budget vs suite's stored SF bestmove (precomputed by builder
     with SF at fixed nodes/depth, recorded in suite file; suites are
     pass/fail on move match: exact bestmove OR SF-regret ≤ threshold
     stored per position — builder records `acceptable_moves`).
     Positions given as (fen|moves) so history is exact.
  3. `run_conversion_played(...)`: candidate both sides from conversion
     starts, greedy, per-start ply cap `2·mateNplies+12`, success =
     originally-winning side mates (§10.2). Terminal detection via
     chessgo-uci `status` extension each ply (candidate engine only).
  4. SF calibration (§10.3) reuses (1) with dec23 as candidate
     (masked serving: play_uci/inference registration must apply
     `checkpoint_mask` — dec23 has no metadata key ⇒ legacy mask).
- Phase-B *training* games are C++ (§10.3): learner evaluator = neural
  client (latest), opponent evaluator = neural client (champion model
  id) in a new `playVsOpponentGame` in `selfplay.cpp` (two MCTS trees;
  learner tree `bestMove`/proven ranking chooses learner moves and
  records learner-side positions only; opponent tree searches with its
  own evaluator and plays `bestMove`). **Stockfish-as-training-opponent
  operator is explicitly NOT in v1** (no C++ UCI evaluator exists;
  verified §2.7): SF is diagnostics-only in Phase A/B-v1. If later
  wanted, it's a separate `UciEngineEvaluator` project — record as such.

### 9.4 Hash partitions and capacities

Base-board key: piece placement + side-to-move + castling + ep-target
(normalized FEN fields 1–4), SHA256 hex; bucket = int(hash[:8]) % 10000
mapped to ranges in `pools_manifest.json` (reservoir / targeted per
category / starts per type incl. type-7 / suite-dev / suite-heldout /
eval-heldout / SL-heldout-val / ECE). Builder asserts pairwise
disjointness across all files (base-board level — history variants of
one board share a bucket by construction). Capacities: each pool sized
≥ planned campaign draws (starts: per-type total games planned in
§10.4 cost model ×1.2 headroom; suites fixed sizes §10.2). Builder
prints the capacity table; campaign freeze requires confirmed headroom.

---

## 10. Probe, gates, Phase B, cost, runbook

### 10.1 Probe (admission test, before gen 1)

Run via `python/scripts/rl_probe.py` (new; reuses orchestrator pieces:
inference server with masked dec23 registered, bridge workers, starts
from pools, sidecar aggregation). Settings = frozen campaign config.

- 700 games @256 visits: 100/type × types 0–6 (type 7 excluded).
- Report per type (denominators: started games unless stated):
  mate%, decided%, cap%, draw-reason mix, repetition-before-ply-30 %,
  avg plies, decisive-row fraction (rows in mate-finished games / all
  rows, cluster-bootstrapped **by game** within type), median mating
  plies (mate-finished games of that type).
- **Gates:** mate% conversion ≥45% AND endgame ≥45% (separately);
  decided% sharp ≥20%, worse/history/opening/startpos ≥15%;
  overall decisive rows ≥25%; cap% ≤30% each type (≤15%
  conversion/endgame/history); repetition<30ply ≤10%/type;
  median mating plies ≤40 (conversion+endgame); cost gate §10.4.
- **Fallbacks:** L1 (share-table change only; probe games remain valid
  gen-0 seeds) allowed *only* if the sole miss is overall decisive-row
  fraction and the reweighted projection (new row shares × per-type
  decisive-row rates, game-cluster bootstrap 10k resamples) LB ≥25%.
  Per-type mate/decided misses ⇒ L2 (raise that type to 384 visits;
  reprobe that type 100 games; discard its old probe games) or L3
  (closer-mate subrange within the same pre-registered partition;
  reprobe affected types). Safety misses (cap/repetition/cost) ⇒ fix
  and full reprobe. On pass with unchanged settings, probe shards seed
  gen 0 (generation field 0; pool manager marks them consumed).
- Probe games are otherwise discarded (never trained on if settings changed).

### 10.2 Gates at looks (steps 2400/4800/7200/9600/12000)

Implemented in `python/chessgo/gates.py`; called from
`SessionRunner._run_gates` when `gates_mode="rl_v3"`. One frozen table:

| Gate | Protocol | Pass rule | α / multiplicity |
|---|---|---|---|
| Champion | 200 colour-pairs @256v, held-out eval starts, `chessgo-match` | pair-mean ≥0.56 AND two-sided 98% paired-bootstrap LB >0.50 | per-look α=.01; 5 looks Bonferroni family .05 |
| Anchor | 200 pairs vs frozen dec23 (masked, §8.2) | one-sided 99% bootstrap LB ≥0.43 | same family |
| Suites non-reg | 5 hard suites ×400 pos (200W/200B), candidate @200v move-choice | no suite: point drop >5pts vs baseline, AND exact-McNemar regression raw p>0.002 (Bonferroni 25) | family .05 campaign-wide |
| ECE | fixed 4000-FEN set, direct value inference | ECE ≤0.08 AND ≤baseline+0.03 (cluster bootstrap CI reported) | point gate, disclosed |
| Ship (final only) | + primary improvement + conversion-played | ≥3 of {tactics,king-safety,conversion,defence} ≥+10pts, those Holm(4)≤0.05; conversion mate%≥80% & median-diff ≤+4 | Holm family 4, final look |

Precise statistical procedure (no implementer discretion):

- Pair bootstrap: resample 200 colour-pairs with replacement (seed
  `20261219+look_idx`), 10,000 resamples, percentile intervals on
  pair-mean score (pair score = mean of its 2 game scores ∈{0,.5,1}
  per-game → pair-mean ∈[0,1] scale as in §2.7). Champion LB98 =
  1st percentile of the two-sided 98% interval (1st/99th percentiles);
  anchor LB99 one-sided = 1st percentile. Report both bounds + SE.
- Disclosed approximate power (pair sd 0.35, SE≈0.0247): champion true
  .59≈89%, .57≈66%, .55≈34%; anchor true .50≈69%, .47≈24%, .44≈3%.
  Point-drop rule false-hold: per suite-look ~0.1–3.2% (discordance
  q∈[0.1,0.3]); cumulative ≥1 noise hold over campaign possible —
  semantics: interim = **hold this look, keep training**; final-look
  failure = conservative ship denial. Ship power overall ≈45% at
  illustrative effects [.89·.69·.90·.95·.90·.95] — disclosed, accepted.
- McNemar: exact binomial one-sided on discordant pairs (b,c counts
  reported). Holm: standard step-down over the named family.
- Suites file format: JSONL `{suite, fen|null, moves[], color,
  category, acceptable_moves[], sf_cp_pawns|null, sf_mate_n|null}`.
  n=400/suite: tactics (incl. #5 subcategory 60 flagged),
  king-safety (incl. #7 subcategory 60), conversion, defence, rules.
  Opening-regret suite n=200 is **report-only** (not in any family).
- ECE set construction (§11 minors folded): FENs with counters admitted
  as-is (repetition = first-occurrence convention, documented per item);
  counter-less sources must be UCI-replay-synthesized prefixed
  positions (exact clocks/history via C++ encoder state) — builder
  records `construction: fen|replay` per item and counts in manifest;
  terminal positions (mate/stalemate/halfmove≥100) excluded; bins =
  10 equal-width on p=(v+1)/2, deterministic merge ascending until
  count≥100 (last absorbs), ECE weighted; bootstrap clustered by
  prefix-game where applicable (1000 resamples) reported.
- Baselines (dec23, masked serving, same protocols) measured
  **pre-campaign** and frozen into the campaign report; formulas above
  reference them — no threshold is tuned after seeing candidate results.

### 10.3 Phase B state machine

States OFF → INTERLEAVE → OFF (re-entry allowed), evaluated at looks:

- **Calibration (pre-campaign):** dec23 vs SF caps descending
  {200k,100k,50k,20k,5k} nodes, 100 games/cap, stop at first cap with
  dec23 **Wilson 99% LB ≥ 0.30**; freeze cap + SF binary sha256 in
  config. None passes ⇒ 5k frozen (diagnostic + Phase-B SF-training
  still enabled at weakest cap — declared; Phase-B *training* opponent
  in v1 is the champion snapshot per §9.3, SF is diagnostic). Selection
  bias documented: LB rule is conservative for the ≥0.30 claim.
- **sf_entry:** diagnostic (100 games/look, frozen cap) upper-Wilson95
  score < 0.35 at look ≥2. **plateau_entry:** after step ≥4800, anchor
  pair-mean upper-99% < 0.54 at two consecutive looks.
- **INTERLEAVE:** every 5th generation is Phase-B (type-7 records,
  quota swap: type7 = 24% of batch replacing type0's share exactly,
  types1–6 unchanged; §6.2). Type-7 recency by Phase-B *occurrences*
  (last 4 distinct Phase-B generations), empty-bucket renormalization
  per §6.2.
- **Exit:** after ≥2 Phase-B generations AND `sf_clear` (diagnostic
  LB95 ≥0.35) AND `plateau_clear` (anchor upper-99 ≥0.54, or never
  plateau-entered). `sf_clear` and `plateau_clear` are distinct gates
  (name collision resolved). Plateau clearing by negation is declared
  intentional hysteresis.
- **Cap:** Phase-B generations ≤25% of total generations (steps-aware
  count in run state). Cap reached without clearing ⇒ interleave OFF
  permanently, Phase A continues, final report marks Phase B
  incomplete / #14 unclaimed.
- Phase-B checkpoints must pass the standard §10.2 promotion gates at
  the next look to become champion.

### 10.4 Cost model and campaign sizing

Measured at probe (after 10-game warmup): neural evals/sec @256v,
trainer sec/step @512, SF sec/game @frozen cap, per-type avg plies.

```text
U        = 12000 · 512 · 0.8 / 3 = 1,638,400   (unique RL positions; steps·batch·RLshare/ratio)
G_sp     = Σ_t U·s_t/plies_t                   (s_t = RL-portion row shares; harmonic form)
E_neural = (700 probe + G_sp + 4000 gate games + 500 SF-diag games
            + ≤500 calibration games) · plies_w · 256
           + suites (2200 pos · 200v · 6) + conversion-played (100·plies·256·2)
Wall     = E_neural/rate + 12000·sec/step + SF_sec_total, +20% reserve
SF_sec   = sec/game · (500 diag + ≤500 calib + 0.5·0.25·G_sp_bound)
           (Phase-B game-count bound uses plies_t·0.8: shorter games ⇒ more games)
```

Gate: projected **wall ≤30 h on 2×T4** (=60 GPU-hours ≈ 3 weeks at
20 GPU-h/week free quota — resumable sessions are the operating mode,
not one 30 h session; Kaggle sessions are far shorter than the campaign).
Levers if over (recompute whole table each time): steps 12000→9000
(looks rescale to fractions), looks 5→4, type-0 visits 256→192
(reprobe type 0). Freeze table in campaign config comments + report.

### 10.5 Runbook (campaign)

```sh
# 0. Build (cloud/CI/Kaggle — this laptop has no toolchain per AGENTS.md)
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 1. Build pools (needs labelled-pool sample + SL shards + SF binary outside git)
python python/scripts/build_rl_pools.py --labelled <path-or-hf-revision> \
    --sl-shards <path> --out data/rl_v3_pools/

# 2. Probe (Kaggle GPU notebook or GPU workstation; dec23 masked)
python python/scripts/rl_probe.py --config configs/rl_v3_kaggle.yaml \
    --set train.init_checkpoint=/path/dec23.pt   # settings frozen after this

# 3. Baselines (suites/ECE/SF calibration on dec23) — folded into probe freeze

# 4. Campaign sessions (repeat until step 12000; state resumes automatically)
python python/scripts/run_session.py --config configs/rl_v3_kaggle.yaml \
    --set train.init_checkpoint=/path/dec23.pt \
    --set state.hf_repo=<your-private-state-repo> \
    --selfplay-bin build/chessgo-selfplay --match-bin build/chessgo-match
```

Kaggle specifics: build C++ from the repo checkout inside the notebook,
attach pools + `dec23.pt` + SF binary as a private dataset input, HF
token via Kaggle Secrets (env names §2.1), state repo private dataset.
Confirm state-repo choice with the user first (§1.3).

---

## 11. Config schema additions (Appendix A — draft YAML)

New dataclass fields (all default-preserving except mate_discount):

```yaml
# in TrainConfig (trainer.py)          default        campaign value
sl_value_weight: 1.0                   # 0.0
inference_zero_planes: []              # []  (list[int]; SL configs may set [17,18,19])
history_unmask: false                  # true  -> zero stem 17-19 at warm start

# in SessionConfig (config.py)         default        campaign value
target_global_steps: 0                 # 12000

# in SelfPlaySettings                  default        campaign value
mate_discount: 1.0                     # 1.0 (hard error otherwise)
games_by_type: {}                      # {startpos: 56, opening: 36, sharp: 28,
                                       #  worse: 18, conversion: 18, endgame: 28, history: 8}
                                       # (192/gen; frozen post-probe from record shares ÷ plies)
visits_by_type: {}                     # {} = visits for all; campaign {conversion: 256, ...} as probed
starts_dir: ""                         # pools dir (contains starts type_N.jsonl)

# in EvalSettings                      default        campaign value
mate_discount: 1.0                     # 1.0 (hard error otherwise)
gates_mode: "legacy"                   # "rl_v3"
anchor_checkpoint: ""                  # path to dec23.pt copy
look_steps: []                         # [2400, 4800, 7200, 9600, 12000]
suite_dir: ""                          # suites/*.jsonl + baselines.json
ece_file: ""                           # calibration FENs file
sf_path: ""                            # frozen Stockfish binary (outside git)
sf_sha256: ""                          # recorded at calibration
sf_nodes: 0                            # frozen cap from calibration
games_vs_champion: 400                 # pairs handled in gates.py (200 pairs)
games_vs_random: 0                     # screening block off in rl_v3 (legacy field)

# in StateSettings                     default        campaign value
pool_epoch: 0                          # 1
sl_seed_dir: ""                        # SL .cgr shards dir
sl_targeted_dir: ""                    # targeted .cgr shards dir
sl_seed_max_positions: 1000000         # reservoir cap
```

Validation additions (`validate_config`): `sl_value_weight∈[0,1]`;
`mate_discount==1.0` both settings; `games_by_type` keys ⊆ known type
names, values ≥0; `look_steps` strictly increasing ≤ target when target>0;
`inference_zero_planes` ⊆ [0, input_planes).
`TrainConfig.from_dict` drops unknown keys (old checkpoints load) —
new fields default on read; `OPTIMIZER_CONFIG_FIELDS` unchanged
(new fields are sampling/session-class).

---

## 12. Testing checklist

C++ (`cpp/tests/test_main.cpp` unity build — new test files must be
`#include`d there, and new production .cpp files added to
`chessgo_core` in `cpp/CMakeLists.txt` **and** `test_main.cpp`):

- `test_mcts.cpp`: the 10 proven-state tests in §4.1 (+ replace
  mate-discount test; CLI `--mate-discount ≠1` rejection test in
  uci/selfplay/match mains if harness allows).
- `test_encoding.cpp`: adjusted-target quantization/class tests (§4.2).
- `test_selfplay.cpp`: starts-file play (determinism by seed, type byte
  in records, no-noise types have clean targets, terminal start
  rejection), Phase-B learner-only records both colours.
- `test_match.cpp`: starts-file pair sharing + exhaustion error.
- `test_replay` (C++ side if any): reserved round-trip.

Python (pytest from repo root; torch-dependent tests may skip/fail on
this laptop's broken torch — CI/Kaggle authoritative):

- `test_replay.py`-family: reserved ≤7 accepted, >7 rejected; writer
  param round-trip; old shard (reserved=0) still reads.
- `test_quota_sampler.py` (new): §6.2 list.
- `test_trainer*`: sl_value_weight masking (policy grad ≠0, value grad
  =0 on SL rows; all-SL batch value_loss==0 finite), stem zeroing +
  output-invariance + post-step slice movement, metadata precedence.
- `test_orchestrator*`: per-type selfplay loop aggregates, SL seeding
  idempotent + not counted in steps, stop-by-steps cap, look firing
  across resume (no re-fire/skip), anchor registration+mask, legacy
  mode byte-identical behaviour (existing tests must pass unmodified
  except mate_discount 0.99→1.0 expectations).
- `test_gates.py` (new): bootstrap percentile correctness on fixtures,
  exact McNemar vs known tables, Holm step-down, ECE merge rule,
  Phase-B state machine transitions (entry/exit/min-duration/cap).
- `test_state_config.py`: new fields defaults/validation/hash sensitivity.
- Run: `python -m pytest python/tests -q` (expect the 2 known
  real-binary skips without env-pointed binaries), C++ via CI/cloud
  `tools/ce_runner.py` per `AGENTS.md` during development.

---

## 13. Weakness traceability, risks, acceptance

| # | Weakness | Mechanism | Gate |
|---|---|---|---|
| 1 | tempo waste | SF-target SL replay + opening starts | opening-regret report (indirect) |
| 2 | castling/king safety | king-safety starts (noise-free quick punishment) + targeted sets | hard suite |
| 3 | hanging pawn | noise-free sharp targets @256v see captures | hard suite (tactics) |
| 4 | queen shuffles | repetition-aware inputs + clean targets | rules/repetition report |
| 5 | pawn-push kick | targeted pawn-exposure positions | tactics subcategory (partial) |
| 6 | loops | unmasked repetition planes, proven ordering | rules suite + loop stats |
| 7 | enemy outpost | sharp pool eval swings | king-safety subcategory (partial) |
| 8 | passive EG king | queens-off endgame starts (record quota) | conversion suite |
| 9 | conversion speed | proven min-dist + mate≤15 starts | conversion-played ship gate |
| 10 | as Black | 50/50 pools, colour-paired matches, suites 200B | per-colour reports (no hard gate — declared) |
| 11 | opening variety | ECO line pool + SL replay | diversity metric + opening report (partial) |
| 12 | sharp middlegames | 15% noise-free tactical pool | decided% probe + suites |
| 13 | defence when worse | drawable-worse starts (draw>loss gradient) | defence suite (hard) |
| 14 | strong opponents | Phase B interleaved training + SF diagnostics | SF diagnostic trigger/exit |
| 15 | rules edge cases | terminals already correct in C++; legal-history starts | rules suite (hard, non-reg only) |

**Risks & mitigations:** catastrophic forgetting (SL quota + low LR +
anchor/ECE/policy-loss bands + champion rollback); mate-only signal
degeneracy (probe gates §10.1 — campaign does not start on a degenerate
signal); proof bugs (parametric history tests gate the feature);
quota sampler defects (forced-deficit tests + per-gen achieved-share
logging); cost overrun (probe-measured gate + levers + kill-switch:
two consecutive generations missing probe projection by >50% ⇒ stop,
publish, replan); strict-resume breakage (freeze code/config post-probe;
new fields default-preserving; pool epoch quarantine).

**Acceptance (ship):** §10.2 final-look criteria all pass. Anything
less is reported as exactly which gate failed — SL-only v3 remains a
legitimate final answer if RL does not ship (SL-only v3 remains a valid
fallback).

**Out of scope / deferred (explicit):** Stockfish-as-training-opponent
in C++ (needs a UCI evaluator; §9.3); Syzygy tablebases (SF mate labels
+ solvable-start restriction instead; revisit only if conversion gate
fails); exact-DTM exploration beyond witness distances; per-source
policy weighting; changing replay record size/layout; touching
`SLDataset`/`train_sl.py` behaviour; pushing any model to Hugging Face
(public) — session state goes to the private repo only, pending user
confirmation (§1.3).
