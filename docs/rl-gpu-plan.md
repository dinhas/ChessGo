# GPU RL plan — SL (Stockfish) → self-play fine-tuning

Serious, gated plan. Nothing here is "train and hope": each stage has a
measurement gate before the next stage's compute is spent.

## 0. Diagnosis this plan is built on

From the first Lichess games (vs 2149–2954 bots, all losses by mate):

- Bot reaches equal material for 10–19 moves, then loses a queen/piece to a
  1–3 ply tactic (defender removed, back-rank mate undefended), then grabs
  pawns while getting mated. It has **never had a winning position**, so the
  first problem is tactical competence, not conversion.
- Human-move SL (`models/best.pt`, 64×6, 4.95M positions seen once) imitates
  elite humans in quiet positions but was never taught *why* alternatives
  lose. Stockfish-labelled targets fix exactly that.

## 1. Reward system (spec — implemented)

Self-play in this codebase is already mate-only by construction
(`cpp/src/selfplay.cpp`): no resignation, no eval adjudication. A game is
decisive **only** by checkmate; stalemate/repetition/fifty-move/insufficient
material are draws; hitting `max_plies` is an adjudicated draw whose value
target is ignored by the trainer (`train.adjudicated_value_weight: 0.0` —
policy visits from those games still train).

On top of that outcome reward, terminal values back up **undiscounted**
(pure ±1/0). Mate ordering is lexicographic **proven-state** ordering inside
MCTS (RL v3 design, `docs/rl-v3-design.md` §4 — supersedes the former scalar
mate-discount shaping):

- Shortest proven mate beats everything (proven beats unproven regardless of
  scalar Q); proven draws beat unproven lines; provably-losing moves are
  never selected while a DRAW/UNKNOWN alternative exists; when every move
  loses provably, the longest-delaying defence is chosen.
- Policy targets in replay records come from the same proof-adjusted support
  (`makeAdjustedPolicyTarget`): all mass on the shortest proven mates, else
  proven draws, else unproven visits.
- The scalar `mate_discount` is removed: session configs require `1.0`
  (hard error otherwise) and the C++ `--mate-discount` flags accept only
  `1.0` as a deprecated no-op.

Record format and checkpoint format are **unchanged**: records still carry
ternary outcome values; the discount lives purely in search.

## 2. Hardware layout (CPU and GPU both first-class)

| Role | 2×GPU (Kaggle free tier) | 1×GPU | CPU only |
|---|---|---|---|
| Trainer | `cuda:0` | `cuda:0` | `cpu` |
| Inference (self-play/eval) | `cuda:1` | `cuda:0` (shared; loop is sequential per generation) | `cpu` |

Same code paths everywhere; device-conditional optimizations only:

- **Trainer (CUDA):** TF32 matmul/cuDNN + autotuning enabled in
  `Trainer.__init__`; FP16 autocast when `train.amp` (already supported).
- **Inference (CUDA):** FP16 autocast when amp enabled; packed planes are
  expanded **on-device** via the byte LUT (32× less host→device traffic);
  checkpoints load `channels_last` for cuDNN. `play_uci.py --amp` now
  defaults on (gated to CUDA inside the server, so CPU play is unchanged).
- **CPU:** `torch.set_num_threads` only on the CPU path (existing);
  `contiguous` memory format remains the measured laptop choice; BF16
  autocast remains opt-in (`cpu_bf16`).

Configs: `configs/sl_kaggle_gpu.yaml`, `configs/rl_kaggle_gpu.yaml`.
CPU fallbacks remain `configs/sl_kaggle_cpu.yaml` / `configs/mini_smoke.yaml`
(+ `--set device=cpu`-style overrides). One GPU: add
`--set inference_device=cuda:0`.

## 3. Stage S1 — SL on Stockfish-labelled positions

Dataset choice: **Lichess `chess-position-evaluations`** (Kaggle:
`lichess/chess-evaluations`, CC0; 416M unique positions, Stockfish-labelled).
Conversion to the importer's FEN-TSV format (`chessgo-slimport --format fen`):
`FEN \t best_move_uci \t value \t [move:weight,…] \t [game_key]`.

Sampling spec for the first pool (~5M positions):

- Filter `depth >= 20`; one row per FEN (best line = first UCI token of
  `line`); stream/sample parquet shards — do **not** download all 44 GB.
- Value: `cp:` from side-to-move perspective (source cp is White-perspective:
  negate for Black to move; `mate` rows → ±1 by the same flip). Importer
  buckets cp→WDL at `--cp-win-threshold` (default 100).
- FENs lack move counters: append ` 0 1`.
- Oversample (repeat or reserve pool fraction): positions with a forced mate
  nearby (`mate` column set) and tactical one-move-saves-piece positions —
  the two measured weaknesses. Exact fractions set when the converter is
  written; keep the bulk general positions.
- Splits: by FEN hash unless a game key exists (documented leakage caveat).

Run path: sample → TSV → `chessgo-slimport --format fen` → shards →
`configs/sl_kaggle_gpu.yaml` — the upgraded GPU run already in flight:
96ch×8 blocks (1.62M params), 3 epochs over the ~7M Stockfish pool
(~20.8M presentations), bs512, AdamW 1.5e-3→0, FP16. Its checkpoint shape
(96×8/emb32/val32×128) is what `rl_kaggle_gpu.yaml` must match.
First run `--benchmark-steps 20` to verify throughput before committing.

**Gate G1:** build the fixed diagnostic suites (mate-in-1/2/3 attack *and*
defence; only-move-saves-piece) and record the current human-SL checkpoint's
scores as baseline. SL-Stockfish must beat baseline on both suites before RL.

## 4. Stage S2 — self-play probe (cheap, no training)

From the S1 checkpoint, play a small batch (e.g. 32–64 games at
`rl_kaggle_gpu` selfplay settings, `--no-shards` or throwaway dir) and read
the sidecar/JSON stats: **checkmate %**, adjudicated %, draws, positions/sec.

Decision rule:

- Checkmates healthy (≳30% of games) → mates are frequent enough; proceed
  to S3 directly.
- Checkmates rare → **curriculum phase first**: add start-position support
  to `chessgo-selfplay` (FEN file + per-game selection by seed + mixture
  fraction plumbed through `selfplay_bridge`/session config), seed ~20%
  of games from mate-in-N / won-endgame FENs, re-probe. This is a separate
  reviewed change, not smuggled into S3.

## 5. Stage S3 — RL generations (`run_session.py`, GPU config)

- Warm start: `--set train.init_checkpoint=<S1 best.pt>` (weights-only;
  model shapes must match `rl_kaggle_gpu` — 96×8/emb32/val32×128).
- Generations: 4 workers × 16 games, 8 concurrent games/worker, 256 visits,
  batch 4 leaves/game (GPU filled by concurrency, not intra-game width),
  temperature 20 plies, undiscounted terminals with proven-state ordering
  (`mate_discount 1.0`, `max_plies 512`).
- Training per generation: replay-ratio dynamic steps, recent/older mix
  (0.6 recent), AdamW LR 3e-4 → 3e-5 over 60k steps, bs512 FP16.
- Promotion/eval every 5 generations: vs-random sanity (20 games) and
  vs-champion SPRT (H1 55%, α=β=0.05, ≤200 games) at 256 visits with the
  same proven-state ordering. **The champion gate is the anti-forgetting rollback:**
  a generation that regresses does not replace the champion checkpoint.
- State publishing every 2 generations (HF manifest = single commit point);
  resume continues schedule from `global_step` (fresh session required once
  for the new `mate_discount` config fields — config hash changes).

**Gate G3 (per promotion):** SPRT accepts candidate **and** diagnostic
suites (G1) do not regress. Ship whichever checkpoint wins; SL-only is a
legitimate final answer if RL does not beat it.

## 6. Stage S4 — deployment

- GPU machine: `play_uci.py --device cuda --batch 32` (amp on by default,
  undiscounted terminals + proven-state ordering by default).
- Laptop CPU: identical command with `--device cpu`; batch 32 measured
  ~544 nodes/5 s — play weaker opponents (1000–1800) for meaningful W/L.
- Lichess test protocol: mixed human/bot pool 1000–1800, note time control;
  judge by suite scores + rating trajectory, not single games.

## 7. Risks & mitigations

- **Catastrophic forgetting in RL** → low fine-tune LR, recent/older replay
  mix, champion SPRT gate, diagnostic-suite regression check.
- **Mate-chasing unsoundness** → reward bounded at ±1 (discount only orders
  forced mates); eval matches measure real outcomes.
- **Adjudicated-draw noise** → value weight 0 for capped games; monitor
  adjudicated % in probe (S2) — if high, raise visits/concurrency before
  raising `max_plies` (CPU/GPU time).
- **Split leakage in S1 data** → FEN-hash splits; documented, revisit with
  game keys if val metrics look implausibly good.
- **Single-GPU contention** → sequential generation loop; shared-GPU layout
  is supported and only costs wall-clock overlap that does not exist anyway.
