# Kaggle smoke-session runbook (Phase 2)

This is the operational checklist for the first real GPU session and for every
stateless session after it: restore state from Hugging Face, run generations of
self-play → train → evaluate, publish a new manifest, verify it, and stop
cleanly inside the Kaggle limits.

> **Scope note (2026-12-19, ADR-009):** the v1 plan is now
> supervised-learning-first (public data/engine labels, optional self-play RL
> fine-tuning afterwards). This runbook remains the operational guide for the
> existing self-play RL loop, optional RL fine-tuning, and the shared
> Kaggle/HF state and time-budget mechanics. SL training uses the planned
> `python/scripts/train_sl.py` with the same state/time-budget discipline; see
> `PLAN.md` Phases 3–4.

Target accelerator: **2× T4**, 4 CPU cores, ~30 GB RAM, 9 h hard session cap,
20 h/week quota (40 T4-GPU-hours). The smoke config budgets ~2 h
(`max_minutes: 110` plus finalization reserve).

## 0. One-time setup (user actions before the first session)

1. **Hugging Face repo:** create a **private dataset repo**, e.g.
   `yourname/chessgo-state` (or create it from a Kaggle cell with
   `python/chessgo/state.py`'s `create_hf_repo("yourname/chessgo-state", token=...)`).
2. **Token:** create a HF token with **write** access to that repo. In Kaggle,
   add it under **Add-ons → Secrets** as `HF_TOKEN`.
3. **Kaggle notebook settings:** choose **GPU T4 ×2** and enable **Internet**
   (needed for `git clone`, `pip`, and Hugging Face). Confirm 2×T4 access and
   the weekly quota reset time.
4. Never put the token in `configs/*.yaml`, notebook output, Git or logs.
   `run_session.py` reads `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or
   `CHESSGO_HF_TOKEN` from the environment first, then Kaggle Secrets.

Local pre-check (on the laptop or in CI, where binaries exist; on a machine
without a compiler the GitHub Actions `python-cpu` job already runs this):

```sh
python python/scripts/run_session.py --config configs/mini_smoke.yaml
```

`mini_smoke.yaml` is CPU-only, local-state, two tiny generations through the
full loop.

## 1. Session cell sequence (Kaggle)

Run the following in separate notebook cells. The build loop stays cloud-only,
but Kaggle itself provides the Linux toolchain used to compile the C++ binaries
for the session.

**Cell 1 — clone the repository** (fresh stateless clone each session):

```sh
git clone https://github.com/dinhas/ChessGo.git /kaggle/working/Chessgo
```

**Cell 2 — install Python dependencies.** Kaggle already ships CUDA PyTorch;
do not replace it with a CPU wheel. `python/requirements.txt` lists
`torch>=2.2`, `numpy>=1.26`, `PyYAML>=6.0`, `huggingface_hub>=0.23`.

```sh
pip install -q -r /kaggle/working/Chessgo/python/requirements.txt
```

**Cell 3 — build the C++ binaries** (`chessgo-selfplay`, `chessgo-match`,
`chessgo-uci`; takes well under a minute on 4 cores):

```sh
cmake -S /kaggle/working/Chessgo/cpp -B /kaggle/working/Chessgo/build \
  -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build /kaggle/working/Chessgo/build --parallel 4
```

Confirm both executables exist at `/kaggle/working/Chessgo/build/chessgo-selfplay`
and `.../chessgo-match` (this is the first place `run_session.py` looks).

**Cell 4 — run the session** from a Python cell so the secret never appears in
the notebook source or shell history and is inherited by the child process:

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
subprocess.run(
    [
        "python",
        "/kaggle/working/Chessgo/python/scripts/run_session.py",
        "--config", "/kaggle/working/Chessgo/configs/kaggle_smoke.yaml",
        "--work-dir", "/kaggle/working/chessgo",
        "--hf-repo", "yourname/chessgo-state",
    ],
    check=True,
    cwd="/kaggle/working/Chessgo",
)
```

Alternatively, if `state.hf_repo` is filled in a private copy of the config or
`CHESSGO_HF_REPO` is exported, `--hf-repo` can be omitted. `--hf-repo-type`
defaults to `dataset`; use `model` only if the repo was created as a model repo.

Optional overrides (useful on a 1-GPU machine or for a shorter test):
`--trainer-device cuda:0 --inference-device cuda:1` is the config default;
pass `--inference-device cuda:0` on 1 GPU. Use `--set selfplay.workers=2` or
`--max-minutes 30` for a quicker tuning run, `--log-level DEBUG` for verbose
logs, and `--report-out` to choose the local report path.

Stop the notebook when the session ends to free quota. The kernel and
`/kaggle/working` are disposable; the published Hugging Face manifest is the
only source of truth.

## 2. What one session does

`python/chessgo/orchestrator.py` (`SessionRunner`):

1. **Restore or initialise.** If `state/latest/manifest.json` exists, download
   the latest checkpoint and every replay shard listed in the manifest, verify
   shard record counts/CRCs, load model + optimizer + AMP scaler + RNG states +
   `global_step` (training config is checked against the saved model config;
   model config mismatch fails fast), and set `session = previous + 1`. If no
   manifest exists, create a fresh Mini model, write the initial checkpoint and
   publish an `init` manifest at generation 0.
2. **Start the inference server** on `127.0.0.1` (ephemeral port) on
   `inference_device`; register `MODEL_LATEST=0` from the checkpoint and
   `MODEL_CHAMPION=2` from the manifest's champion.
3. **Per generation:**
   - self-play: `selfplay.workers` C++ processes (`games_per_worker` games each)
     use model 0 through the inference protocol and write shards + sidecars;
     each shard is verified record-by-record against its sidecar and added to
     the replay window;
   - training: dynamic SGD steps `round(train.replay_ratio *
     new_positions / (train.batch_size * train.gradient_accumulation_steps))` clamped to at least
     `train.min_train_steps_per_generation` (`replay_ratio` defaults to `3.0`,
     `min_train_steps_per_generation` to `1`). Each step samples a recency
     mixture: ~`train.recent_fraction` (default `0.6`) of positions from the
     newest `train.recent_generations` (default `4`) generations and the rest
     uniformly from older replay, without replacement within a batch; save the
     checkpoint and register it as model 0 for the next generation;
   - evaluation (when `eval.enabled` and `generation % eval.every_generations ==
     0`): candidate (model 0) vs random (screening block at
     `eval.screening_visits` when set, never promotes) and candidate vs
     champion (model 2) at the full `eval.visits` budget (aligned with
     `selfplay.visits` in the shipped configs), colour-swapped paired games
     with shared random openings. Promotion uses a statistically credible
     gate (`eval.promote_method`: `sprt` Wald test H0 50% vs H1
     `promote_score`, or `ci` requiring the 95% CI — paired when pair scores
     are available — to clear 50%); the full decision (LLR/boundaries or CI)
     is recorded in the eval entry's `promotion` field. Eval never feeds
     training data. Failures/timeouts are logged and skipped *without*
     marking the generation evaluated, so finalization retries the block;
     each match is bounded by `eval.timeout_seconds` and the remaining time
     budget; eval JSONs are staged and uploaded with the next batched
     manifest commit;
   - periodic publish when `publish_only_at_end` is `false` and either
     `generation % publish_every_generations == 0` or `publish_every_minutes`
     have elapsed since the last publish. `configs/kaggle_smoke.yaml` keeps
     periodic publishing **on** (`publish_only_at_end: false`) for crash
     safety, with the final publish as an extra commit. Self-play worker
     timeouts are capped to the time remaining before the soft deadline and
     phases are skipped below a 5 s minimum-time guard, so self-play cannot
     overrun the finalize reserve. Search uses a low intra-game
     `batch_size` (4) with `selfplay.concurrent_games` interleaved games per
     worker merged by a coalescing evaluator, plus configurable FPU
     (`fpu_reduction`/`fpu_value`) in both self-play and matches.
4. **Finalize.** Run a final evaluation if the last generation was not
   evaluated; publish a `final` manifest (checkpoint, champion if changed,
   replay `.tar.gz` bundle on HF, staged eval JSONs, updated run log, and
   `manifest.json` in a single atomic `create_commit`); verify the published
   manifest (generation, checkpoint generation, checkpoint downloads and runs
   with finite outputs, champion and latest replay shard/bundle exist
   remotely); upload the JSON report; stop the server.

**Time guards:** work stops being launched at
`max_minutes * 60 - finalize_reserve_seconds` (110 min − 300 s in
`kaggle_smoke.yaml`), well inside the 9 h session cap. Training checks the
deadline between steps; evaluation skips matches with ≤5 s remaining. Stop
reasons in the report are `max_generations` or `time_budget`.

**Publishing / conflicts:** `state/latest/manifest.json` is the single commit
point. `HFStateStore` packs new replay shards and sidecars into a single
`gzip`-level-1 `.tar.gz` bundle (`state/replay/bundles/...`) and uploads the
bundle, checkpoint, staged eval JSONs, updated run log, and `manifest.json` in
**one** `HfApi.create_commit()` call (eliminating per-file commit latency and
rate limits). Restore downloads bundles/shards in parallel. `publish_manifest()`
loads the remote manifest first and refuses to overwrite a newer generation or
a generation published by another run (`StateConflictError`), so do not run two
sessions against the same repo concurrently. Periodic publishing is on by
default in `kaggle_smoke.yaml` so a crash/timeout loses at most the tail since
the last periodic commit; pass `--set publish_only_at_end=true` only for
deliberate single-commit test runs. Checkpoint resume strictly validates the
model config and the optimizer-relevant train config (LR/momentum/weight
decay/optimizer), reapplies them over the restored optimizer state, and every
checkpoint/manifest/report records a `code_version`.

## 3. Reading the output

The final lines of the cell are a JSON summary with `runId`, `session`,
`generation`, `globalStep`, `generationsRun`, `stopReason`, `wallSeconds`,
`verifiedRestore`, `reportPath`, `published` and `throughput`. During the run,
log lines report per generation:

- `generation N self-play: G games, P positions in S s (pos/s, games/h),
  inference ... pos/s in B batches (mean ...)`
- `generation N train: steps (samples, new positions) in time; loss
  total=... policy=... value=... value_acc=... top1=... conf=... lr=...`
  (policy loss, `top1` accuracy and `conf` are computed over the full legal
  move set stored in the replay v2 records, not only the sparse top-32
  target: `top1` compares the argmax legal action logit with the target
  distribution; `conf` is the network's mean maximum policy probability over
  the legal moves, so it rises as the policy sharpens but stays low early -
  see below)
- `generation N eval vs random/champion: score (W/D/L) CI [lo, hi]
  promotion=sprt|ci decision=promote|reject|continue|insufficient_games promoted=True/False`
  (per-generation self-play logs also report mean game length and the
  adjudicated count; the report carries `outcomeMix`/`drawReasonMix`,
  `gameLengthPlies`, replay generation range/adjudicated fraction,
  `ampSkippedSteps`, and unweighted+weighted loss components)
- `published manifest (periodic|final|init): generation=... global_step=... replay=... files=...`
- `restore verification passed`

The full report is written to `<work-dir>/report.json` and uploaded to
`state/runs/<run_id>_report.json`. Key fields:

| Field | Meaning |
|---|---|
| `throughput.selfplay` | games, positions, seconds, positions/s, games/h |
| `throughput.inference` | positions, batches, inference seconds, positions/s, mean batch size, server cumulative stats |
| `throughput.training` | steps, samples, newPositions, presentationsPerNewPosition, seconds, samples/s |
| `throughput.loss.first` / `.last` | mean total/policy/value loss, value accuracy, policy top-1 accuracy, policy confidence/entropy of the first and last non-empty generation (use to confirm loss decreases and policy confidence rises) |
| `generations` | per-generation self-play/train/eval detail and timing |
| `evalHistory` | score, 95% CI, logistic Elo diff, details path, promotion flags |
| `publishHistory` | every publish reason, generation, global step, elapsed time |
| `gpuUtilization` | sampled `nvidia-smi` utilization on the inference GPU (if available) |
| `devices` | CUDA availability/names and resolved trainer/inference devices |
| `published`, `verifiedRestore` | final manifest pointer and restore-verification result |
| `wallSeconds`, `stopReason`, `session`, `globalStep` | session accounting |

The Phase 2 exit criteria to read off the first smoke run:

1. `stopReason` is `max_generations` or `time_budget`, and `verifiedRestore`
   is `true`; a second session restores with `session: 2` and generation /
   `globalStep` continuing from the first.
2. Loss decreases visibly across generations (compare
   `throughput.loss.first` and `.last`, and the per-generation logs).
3. The Mini model with search clearly beats random and, over sessions, beats
   the previous champion enough to be promoted (`evalHistory` entries with
   `promoted: true`, scores and CIs); record the first throughput numbers
   (inference positions/s, games/h, training samples/s, GPU utilization) and
   use them to re-forecast the optional RL stage.

**Why policy confidence is low early:** generation 1 self-play uses an
untrained network, so its policy softmax over ~20–40 legal moves is nearly
uniform and max probability is naturally ~5% (highest ~11% across positions).
The MCTS visit targets stored in replay shards are also flat at 64 visits, and
the replay viewer shows those target percentages, not network confidence.
Training starts at the bottom of the 300-step warmup and a single generation's
dynamic step count (`replay_ratio * new_positions / (batch_size * gradient_accumulation_steps)`) can be modest
early on, so expect `conf` (a few percent, growing with the policy's sharpness)
and `policy_top1_accuracy` (near chance, ~1/legal moves) to move slowly at
first. Policy metrics now cover all legal moves rather than only the top-32
target support; value loss excludes adjudicated ply-cap draws by default
(`train.adjudicated_value_weight: 0.0`). Judge learning by the trend across many generations of
policy/value loss, `conf`/entropy, and eval scores — not by generation 1 alone.

## 4. Remote state layout (HF repo)

```
state/latest/manifest.json                    latest published manifest (commit point)
state/checkpoints/gen_000000_init.pt          initial checkpoint (fresh state)
state/checkpoints/gen_<G>_step_<S>.pt         latest checkpoint after generation G
state/replay/bundles/<run>_gen<G>_step<S>_<n>.tar.gz
                                              new replay shards + sidecars per publish (HF backend)
state/replay/shard_<G>_<w>_<g>.cgr (+ .json)  replay shards in the current window (local store, or
                                              extracted from bundles on restore)
state/eval/<run>_gen<G>_vs_<kind>.json(.jsonl) eval summaries and per-game details (staged until publish)
state/runs/<run_id>.jsonl                     append-only per-generation metrics
state/runs/<run_id>_report.json               final session report
```

The manifest (`format: chessgo-state-v1`) contains the generation, global
step, session number, run ID, config name/hash, checkpoint and champion
pointers, the list of replay shard entries (path, records, crc32, generation,
worker/game IDs, seed, result, reason, adjudicated, plies) and the latest
train/eval summaries. Local runs use the same layout under `state.local_dir`.

## 5. Manual diagnostics on Kaggle

If the orchestrator fails, test pieces in isolation from the repo root:

```sh
# 1. Serve a checkpoint from local state (or one downloaded from HF) on port 5000
python python/scripts/serve_model.py \
  --model 0=/kaggle/working/chessgo/checkpoints/<checkpoint>.pt \
  --port 5000 --device cuda:1

# 2. In another cell/process, one small self-play game against it
./build/chessgo-selfplay --evaluator neural --host 127.0.0.1 --port 5000 \
  --model-id 0 --games 1 --visits 16 --batch 8 --max-plies 80 \
  --output-dir /kaggle/working/selfplay_debug

# 3. A tiny match: neural candidate vs random
./build/chessgo-match --candidate neural --opponent random \
  --candidate-host 127.0.0.1 --candidate-port 5000 --candidate-model-id 0 \
  --games 4 --visits 16 --batch 8 --opening-plies 4 --max-plies 120 \
  --details-out /kaggle/working/match_debug.jsonl
```

Both binaries print a single JSON summary line on stdout and exit non-zero with
a message on stderr on errors. `chessgo-selfplay --help` and
`chessgo-match --help` list all flags. Remember that `--evaluator
uniform|material` and `--candidate/--opponent uniform|material` are development
baselines only and must never be used to generate training data.

## 6. Next-session checklist

- Reuse the same `--hf-repo` and config (model config must match the saved
  checkpoint; do not change `model.*` mid-run).
- Re-run cells 1–4 from a fresh clone or after `git pull`; state is restored
  from HF, not from the previous Kaggle kernel.
- Watch the first `restored state: ... session=N generation=G global_step=S
  replay_positions=... shards=...` log line to confirm continuity.
- After the session, download `report.json` (or read it from the HF repo) and
  record throughput and evaluation numbers before deciding on optional RL
  fine-tuning or further scale-up.
