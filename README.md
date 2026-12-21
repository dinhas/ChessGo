# Chessgo

[![CI](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml/badge.svg)](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml)

A neural chess engine with a C++ rules/search core and a PyTorch policy/value
network. The project began as a pure AlphaZero-style self-play RL loop; the
current **v1 plan is supervised-learning-first** (train on public chess data
and/or engine labels, with optional self-play RL fine-tuning on the same
network) so a complete playable engine can ship sooner. See
[`PLAN.md`](PLAN.md) and ADR-009 in [`docs/decisions.md`](docs/decisions.md).

The original long-term goal was the **strongest pure-from-scratch engine
achievable within the free Kaggle quota** (2× T4, 4 CPU cores, 20 h/week); that
remains an optional advanced track, not the v1 gate. It is **not** a claim to
beat Stockfish 19; the honest arithmetic and full design live in
[`PLAN.md`](PLAN.md).

## Status — Phase 2 implemented (2026-12-19); v1 plan is SL-first

Phase 2 adds the end-to-end tiny self-play RL loop: C++ self-play and match
binaries, a Python Mini network and trainer, a local TCP inference bridge, a
replay store and a stateless Kaggle session orchestrator. The v1 plan
(ADR-009) now pivots the critical path to **supervised learning**: the existing
encoding, replay, model, trainer, checkpoint and evaluation code are reused,
while an SL data importer, SL training script and neural UCI path are the next
implementation items. The earlier first Kaggle smoke session remains useful
for throughput/RL validation but is no longer the v1 gate (it needs the user's
private Hugging Face repo, token and 2×T4 quota; see
[`docs/kaggle-runbook.md`](docs/kaggle-runbook.md)).

**C++ (`cpp/`):**

- **Position encoding and replay** (`encoding.cpp`, `replay.cpp`): 20-plane
  (no-history, ADR-011) bit-packed positions, canonical 16-bit policy indices,
  top-32 quantised policy targets, and replay v3: fixed-size 820-byte records carrying the
  full legal-move set (`legalMoveCount`, 256-slot `legalMoveIndex`) in
  64-byte-header shards with per-record and whole-shard CRC32 plus JSON
  sidecars. Specs: [`docs/encoding.md`](docs/encoding.md),
  [`docs/replay.md`](docs/replay.md).
- **Batched MCTS and self-play** (`mcts.cpp`, `selfplay.cpp`,
  `selfplay_main.cpp`): `searchBatched()` with virtual loss, pending-leaf
  dedupe/expand guards and configurable first-play urgency, several
  interleaved games per worker merged by a coalescing evaluator at low
  intra-game batch sizes, Dirichlet root noise, temperature sampling,
  ply-cap adjudication as a training draw, and `chessgo-selfplay`
  writing shards and sidecars.
- **Neural bridge and match runner** (`neural_client.cpp`, `match.cpp`,
  `match_main.cpp`): `CGN1` TCP client with lazy connect and one transport
  retry, `NeuralEvaluator`, and `chessgo-match` (candidate vs
  `random|uniform|material|neural`, colour-swapped pairs with shared random
  openings, JSON summary and per-game details). `uniform`/`material` are
  development/evaluation baselines only, never training data.

**Python (`python/chessgo/`, `python/scripts/`):**

- **Encoding/replay helpers and Mini network** (`encoding.py`, `replay.py`,
  `model.py`): NumPy replay v3 reader/writer with integrity checks (header,
  shard and per-record CRC32, legal-move-field validation), recency-mixture
  replay sampling without replacement with per-row metadata (`flags`,
  `generation`, `game_id`, `ply`), and the 4-block × 64-channel residual Mini
  network (GroupNorm) with a factorized from/to policy head (4096 logits + 4
  promotion biases) and a WDL value head used as `Q = P(win) - P(loss)`.
- **Trainer** (`trainer.py`): SGD + Nesterov (coupled-L2 decay) or AdamW,
  gradient accumulation, AMP-overflow skips that do not advance the LR
  schedule, strict train-config validation + `CODE_VERSION` on checkpoint
  resume, linear warmup + cosine LR as a pure function of global step, policy CE and
  policy metrics (top-1, confidence, entropy) over the full legal-move set
  (top-32 root-visit target mapped onto legal moves, all other legal moves get
  target 0), 3-way WDL CE with adjudicated records excluded/downweighted via
  `adjudicated_value_weight` (default `0.0`), gradient clipping, AMP
  `GradScaler`, dynamic per-generation step count
  (`replay_ratio * new_positions / (batch_size * gradient_accumulation_steps)`, minimum clamp), and atomic
  checkpoints containing model, optimizer, scaler, global step, RNG states and
  configs.
- **Inference server and bridges** (`protocol.py`, `inference_server.py`,
  `selfplay_bridge.py`, `match_runner.py`, `config.py`): coalescing TCP server
  with a model registry (`latest=0`, `champion=2`), optional CUDA FP16
  autocast, worker process launchers, match wrapper with score/CI/Elo stats,
  and YAML config loading with dotted overrides, validation and hashing. Spec:
  [`docs/inference-protocol.md`](docs/inference-protocol.md).
- **Orchestrator and state** (`orchestrator.py`, `state.py`,
  `run_session.py`): stateless restore → self-play → train → periodic eval →
  publish loop; local or private Hugging Face Hub state store; manifest as the
  single commit point with compare-and-swap protection, periodic (default)
  and final publishing, and final restore verification; SPRT/paired-CI
  promotion gate at the self-play visit budget with a separate cheaper
  screening block and eval-retry on failure; time-budget guard with finalize
  reserve and self-play timeouts capped to remaining time; replay window trimming;
  token read from env/Kaggle Secrets and never logged.
- **Scripts/configs:** `python/scripts/run_session.py`,
  `python/scripts/serve_model.py`, `configs/mini_smoke.yaml` (CPU/local) and
  `configs/kaggle_smoke.yaml` (2×T4/Kaggle, ~2 h).

**Tests and verification:**

- C++ unit/integration tests for encoding, replay, batched MCTS, self-play
  (targets, outcomes, determinism, adjudication, shard output), match and
  neural protocol; stdlib-only Python smoke scripts drive the real C++
  binaries (`test_neural_protocol_smoke.py`, `test_uci_smoke.py`).
- Python unit tests plus two real-binary smoke tests: a two-session end-to-end
  smoke (`test_e2e_smoke.py`: self-play → train → publish → restore →
  finalize → eval on a tiny CPU model) and a parallel self-play smoke
  (`test_parallel_selfplay_smoke.py`: three concurrent `chessgo-selfplay`
  workers against one inference server, checking shard validity, distinct
  worker/game IDs and coalesced multi-worker forward passes). The inference
  server unit tests also drive four concurrent clients (single and mixed
  model IDs) and assert that coalescing and per-model batch separation happen.
- Local/CE checks on this Phase 2 tree: `python -m pytest python/tests -q
  --ignore=python/tests/test_uci_smoke.py` → **42 passed, 2 skipped** (both
  real-binary smoke tests skip without local binaries); Compiler Explorer GCC 15.2
  `-O0 -Wall -Wextra -Wpedantic` quick C++ suite → **73 passed, 0 failed,
  7 skipped** (quick bundled subset only; full C++ CI has not run on this
  uncommitted tree). GitHub Actions CI adds the authoritative matrix: Linux GCC
  Release (full tests + CTest incl. `neural_protocol_smoke`), Linux GCC
  ASan+UBSan (quick tests + UCI smoke), Windows MSVC Release (full tests +
  UCI + neural protocol smoke), and a `python-cpu` job that builds the C++
  binaries and runs the entire pytest suite including the real-binary e2e and
  parallel self-play smokes. All four jobs passed on commit `6f72172` (run
  50402224531).

### Phase 1 summary (complete, 2026-12-19)

- Vendored MIT `Disservin/chess-library` v0.9.12 (unmodified, pinned) behind
  our wrapper in `cpp/src/game.cpp`: validated FEN import, exact en-passant
  semantics, terminal priority (checkmate/stalemate → fifty-move →
  insufficient material → threefold), move history, strict UCI parsing.
- PUCT MCTS core, UCI shell (`chessgo-uci`), standard + edge-case perft, 10,000
  random-game stress, make/unmake invariants and UCI smoke tests all passed
  (verified on GCC 15.2, Clang 19.1 and GitHub Actions on commit `7e273c5`).
- `chessgo-uci` still uses the clearly-labelled placeholder
  `MaterialEvaluator`; wiring the neural network into UCI is deferred to a
  later phase and it is not used for training data.

## Scope and training-data policy (v1)

- **Ours:** search, evaluator interface, UCI engine, self-play, batching,
  network, training, replay store, evaluation tooling, orchestration, SL data
  importer (planned) and data pipeline.
- **Third-party rules only:** `third_party/chess-library/` (MIT,
  `Disservin/chess-library` v0.9.12, pinned commit and hashes in
  [`VENDORED.md`](third_party/chess-library/VENDORED.md)). It supplies board
  state, move generation and make/unmake; no search or evaluation code from it
  or any other engine is used.
- **Training data (v1, ADR-009):** external public chess data is allowed,
  including public human games (e.g. Lichess database) and engine-generated
  labels from a frozen Stockfish binary invoked as a separate process. Record
  source/license/version, split by game into train/validation/test, and keep
  evaluation matches isolated from training data. No third-party neural
  weights are used; no Stockfish/Lc0 code is linked or copied into the engine.
- **Eval/labeling exception:** a frozen Stockfish binary may be used as an
  external test opponent and/or SL label generator in separate processes.
  Evaluation games never enter replay or training targets.
- **C++ authority retained:** encoding, legal-move sets and policy indices come
  from C++; Python never derives legal moves.

See [`docs/decisions.md`](docs/decisions.md) for ADR-001 (rules library),
ADR-002 (cloud-only builds), ADR-003 (placeholder evaluator), ADR-004
(encoding + replay v1), ADR-005 (hybrid inference bridge, Mini network,
trainer), ADR-006 (stateless HF state, promotion gate, time guards), ADR-007
(replay v3 legal-move sets, full-legal policy loss, recency sampling, dynamic
steps), ADR-008 (SPRT/CI promotion gate, search batching/FPU, run-safety
fixes, optimizer/architecture/encoding tuning) and ADR-009 (v1 SL-first pivot,
allowed external data, optional RL fine-tuning).

## Repository layout

```
Chessgo/
├─ PLAN.md                       full design, roadmap, risks, budget
├─ docs/
│  ├─ decisions.md               architecture decision records (ADR-001..009)
│  ├─ encoding.md                20-plane encoding, policy index, targets
│  ├─ replay.md                  replay shard format v3 and replay window
│  ├─ inference-protocol.md      CGN1 TCP protocol and inference server
│  └─ kaggle-runbook.md          Kaggle smoke session checklist and reading results
├─ configs/
│  ├─ mini_smoke.yaml            CPU/local 2-generation smoke loop
│  └─ kaggle_smoke.yaml          2×T4/Kaggle ~2 h smoke session
├─ cpp/
│  ├─ CMakeLists.txt             chessgo_core, chessgo-uci/selfplay/match/tests, CTest
│  ├─ include/chessgo/           types, game, evaluator, mcts, encoding, replay,
│  │                             selfplay, neural_client, match, uci_engine
│  ├─ src/                       game, evaluator, mcts, encoding, replay, selfplay,
│  │                             neural_client, match, *_main, uci_engine
│  └─ tests/                     test_main.cpp (unity entry) + C++ suites
├─ third_party/chess-library/    vendored MIT rules library + VENDORED.md
├─ tools/ce_runner.py            compile+run on Compiler Explorer (cloud build loop)
├─ python/
│  ├─ chessgo/                   constants, encoding, model, trainer, replay, protocol,
│  │                             inference_server, state, bridges, config, orchestrator
│  ├─ scripts/                   run_session.py, serve_model.py
│  ├─ tests/                     unit tests, smoke tests, real-binary e2e
│  ├─ requirements.txt           runtime deps (torch, numpy, PyYAML, huggingface_hub)
│  └─ requirements-dev.txt       + pytest
└─ .github/workflows/ci.yml      Linux GCC, ASan/UBSan, Python CPU e2e, Windows MSVC
```

## Build and test

Builds and tests are done in the cloud — no local C++ toolchain is required
(ADR-002).

**GitHub Actions** runs the matrix automatically on every push and pull
request:

- Linux GCC Release with `-DCHESSGO_WERROR=ON`: full C++ tests + CTest
  (`chessgo_quick`, `chessgo_full`, `uci_smoke`, `neural_protocol_smoke`);
- Linux GCC Debug ASan+UBSan: quick tests + UCI smoke;
- Windows MSVC Release: full C++ tests + UCI and neural protocol smoke;
- Python 3.12 CPU PyTorch job: builds the C++ binaries, runs all Python tests
  (unit + real-binary e2e smoke + protocol smoke).

Locally, where a C++20 compiler and CMake ≥ 3.20 exist:

```sh
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Or run the binaries directly:

```sh
./build/chessgo-tests --quick                  # skip heavy_* perft/stress
./build/chessgo-tests                          # full suite
./build/chessgo-tests --filter=encoding_
python python/tests/test_uci_smoke.py build/chessgo-uci
python python/tests/test_neural_protocol_smoke.py \
  --selfplay build/chessgo-selfplay --match build/chessgo-match
```

Python tests (from the repository root; `torch`, `numpy`, `PyYAML`,
`huggingface_hub`, `pytest` installed):

```sh
python -m pytest python/tests -q
```

Without local binaries, the end-to-end test and the UCI smoke script skip when
their executables are missing; `--ignore=python/tests/test_uci_smoke.py` runs
just the pytest suite.

**Compiler Explorer loop** (requires Python 3.10+; needs internet):

```sh
python tools/ce_runner.py cpp/tests/test_main.cpp -- --quick
python tools/ce_runner.py cpp/tests/test_main.cpp -- --filter=heavy_
python tools/ce_runner.py cpp/tests/test_main.cpp --compiler clang1910
```

Useful flags when the default `-O2` compile time is too close to the public
service limit: `--cxxflags "-std=c++20 -O0 -Wall -Wextra -Wpedantic"`.

## Running a session

**Local CPU smoke** (needs built binaries):

```sh
python python/scripts/run_session.py --config configs/mini_smoke.yaml
```

This runs two tiny generations with local state under `state/mini_smoke/`
and scratch output under `runs/mini_smoke/`, printing a JSON summary and
writing `report.json`.

> **v1 SL path:** `chessgo-slimport` (C++, emits replay-v3 SL shards from PGN
> games or FEN/TSV engine-labelled positions with authoritative
> encoding/legality/policy targets) and `python/scripts/train_sl.py` (SL
> epochs/validation/resumable checkpoints) are implemented; neural evaluation
> runs through `chessgo-uci` + the inference server. Current SL data is the
> 7M-position Stockfish set (`notebooks/prepare_lichess_elite_sl.ipynb` →
> `notebooks/train_sl_kaggle_cpu.ipynb`); the self-play session harness above
> remains the basis for optional RL fine-tuning. See `PLAN.md` Phases 3–4.

**Kaggle 2×T4 smoke** (first real GPU run): follow
[`docs/kaggle-runbook.md`](docs/kaggle-runbook.md). In short, on a 2×T4
Kaggle notebook with Internet enabled, clone the repo, install
`python/requirements.txt`, build the C++ binaries with CMake, store a private
HF Hub token as the Kaggle secret `HF_TOKEN`, create a private dataset repo
(e.g. `yourname/chessgo-state`), and run:

```sh
python python/scripts/run_session.py --config configs/kaggle_smoke.yaml \
  --work-dir /kaggle/working/chessgo --hf-repo yourname/chessgo-state
```

The session restores from the HF manifest, loops self-play → train → eval →
publish inside the time budget, and verifies the published state at exit.
Rerunning the same command in a new session resumes from HF deterministically.

### Playing with the UCI binary

`chessgo-uci` speaks a UCI subset; any UCI GUI can launch it. From a terminal:

```
uci
isready
position startpos moves e2e4 e7e5
go nodes 400
quit
```

The UCI binary currently uses the Phase 1 placeholder evaluator, so it is a
material-grabbing toy rather than a strong engine. The v1 plan adds neural
evaluation through the existing inference server/launcher and ships a trained
SL checkpoint with the engine; see `PLAN.md` Phase 4 and ADR-009.

### Web UI (play the bot / bot-vs-bot / batch matches)

```sh
python -m pip install -r python/requirements-ui.txt
cd ui/frontend && npm install && npm run build && cd ../..
python python/scripts/play_ui.py --model-a runs/sl_mini_cpu/best.pt
# → http://127.0.0.1:8911
```

The browser UI (`ui/frontend/` + `python/chessgo/ui_server.py`, ADR-010,
[`docs/ui.md`](docs/ui.md)) spawns real `chessgo-uci` engines: play a trained
checkpoint with C++-authoritative legal-move hints, watch two checkpoints duel
live, or run batch `chessgo-match` statistics. Needs a current `chessgo-uci`
build (the `legalmoves`/`fen`/`status` extension queries) — see `docs/ui.md`.
