# Chessgo

[![CI](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml/badge.svg)](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml)

A chess engine built from scratch around **AlphaZero-style reinforcement
learning**: self-play with PUCT Monte-Carlo tree search generates its own games,
a neural network learns policy and value from those games only, and better
search then generates better games.

The goal is the **strongest pure-from-scratch engine achievable within the free
Kaggle quota** (2× T4, 4 CPU cores, 20 h/week) over roughly six months, with a
clean scale-up path to rented GPUs later. It is **not** a claim to beat
Stockfish 19; the honest arithmetic and full design live in [`PLAN.md`](PLAN.md).

## Status — Phase 2 implemented (2026-12-19)

Phase 2 adds the end-to-end tiny RL loop: C++ self-play and match binaries, a
Python Mini network and trainer, a local TCP inference bridge, a replay store
and a stateless Kaggle session orchestrator. The first real Kaggle smoke
session is the remaining exit step (it needs the user's private Hugging Face
repo, token and 2×T4 quota; see [`docs/kaggle-runbook.md`](docs/kaggle-runbook.md)).

**C++ (`cpp/`):**

- **Position encoding and replay** (`encoding.cpp`, `replay.cpp`): 56-plane
  bit-packed positions, canonical 16-bit policy indices, top-32 quantised
  policy targets, and fixed-size 592-byte replay records in 64-byte-header
  shards with per-record and whole-shard CRC32 plus JSON sidecars. Specs:
  [`docs/encoding.md`](docs/encoding.md), [`docs/replay.md`](docs/replay.md).
- **Batched MCTS and self-play** (`mcts.cpp`, `selfplay.cpp`,
  `selfplay_main.cpp`): `searchBatched()` with virtual loss and leaf
  deduplication, one game per worker, Dirichlet root noise, temperature
  sampling, ply-cap adjudication as a training draw, and `chessgo-selfplay`
  writing shards and sidecars.
- **Neural bridge and match runner** (`neural_client.cpp`, `match.cpp`,
  `match_main.cpp`): `CGN1` TCP client with lazy connect and one transport
  retry, `NeuralEvaluator`, and `chessgo-match` (candidate vs
  `random|uniform|material|neural`, colour-swapped pairs with shared random
  openings, JSON summary and per-game details). `uniform`/`material` are
  development/evaluation baselines only, never training data.

**Python (`python/chessgo/`, `python/scripts/`):**

- **Encoding/replay helpers and Mini network** (`encoding.py`, `replay.py`,
  `model.py`): NumPy replay reader/writer with integrity checks, replay window
  sampling, and the 4-block × 64-channel residual Mini network (GroupNorm) with
  a factorized from/to policy head (4096 logits + 4 promotion biases) and a WDL
  value head used as `Q = P(win) - P(loss)`.
- **Trainer** (`trainer.py`): SGD + Nesterov with weight decay on 2D+ params,
  linear warmup + cosine LR as a pure function of global step, support-softmax
  policy CE over the sparse top-32 targets, 3-way WDL CE, gradient clipping,
  AMP `GradScaler`, and atomic checkpoints containing model, optimizer, scaler,
  global step, RNG states and configs.
- **Inference server and bridges** (`protocol.py`, `inference_server.py`,
  `selfplay_bridge.py`, `match_runner.py`, `config.py`): coalescing TCP server
  with a model registry (`latest=0`, `champion=2`), optional CUDA FP16
  autocast, worker process launchers, match wrapper with score/CI/Elo stats,
  and YAML config loading with dotted overrides, validation and hashing. Spec:
  [`docs/inference-protocol.md`](docs/inference-protocol.md).
- **Orchestrator and state** (`orchestrator.py`, `state.py`,
  `run_session.py`): stateless restore → self-play → train → periodic eval →
  publish loop; local or private Hugging Face Hub state store; manifest as the
  single commit point with compare-and-swap protection, periodic and final
  publishing, and final restore verification; promotion gate against the
  champion; time-budget guard with finalize reserve; replay window trimming;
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
  --ignore=python/tests/test_uci_smoke.py` → **23 passed, 2 skipped** (both
  real-binary smoke tests skip without local binaries); Compiler Explorer GCC 15.2
  `-O0 -Wall -Wextra -Wpedantic` quick C++ suite → **68 passed, 0 failed,
  7 skipped**. GitHub Actions CI adds the authoritative matrix: Linux GCC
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

## Purity boundary

- **Ours:** search, evaluator interface, UCI engine, self-play, batching,
  network, training, replay store, evaluation tooling, orchestration, data.
- **Third-party rules only:** `third_party/chess-library/` (MIT,
  `Disservin/chess-library` v0.9.12, pinned commit and hashes in
  [`VENDORED.md`](third_party/chess-library/VENDORED.md)). It supplies board
  state, move generation and make/unmake; no search or evaluation code from it
  or any other engine is used.
- **Never:** Stockfish/Lc0 code or weights, `python-chess`, human games, opening
  books, tablebases, external engine-generated training data. Self-play and
  training use only games generated by our own C++ self-play with the neural
  evaluator.
- **Eval-only exception:** a frozen Stockfish binary may later be used **only**
  as an external test opponent, fully isolated from training, targets, code and
  data.

See [`docs/decisions.md`](docs/decisions.md) for ADR-001 (rules library),
ADR-002 (cloud-only builds), ADR-003 (placeholder evaluator), ADR-004
(encoding + replay v1), ADR-005 (hybrid inference bridge, Mini network,
trainer) and ADR-006 (stateless HF state, promotion gate, time guards).

## Repository layout

```
Chessgo/
├─ PLAN.md                       full design, roadmap, risks, budget
├─ docs/
│  ├─ decisions.md               architecture decision records (ADR-001..006)
│  ├─ encoding.md                56-plane encoding, policy index, targets
│  ├─ replay.md                  replay shard format v1 and replay window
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

The UCI binary still uses the Phase 1 placeholder evaluator, so it is a
material-grabbing toy rather than a strong engine. Real strength arrives with
Phase 3+ training campaigns and a neural UCI evaluator.
