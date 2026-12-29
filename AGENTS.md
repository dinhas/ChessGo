# Chessgo — agent instructions

Neural chess engine: C++20 rules/search core (`cpp/`) + PyTorch
training/inference (`python/`). v2 is **supervised-learning only**
(ADR-009); the self-play RL loop was removed. Trust executable sources
(CMake, CI, code) over prose — `PLAN.md` status sections lag the code.

## Architecture (non-obvious wiring)

- `cpp/CMakeLists.txt` builds static lib `chessgo_core` and 4 binaries:
  `chessgo-uci`, `chessgo-match`, `chessgo-slimport`, `chessgo-sim` (the
  alpha-beta SL labeler), plus unity test binary `chessgo-tests`.
- **C++ is authoritative** for encoding, legal-move sets and policy indices.
  Python never derives legal moves or re-encodes boards; it only decodes
  C++-produced bytes. SL data enters only via `chessgo-slimport`
  (PGN/FEN → replay-v3 shards with train/val/test splits by game).
- Neural inference: C++ (`NeuralClient`, `chessgo/neural_client.hpp`) → local
  TCP `CGN1` protocol → Python `inference_server.py` (coalescing, per-model
  batch separation; model IDs `latest=0`, `champion=2`). Specs:
  `docs/encoding.md`, `docs/replay.md`, `docs/inference-protocol.md`.
- Entry points: `python/scripts/train_sl.py` (SL epochs; `--data-dir` must
  contain `train/` and optionally `val/`), `serve_model.py`,
  `play_uci.py` (neural UCI; all logs to stderr, stdout is pure UCI).
  SL checkpoints (`best.pt`/`last.pt`) are directly usable for UCI play
  and match eval. The v2 models in-repo are `models/dec23.pt` (20-plane,
  the main model) and `models/best.pt` (older 56-plane).
- Configs in `configs/`: `sl_mini_cpu.yaml`, `sl_kaggle_cpu.yaml`,
  `sl_kaggle_gpu.yaml`, `sl_100m_kaggle_gpu.yaml`, `sl_human_finetune_gpu.yaml`.
  Scripts accept `--set dotted.path=value` overrides (value JSON-parsed).
- Python package is **not installed**: scripts insert `python/` into
  `sys.path`; pytest works from repo root via `python/tests/conftest.py`.
  Run everything from the repository root.

## Commands

Python (deps: `python -m pip install -r python/requirements-dev.txt`):

```sh
python -m pytest python/tests -q                      # full suite (see skips below)
python -m pytest python/tests/test_sl_training.py -q  # single file; ::test_name for one test
python python/scripts/train_sl.py --config configs/sl_mini_cpu.yaml --data-dir data/sl_v1
python python/scripts/play_uci.py --checkpoint models/dec23.pt
```

C++ (requires CMake ≥ 3.20 + C++20 compiler; **this laptop has neither** —
no `cmake`, no `build/`; see cloud-build note below):

```sh
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure     # quick + full + uci_smoke + neural_protocol_smoke
./build/chessgo-tests --quick                  # skips heavy_* perft/stress
./build/chessgo-tests --filter=encoding_       # substring match, not regex
```

Cloud C++ loop (no local toolchain, needs internet; rate-limited — CI is
authoritative for full runs):

```sh
python tools/ce_runner.py cpp/tests/test_main.cpp -- --quick
python tools/ce_runner.py cpp/tests/test_main.cpp --cxxflags "-std=c++20 -O0 -Wall -Wextra -Wpedantic" -- --filter=heavy_
```

There is **no linter, formatter, typecheck, or pre-commit config** in this
repo. `CHESSGO_WERROR=ON` only turns compiler warnings into errors
(`-Wall -Wextra -Wpedantic` / MSVC `/W4`). Don't invent lint steps.

## Testing quirks

- The RL end-to-end smokes are gone with the RL loop. `test_uci_smoke.py`
  is a stdlib script, not a pytest test (see below); run the pytest suite
  with `--ignore=python/tests/test_uci_smoke.py` locally.
- `test_uci_smoke.py` and `test_neural_protocol_smoke.py` are stdlib-only
  scripts driven directly (also registered as CTest tests), not pytest tests.
- C++ tests are a **unity build**: `cpp/tests/test_main.cpp` `#include`s every
  production `.cpp` and test `.cpp`. Adding a production file requires adding
  it to `chessgo_core` in CMake **and** to `test_main.cpp`; adding a test
  requires including it in `test_main.cpp` (custom `TEST`/`CHECK` framework in
  `test_framework.hpp`, no gtest). This unity form is what `ce_runner.py`
  bundles.
- Authoritative verification is GitHub Actions (`.github/workflows/ci.yml`):
  Linux GCC Release full + CTest, Linux ASan+UBSan quick, Windows MSVC full,
  Python 3.12 CPU full pytest.

## Hard invariants — do not break casually

- `third_party/chess-library/` is **pinned, unmodified** MIT code
  (Disservin v0.9.12; hashes in `VENDORED.md`), included as SYSTEM so its
  warnings stay out of the build. Never edit it; adapt in our wrapper
  `cpp/src/game.cpp` (FEN validation, exact en-passant via
  `Board::makeMove<true>`, terminal priority: mate/stalemate → fifty-move →
  insufficient material → threefold).
- Wire formats are shared constants across C++ headers,
  `python/chessgo/constants.py`, and `docs/`: current 20-plane / 160-byte
  encoding (ADR-011) and replay v3 records of **820 bytes** (v1 592-byte and
  v2 1108-byte 56-plane shards are rejected, not migrated; reader also
  validates header + per-record + whole-shard CRC32), plus the `CGN1`
  protocol. Changing any of these is a clean-break format change - update
  both sides, docs, and tests together. Legacy 56-plane / 448-byte
  checkpoints remain playable via featureset negotiation, but new shards and
  models are 20-plane.
- Checkpoint resume is strict: `CODE_VERSION` (`trainer.py`) and the full
  train config must match (`chessgo-checkpoint-v1`). Model/config changes
  that alter shapes break resume by design.
- Default `chessgo-uci` evaluator is the placeholder `MaterialEvaluator`
  (ADR-003) — a toy, **never training data**. Neural play needs
  `--evaluator neural` (via `play_uci.py` or a running inference server).
- Data policy (ADR-009): external public/engine-labeled SL data is allowed
  with source/license recorded and splits by game; **no third-party neural
  weights and no Stockfish/Lc0 code linked or copied in**. A frozen
  Stockfish binary may run only as a separate process (labeler/opponent);
  evaluation games never enter training targets. Downloaded engine binaries
  live outside the repo (`engines/`, `third_party/bin/` are gitignored).
- Secrets/state never enter git or logs: HF token only via env
  (`HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`/`CHESSGO_HF_TOKEN`) or Kaggle
  Secrets; `state/`, `runs/`, `*.pt` etc. are gitignored, except the two
  shipped v2 models `models/best.pt` and `models/dec23.pt`. `state.py`
  remains for `train_sl.py --publish-state` uploads.

## Docs pointers

`PLAN.md` (old v1 plan, history only), `docs/decisions.md`
(ADR-001…011 — read the relevant ADR before reversing a locked decision).

Consult `docs/` only when the task actually touches that area — e.g. wire
formats (`encoding.md`, `replay.md`, `inference-protocol.md`), locked
decisions (`decisions.md`), or the web UI (`ui.md`). Otherwise don't read
docs by default; executable sources (CMake, CI, code) stay authoritative
over prose.

## User constraints (user-stated, do not violate)

- **Never propose or require paid services** (no rented GPUs/VPS, no paid APIs,
  no paid hosting). Compute = free Kaggle quota (2×T4, 20 h/week) + this
  laptop. Lichess testing is free-only: throwaway bot account + laptop-hosted
  `lichess-bot` (see `lichess/README.md`); never commit bot/HF tokens.
