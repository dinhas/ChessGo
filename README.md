# Chessgo

[![CI](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml/badge.svg)](https://github.com/dinhas/ChessGo/actions/workflows/ci.yml)

A neural chess engine. C++20 does rules, search and data encoding (`cpp/`).
Python/PyTorch does the network, training and inference server (`python/`).
C++ is the authority for encoding and legal moves; Python only reads what
C++ produced.

v2 (Dec 2026) is supervised-learning only. The old self-play RL loop is gone.

## Models in this repo

- `models/dec23.pt` — the v2 model. 20-plane encoding, 96 channels x 8 blocks.
  This is the one to play with.
- `models/best.pt` — an older 56-plane checkpoint (64 x 6). It still loads;
  the featureset is negotiated from the checkpoint, so old and new models
  can play matches against each other.

## Play

```sh
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel

python python/scripts/play_uci.py --checkpoint models/dec23.pt
```

`play_uci.py` starts the inference server and proxies UCI on stdio, so any
UCI GUI can use it too. The bare `chessgo-uci` binary on its own only has
the placeholder material evaluator — use `play_uci.py` (or the UI) for
neural play.

Web UI:

```sh
python -m pip install -r python/requirements-ui.txt
cd ui/frontend && npm install && npm run build && cd ../..
python python/scripts/play_ui.py --model-a models/dec23.pt
# http://127.0.0.1:8911
```

Lichess bot setup (free account, runs on your own machine):
[`lichess/README.md`](lichess/README.md).

## Train (supervised)

```sh
# PGN/FEN -> replay v3 shards (C++ writes these, Python never encodes boards)
./build/chessgo-slimport --help

python python/scripts/train_sl.py --config configs/sl_mini_cpu.yaml --data-dir data/sl_v1
```

Configs in `configs/`: `sl_mini_cpu.yaml` (small, laptop-friendly),
`sl_kaggle_cpu.yaml`, `sl_kaggle_gpu.yaml`, `sl_100m_kaggle_gpu.yaml` (large
run, 2xT4 DDP), `sl_human_finetune_gpu.yaml`. Any of them take
`--set dotted.path=value` overrides. Checkpoints (`best.pt`/`last.pt`) play
directly in `play_uci.py`, the UI and `chessgo-match`.

The `chessgo-sim` binary is our own alpha-beta labeler for making SL labels
from FENs, so you are not stuck borrowing Stockfish labels.

## Layout

```
cpp/         rules wrapper, MCTS, encoding, replay v3, chessgo-uci / -match /
             -slimport / -sim, unity tests in cpp/tests/
python/      model, trainer, inference server (CGN1 over TCP), match runner,
             UI server, scripts (train_sl, play_uci, play_ui, serve_model)
configs/     SL configs listed above
docs/        decisions.md (ADR-001..011), encoding.md, replay.md,
             inference-protocol.md, ui.md, hyperparams-100m-sources.md
lichess/     free Lichess test bot wrapper
ui/frontend/ web UI
PLAN.md      old v1 plan, kept as history
```

Specs that matter if you touch formats: 20-plane / 160-byte encoding and
820-byte replay v3 records (`docs/encoding.md`, `docs/replay.md`), CGN1
protocol (`docs/inference-protocol.md`). Changing either is a clean break —
update C++, Python, docs and tests together.

## Build and test

```sh
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

python -m pytest python/tests -q
```

GitHub Actions runs the full matrix (Linux GCC, ASan/UBSan quick, Windows
MSVC, Python CPU) on every push. No local C++ toolchain? The cloud loop
works too:

```sh
python tools/ce_runner.py cpp/tests/test_main.cpp -- --quick
```

## Data policy

Public data and engine labels are allowed for SL, recorded with
source/license and split train/val/test by game. No third-party weights,
and no Stockfish/Lc0 code in the engine. `third_party/chess-library/` is
pinned MIT rules code (Disservin v0.9.12), unmodified — we adapt around it
in `cpp/src/game.cpp`.
