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

## Status — Phase 1 complete (2026-12-19)

Phase 1 delivered the C++ core that everything else plugs into:

- **Rules layer:** vendored MIT `Disservin/chess-library` v0.9.12 (unmodified,
  pinned) behind our own wrapper in `cpp/src/game.cpp`: validated FEN import,
  exact en-passant FEN/hash semantics (`makeMove<true>`), terminal priority
  (checkmate/stalemate → fifty-move → insufficient material → threefold),
  move history, strict UCI move parsing/formatting.
- **Search core:** synchronous PUCT MCTS (`cpp/src/mcts.cpp`) with an evaluator
  abstraction, terminal values, sanitized policy priors, optional Dirichlet root
  noise, temperature sampling and tree reuse.
- **UCI shell** (`cpp/src/uci_engine.cpp`): `uci`, `isready`, `ucinewgame`,
  `position [startpos|fen ...] [moves ...]`,
  `go [nodes|movetime|wtime|btime|winc|binc|movestogo|infinite]`, `stop`, `quit`.
  It currently uses the clearly-labelled **placeholder** `MaterialEvaluator`;
  it is not used for training data and will be replaced by the neural evaluator
  in Phase 2.
- **Tests:** C++ unit/perft/invariant/stress/MCTS/UCI tests plus a stdlib-only
  Python UCI smoke test, a CMake build and a three-job GitHub Actions CI.

Verified through cloud builds (Compiler Explorer `g152` GCC 15.2 and `clang1910`
Clang 19.1, `-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror`) and on Compiler
Explorer with the real UCI binary:

| Check | Result |
|---|---|
| Standard perft | Startpos d6 `119,060,324`; Kiwipete d5 `193,690,690`; pos3 d6 `11,030,083`; pos4 d5 `15,833,292`; pos4-mirrored d5 `15,833,292`; pos5 d5 `89,941,194`; pos6 d5 `164,075,551` — all match |
| 14 edge-case perft positions (EP pins, castling through check, underpromotions, …) | all match |
| Make/unmake invariants, special-move and FEN-validation unit tests | pass |
| Random legal games | 10,000 games, zero illegal states/crashes, all terminate correctly |
| MCTS tests (mate-in-one, terminal roots, value sign flips, invariants, noise, determinism, tree reuse, sanitization) | pass |
| UCI smoke (handshake, mate-in-one `a1a8`, stalemate `bestmove 0000`, promotion `a7a8q`, illegal-move recovery, `go infinite` + `stop`, EOF) | pass |

GitHub Actions CI is green on commit `7e273c5`: Linux GCC Release (full tests
+ UCI smoke), Linux GCC ASan/UBSan (quick tests + UCI smoke) and Windows MSVC
Release (full tests + UCI smoke).

## Purity boundary

- **Ours:** search, evaluator interface, UCI engine, self-play, batching,
  network, training, replay store, evaluation tooling, data.
- **Third-party rules only:** `third_party/chess-library/` (MIT,
  `Disservin/chess-library` v0.9.12, pinned commit and hashes in
  [`VENDORED.md`](third_party/chess-library/VENDORED.md)). It supplies board
  state, move generation and make/unmake; no search or evaluation code from it
  or any other engine is used.
- **Never:** Stockfish/Lc0 code or weights, `python-chess`, human games, opening
  books, tablebases, external engine-generated training data.
- **Eval-only exception:** a frozen Stockfish binary may later be used **only**
  as an external test opponent, fully isolated from training, targets, code and
  data.

See [`docs/decisions.md`](docs/decisions.md) for ADR-001 (rules library),
ADR-002 (cloud-only builds) and ADR-003 (placeholder evaluator).

## Repository layout

```
Chessgo/
├─ PLAN.md                     full design, roadmap, risks, budget
├─ docs/decisions.md           architecture decision records
├─ cpp/
│  ├─ CMakeLists.txt           chessgo_core, chessgo-uci, chessgo-tests, CTest
│  ├─ include/chessgo/         types, game, evaluator, mcts, uci_engine
│  ├─ src/                     game, evaluator, mcts, uci_engine, uci_main
│  └─ tests/                   test_main.cpp (unity entry) + suites
├─ third_party/chess-library/  vendored MIT rules library + VENDORED.md
├─ tools/ce_runner.py          compile+run on Compiler Explorer (cloud build loop)
├─ python/tests/               test_uci_smoke.py (stdlib only)
└─ .github/workflows/ci.yml    Linux GCC, Linux ASan/UBSan, Windows MSVC
```

Planned for later phases: `python/chessgo/` (encoding, model, trainer, replay,
orchestration), `python/scripts/`, `configs/`, `tools/` match and benchmark
runners.

## Build and test

Builds and tests are done in the cloud — no local C++ toolchain is required
(ADR-002).

**GitHub Actions** runs the matrix (Linux GCC Release, Linux ASan/UBSan,
Windows MSVC Release) automatically on every push and pull request. Locally,
where a C++20 compiler and CMake ≥ 3.20 exist:

```sh
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCHESSGO_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure     # chessgo_quick, chessgo_full, uci_smoke
```

Or run the binaries directly:

```sh
./build/chessgo-tests --quick                  # skip heavy_* perft/stress
./build/chessgo-tests                          # full suite (~7 s native)
./build/chessgo-tests --filter=mcts_
python python/tests/test_uci_smoke.py build/chessgo-uci
```

**Compiler Explorer loop** (requires Python 3.10+; needs internet):

```sh
python tools/ce_runner.py cpp/tests/test_main.cpp -- --quick
python tools/ce_runner.py cpp/tests/test_main.cpp -- --filter=heavy_
python tools/ce_runner.py cpp/tests/test_main.cpp --compiler clang1910
```

Drive the real UCI entry point on Compiler Explorer with a command script:

```sh
python tools/ce_runner.py cpp/src/uci_main.cpp \
  --extra-source cpp/src/game.cpp --extra-source cpp/src/evaluator.cpp \
  --extra-source cpp/src/mcts.cpp --extra-source cpp/src/uci_engine.cpp \
  --stdin-file commands.txt
```

### Playing with the Phase 1 binary

`chessgo-uci` speaks a UCI subset; any UCI GUI can launch it. From a terminal:

```
uci
isready
position startpos moves e2e4 e7e5
go nodes 400
quit
```

Phase 1's placeholder evaluator makes it a material-grabbing toy, not a strong
engine. Real strength arrives with the neural self-play pipeline (Phase 2+).
