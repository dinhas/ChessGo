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
