# Vendored third-party code

## Disservin/chess-library (rules layer)

| Field | Value |
|---|---|
| Upstream | <https://github.com/Disservin/chess-library> |
| Version | v0.9.12 |
| Commit | `e6ef6b7a54a38534864f4cdafe8354162cd3e23e` (2026-11-25) |
| License | MIT (see `LICENSE` in this directory) |
| Local modifications | **None** — files are byte-for-byte upstream |

Files:

| File | SHA-256 |
|---|---|
| `chess.hpp` | `de387ae9e154a46d05416fbb147a05028ac33473d35514dca38a121e25bec6aa` |
| `LICENSE` | `5860e7607afbf4c7e91bad5549b71d16fc4eceb90f0c671cd77a343ae7461a2a` |

### What it is used for

Only the **rules** layer: board representation, legal move generation,
make/unmake, Zobrist hashing, FEN parsing, attack/check queries, and the
repetition / insufficient-material / fifty-move queries. See `docs/decisions.md`
(ADR-001).

Everything else is ours: the wrapper in `cpp/include/chessgo/game.hpp` and
`cpp/src/game.cpp` (FEN validation, exact en-passant FEN/hash semantics via
`Board::makeMove<true>`, terminal priority, move history, strict UCI move
parsing), the MCTS, evaluators, UCI engine, and all future self-play, training
and evaluation code. No search or evaluation code from this or any other chess
project is used.

### Update procedure

1. Replace `chess.hpp` and `LICENSE` from the new upstream tag/commit.
2. Record the new commit and `Get-FileHash -Algorithm SHA256` values here.
3. Run the full test suite (`chessgo-tests`, including heavy perft) and the UCI
   smoke test; check `git diff` shows only the two vendored files changed.
4. Keep the library untouched in-tree; any adaptation belongs in our wrapper.
