# Position encoding and policy index (format v1)

The C++ encoder is authoritative: self-play, replay records and the neural
inference protocol all carry its 448-byte bit-packed positions and its 16-bit
policy indices. Python decodes those bytes for training and tests; it never
re-encodes a board of its own. Constants live in
`cpp/include/chessgo/encoding.hpp`, `cpp/src/encoding.cpp` and
`python/chessgo/constants.py`.

## 1. Orientation

Every position is seen from the **side to move**:

- White to move: oriented square index = actual square index (`a1 = 0`, `h8 = 63`).
- Black to move: oriented square index = `actual ^ 56`. Since `56 = 0b111000`,
  this flips only the rank bits and keeps files unchanged (`a`-file stays the
  `a`-file, kingside stays the `h`-side). Both colours therefore share the same
  castling and promotion geometry.

For Black, all 56 planes are built from the rank-flipped board. Piece planes are
always ordered as *current player's pieces first, opponent's pieces second*.
History planes reuse the current position's perspective: historical snapshots
are stored with the same colour ordering and the same rank flip as the current
board, not re-oriented to whoever was to move at that earlier ply.

## 2. Tensor and byte layout

- Shape: `(56, 8, 8)` binary planes, or `(56, 8, 8)` in row-major
  `(plane, rank, file)` order in NumPy.
- Packed size: `56 × 8 = 448` bytes per position, plane-major.
- Plane `p` occupies bytes `[8p, 8p + 8)`. In that 8-byte block, byte `8p + r`
  holds oriented rank `r` (0 = rank 1 or 8 depending on orientation), with bit
  `f` = oriented file `f` (LSB = `a`-file). Equivalently, within plane `p` the
  little-endian 64-bit word has bit `s` set for oriented square
  `s = 8 * rank + file`.

This matches `numpy.packbits(bitorder="little")` / `unpackbits(bitorder="little")`
on the last two axes and `EncodedPosition::bytes()` in C++.

## 3. Planes

| Plane(s) | Meaning |
|---|---|
| `0..47` | 4 history plies × 12 piece planes. Ply `h = 0` is the current position, `h = 1` is one ply ago, up to `h = 3`. Within a ply: current player `P, N, B, R, Q, K` in planes `12h + 0..5`, opponent `P, N, B, R, Q, K` in planes `12h + 6..11`. |
| `48` | Current player kingside castling right (all 64 bits set if available, else zero). |
| `49` | Current player queenside castling right. |
| `50` | Opponent kingside castling right. |
| `51` | Opponent queenside castling right. |
| `52` | En-passant target square (single bit at the oriented square), zero if none. The rules wrapper uses exact en-passant semantics, so the square is present only when an en-passant capture is actually legal. |
| `53` | Halfmove clock `>= 50` (fifty-move counter; all 64 bits if true, else zero). |
| `54` | Current position has occurred before (twofold repetition; `chess::Board::isRepetition(1)`), all 64 bits if true. |
| `55` | Clock/repetition metadata (formerly padding; see below): thermometer bits `0..62` for the halfmove clock scaled to the 100-ply fifty-move horizon, plus bit `63` = position has occurred at least twice before (threefold available; `isRepetition(2)`). |

Plane 55 detail: bit `i` (`0 <= i <= 62`) is set iff `i < ceil(63 * clock / 100)`,
so the popcount of bits `0..62` grows monotonically with the halfmove clock
(0 at clock 0, 63 at clock >= 100) — a graded within-format clock signal
instead of only the binary `>= 50` flag, keeping the fixed 56-plane /
448-byte layout and replay record size unchanged. Because plane 55 was
previously always zero, replay shards written before this change carry a
stale (all-zero) plane 55 and should be regenerated for campaigns rather
than mixed with new shards; the tensor shape and byte layout are unchanged.

History handling:

- `PositionHistory` is a ring buffer of the last 4 `PositionSnapshot`s. `at(0)` is
  the newest snapshot (the current position); `at(k)` for `k >= size()` is
  missing and those planes stay zero. Callers push the new board after every
  move.
- `encodePosition(board, history)` uses `history` for planes `0..47`. If the
  history is empty (for example with `encodePosition(board)`), ply `h = 0` is
  filled from `board` itself and plies `h = 1..3` stay zero.
- Castling, en passant, halfmove and repetition metadata always come from the
  current `board`, never from historical snapshots.

## 4. Canonical policy index

A move is encoded as a 16-bit integer, using oriented squares:

```
policy_index = (promoClass << 12) | (from << 6) | to
```

| Bits | Field | Values |
|---|---|---|
| `0..5` | `to` | oriented destination square `0..63` |
| `6..11` | `from` | oriented origin square `0..63` |
| `12..14` | `promoClass` | `0` non-promotion, `1` queen, `2` rook, `3` bishop, `4` knight (`5..7` unused) |

- **Castling** is encoded as the king's destination square: `g`-file for
  kingside, `c`-file for queenside (`to` = oriented `g1/g8` or `c1/c8`).
  `chess-library` represents castling as king-to-rook; `policyIndex()` converts
  it.
- **Promotions** encode the promotion piece class in bits `12..14`.
- The valid range is `0..20479` (`MAX_POLICY_INDEX = (4 << 12) | (63 << 6) | 63`).
  The value `0xFFFF` (`INVALID_POLICY_INDEX`) marks an empty slot in a sparse
  replay target.

### Model logits

The Mini network never materialises a 20480-way softmax over all actions.
Instead it produces:

- `base_logits` of shape `(B, 4096)`, indexed by `from * 64 + to`;
- a global `promo_bias` of shape `(4,)`, one bias per promotion class
  (queen, rook, bishop, knight).

The logit for canonical index `(promoClass << 12) | (from << 6) | to` is

```
base_logits[from * 64 + to] + (promoClass > 0 ? promo_bias[promoClass - 1] : 0)
```

`gather_action_logits()` in `python/chessgo/model.py` implements this; the C++
inference protocol sends only the legal action indices so the server gathers
exactly those logits.

## 5. Policy target from root statistics

After each MCTS move, `makePolicyTarget()` converts the root child statistics
into the sparse training target stored in replay (`topK = 32`):

1. Weight each legal move by its root visit count; if **no** visits were
   recorded at all, fall back to the root prior; if both visits and priors are
   zero, every legal move gets weight `1`.
2. Sort by descending weight, breaking ties by ascending policy index.
3. Keep up to 32 entries and renormalise their weights to sum to 1.
4. Quantise each probability to `uint16`: `round(fraction * 65535)`, clamped to
   `[0, 65535]`; a positive-weight entry whose rounded value would be zero is
   raised to `1`. The stored values therefore sum to approximately 65535.
5. Unused slots are `policyIndex = 0xFFFF`, `policyProbability = 0`.

The trainer divides stored probabilities by `65535.0`, renormalises over the
valid slots, maps them onto the full legal-move set stored in replay v2 (all
other legal moves get target probability `0`), and computes cross-entropy over
all legal moves (see `docs/replay.md` and ADR-004/ADR-007).

Self-play also stores the **full legal-move list** for each position in replay
v2 via `makeLegalMoveIndices(visits, perspective)`: it maps every legal root
move to its canonical 16-bit policy index, sorts it, rejects duplicates and
rejects more than `kMaxLegalMoves` (256) entries. Python consumes this list as
`legal_move_count` / `legal_move_index` and never derives legal moves itself.

## 6. Python helpers

`python/chessgo/encoding.py` provides:

- `pack_planes(planes) -> bytes`, `unpack_planes(bytes) -> (56, 8, 8)`,
  `unpack_planes_batch(bytes_array) -> (N, 56, 8, 8)`;
- `encode_policy_index(from_sq, to_sq, promo_class)` and
  `decode_policy_index(index)` (oriented squares, same fields as C++);
- constants for plane count, byte count and policy ranges in
  `python/chessgo/constants.py`.

Round-trip and bit-order tests live in `python/tests/test_encoding_replay.py`;
C++ encoding/quantisation tests live in `cpp/tests/test_encoding.cpp`.
