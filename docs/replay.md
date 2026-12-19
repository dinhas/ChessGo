# Replay shard format (v1) and replay window

Self-play writes one compact replay shard per game from C++
(`cpp/src/replay.cpp`, `cpp/src/selfplay.cpp`). Python verifies, indexes and
samples them (`python/chessgo/replay.py`). The format is fixed-size,
little-endian and self-checking so a session can restore its replay window from
a Hugging Face repo and detect corruption or truncation immediately.

## 1. File naming and sidecar

For game index `g` in worker `w` of generation `G`:

- shard: `shard_<G>_<w>_<g>.cgr`
- sidecar: `shard_<G>_<w>_<g>.cgr.json`

C++ writes the shard atomically (`.tmp` then rename) and then writes a small
JSON sidecar with the game outcome:

```json
{
  "file": "shard_12_0_3.cgr",
  "records": 187,
  "crc32": 305419896,
  "generation": 12,
  "worker": 0,
  "game": 3,
  "seed": 11805916207174113034,
  "result": 0,
  "reason": "fifty_move_rule",
  "adjudicated": false,
  "plies": 187
}
```

Fields:

| Field | Meaning |
|---|---|
| `file` | Shard file name (same directory as the sidecar). |
| `records` | Number of records in the shard (one per self-play ply). |
| `crc32` | Shard payload CRC32 (same value as header offset 36). |
| `generation` | Generation label passed to `chessgo-selfplay --generation`. |
| `worker` | Worker index (`--worker-id`). |
| `game` | Combined 32-bit game ID: `((worker & 0xFF) << 24) \| gameIndex`, identical to the shard header/record `gameId`; the file name separately carries `gameIndex` (`<g>` in `shard_<G>_<w>_<g>.cgr`, `0..games-1`). The sample above has worker `0`, so its combined ID equals the game index. |
| `seed` | 64-bit game seed: `configSeed + gameIndex * 0x9E3779B97F4A7C15` (mod 2^64). |
| `result` | Game outcome from White's perspective: `+1` White wins, `-1` Black wins, `0` draw. |
| `reason` | `checkmate`, `stalemate`, `insufficient_material`, `fifty_move_rule`, `threefold_repetition`, or `adjudication_cap`. |
| `adjudicated` | `true` when the game hit `--max-plies` without a terminal position; it is then scored as a draw for training. |
| `plies` | Number of records / played plies. |

Only checkmate produces a decisive self-play result; all other terminal reasons
and the ply cap are training draws (value `0`), with the cap additionally marked
by the adjudication flag.

## 2. Shard header (64 bytes)

All multi-byte integers are little-endian. Offsets are byte offsets from the
start of the file.

| Offset | Size | Type | Field | Value / meaning |
|---:|---:|---|---|---|
| 0 | 4 | u32 | magic | `0x31524743` = bytes `CGR1` |
| 4 | 2 | u16 | version | `1` |
| 6 | 2 | u16 | headerSize | `64` |
| 8 | 2 | u16 | recordSize | `592` |
| 10 | 2 | u16 | reserved | `0` |
| 12 | 4 | u32 | count | number of records |
| 16 | 4 | u32 | generation | generation label |
| 20 | 4 | u32 | workerId | worker index |
| 24 | 4 | u32 | gameId | `((workerId & 0xFF) << 24) \| (gameIndex & 0xFFFFFF)` |
| 28 | 8 | u64 | seed | 64-bit game seed |
| 36 | 4 | u32 | crc32 | CRC32 of the concatenated record bytes (`count × 592`) |
| 40 | 24 | — | reserved | all zero |

File size is exactly `64 + 592 × count` bytes. Readers reject wrong magic,
version, header/record sizes, truncation, trailing bytes and checksum
mismatches. Python additionally cross-checks sidecars against the shard header
(`load_sidecar_entries()`).

## 3. Record layout (592 bytes)

Offsets are within one record. The record layout is mirrored by the NumPy
structured dtype `RECORD_DTYPE` in `python/chessgo/replay.py` and by
`ReplayRecord` / `serializeRecord()` in C++.

| Offset | Size | Type | Field | Meaning |
|---:|---:|---|---|---|
| 0 | 448 | u8[448] | planes | bit-packed 56-plane position (`docs/encoding.md`) |
| 448 | 64 | u16[32] | policyIndex | up to 32 canonical policy indices, descending probability; unused slots `0xFFFF` |
| 512 | 64 | u16[32] | policyProbability | quantised probabilities `round(p * 65535)`, descending; `0` for unused slots |
| 576 | 1 | i8 | value | game outcome from the side-to-move's perspective: `+1` win, `0` draw, `-1` loss |
| 577 | 2 | u16 | ply | 0-based ply index within the game |
| 579 | 1 | u8 | flags | bit 0: side to move is Black; bit 1: game was adjudicated at the ply cap |
| 580 | 4 | u32 | gameId | same as header |
| 584 | 4 | u32 | generation | generation label |
| 588 | 4 | u32 | crc32 | CRC32 (IEEE 802.3, same as `zlib.crc32`) of bytes `0..587` |

Notes:

- The policy target comes from MCTS root visits after the search for that ply
  (`makePolicyTarget`, see `docs/encoding.md`). Stored probabilities are
  renormalised at training time after dividing by `65535.0`.
- `value` is filled in after the game ends: every record stores the outcome
  from that record's own side-to-move perspective (so values alternate sign
  along a decisive game). Adjudicated and drawn games store `0`.
- `flags` bit 0 is redundant with the encoded position (side to move) but lets
  analysis slice records without decoding planes.

## 4. Verification and sampling in Python

- `read_replay_header(path)` parses the 64-byte header and checks the declared
  size.
- `read_replay_shard(path, verify_records=True)` verifies magic/version/layout,
  exact file size, the shard CRC32 over the payload and (optionally) every
  record's CRC32. Failures raise `ReplayFormatError`.
- `ReplayBuffer` holds verified shards in memory and samples uniformly across
  all positions in the window (`sample_batch()`), returning float32 planes,
  int64 policy indices, float32 probabilities and int64 values.
- `write_replay_shard()` writes the identical layout from Python for tests and
  synthetic smoke shards; `make_synthetic_shard()` generates deterministic random
  shards for unit tests.

## 5. Replay window

The orchestrator keeps a window bounded by `state.max_replay_positions`
(default 2,000,000 locally, 4,000,000 in `configs/kaggle_smoke.yaml`):

- On restore, every shard listed in the manifest is downloaded and added.
- After self-play, new shards are verified record-by-record, added, and the
  buffer trims the **oldest** shards (in add order) until the window fits,
  always keeping at least one shard.
- Manifests list only the shards currently in the window, so trimmed shards are
  neither re-downloaded nor re-sampled in later sessions. Files remain in the
  remote store; there is no remote deletion. With the HF state backend, new
  shards and their JSON sidecars are uploaded together in a single
  `state/replay/bundles/<run>_gen<G>_step<S>_<n>.tar.gz` per publish and each
  manifest shard entry records its `bundle`; restores download the referenced
  bundles in parallel and extract only the listed shards.
- Shard metadata (records, crc32, generation, result, reason, adjudicated,
  plies) is carried into the manifest so a restore can detect mismatches
  between the manifest and the actual files.
