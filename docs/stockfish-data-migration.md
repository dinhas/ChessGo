# Stockfish SL data migration plan

Switch ChessGo v1 supervised training from human games
(`nuriyev/lichess-elite`, played move + game-result labels) to
**Stockfish-labelled positions** (best move + engine evaluation per position),
with **no move history** in the model featureset.

Status: implemented. The 20-plane featureset migration landed in
`fefbd3a` (replay v3, 820-byte records, `CODE_VERSION` bumped — ADR-011);
the 7M-position dataset was prepared with
`notebooks/prepare_lichess_elite_sl.ipynb` (4 parallel workers,
`data/worker{1..4}/stockfish_labels.tsv`); and
`notebooks/train_sl_kaggle_cpu.ipynb` now downloads + merges those TSVs and
imports with `chessgo-slimport --format fen`. The plan text below is kept as
the historical record of the decisions.

## 1. Decisions

### 1.1 History: none — model input shrinks from 56 planes to 20 planes

Chosen featureset (clean break, replaces the 56-plane layout in
`docs/encoding.md`):

| New plane(s) | Meaning | Old plane(s) |
|---|---|---|
| `0..11` | Current position only: side-to-move pieces `P N B R Q K`, then opponent `P N B R Q K` | `0..11` |
| `12` | Current-player kingside castling | `48` |
| `13` | Current-player queenside castling | `49` |
| `14` | Opponent kingside castling | `50` |
| `15` | Opponent queenside castling | `51` |
| `16` | En-passant target square (exact semantics, as today) | `52` |
| `17` | Halfmove clock `>= 50` | `53` |
| `18` | Twofold repetition (`isRepetition(1)`) | `54` |
| `19` | Halfmove thermometer bits `0..62` + threefold bit `63` | `55` |

Why shrink the format instead of keeping 56 planes with zero-filled history:

- Training would see history planes always zero, but UCI/MCTS/self-play
  inference always feeds real history — a train/play mismatch. The first-conv
  weights for dead input channels receive no gradient, so they stay near
  random init and inject noise at play time.
- 36 of 56 planes were near-copies of the current board; chess is Markov in
  (board, castling, en-passant, halfmove clock, repetition counts), and
  threefold detection remains in the rules/MCTS layer plus planes `18`/`19`.
- Smaller records: plane bytes `448 -> 160`, replay record `1108 -> 820`
  bytes. At 7M positions: ~5.7 GB of shards instead of ~7.8 GB.

Consequences (all intended, do them together):

- New replay format version (v3): record size and field offsets change
  (everything after the plane bytes shifts by -288). Old `.cgr` shards are
  invalid and must be regenerated — acceptable, the dataset is regenerated
  anyway.
- `CGN1` inference frames carry 160 plane bytes per position instead of 448.
- Existing checkpoints are incompatible (input shape changes). Bump
  `CODE_VERSION` in `python/chessgo/trainer.py` as part of the migration.
- Record as a new ADR (ADR-011) superseding the plane layout in ADR-004.

Files that must change for the featureset migration (central constants make
this smaller than it looks):

- `cpp/include/chessgo/encoding.hpp` — `kInputPlanes 56 -> 20`
  (`kEncodedBytes` follows automatically: 160).
- `cpp/src/encoding.cpp` — `encodePosition`: drop the history loop, write the
  current snapshot to planes `0..11`, remap metadata planes `48..55` to
  `12..19`. The no-history overload becomes the only path; callers
  (`slimport`, `selfplay`, `neural_client`, `mcts`, `uci_engine`) stop passing
  `PositionHistory` for encoding (MCTS/UCI may keep tracking it internally
  for repetition, but it no longer enters the tensor).
- `cpp/include/chessgo/replay.hpp` / `cpp/src/replay.cpp` — record size
  `1108 -> 820`, offsets after plane bytes shift by -288, CRC offset moves.
- `python/chessgo/constants.py` — `INPUT_PLANES 56 -> 20`
  (`ENCODED_BYTES` follows: 160). `python/chessgo/encoding.py` and
  `model.py` already derive shapes/stem channels from this constant.
- `python/chessgo/replay.py` — offset table (line ~68) and any hard-coded
  `448`/`1104` values.
- `python/chessgo/protocol.py`, `cpp/include/chessgo/neural_client.hpp` —
  doc comments / any literal 448s (lengths derive from the constants).
- Tests: `cpp/tests/test_encoding.cpp`, `cpp/tests/test_replay.cpp`
  (unity build), `python/tests/test_encoding_replay.py`, protocol/e2e smoke
  scripts. Expectations for planes `12..47` (history) are deleted; metadata
  assertions move to planes `12..19`.
- Docs: `docs/encoding.md`, `docs/replay.md`, `docs/inference-protocol.md`,
  `README.md` status lines, and the new ADR.

The dataset export below (TSV for `chessgo-slimport --format fen`) is
independent of plane count — `slimport` FEN mode already encodes the current
board only, so the notebook work can land before or after the migration;
only the final training run must use migrated code end-to-end (importer,
inference server, UCI) with no 56-plane shards mixed in.

### 1.2 Source dataset: `Lichess/chess-position-evaluations`

Chosen (verified against the dataset card + viewer schema):

- Official Lichess mirror of the Lichess evaluation database, **CC0-1.0**.
  (The card's usage snippet says `Lichess/chess-evaluations` — that id is a
  typo on the card; the real id is `Lichess/chess-position-evaluations`.)
- 1,003,347,246 rows / 416,442,401 unique positions; **stream** it and cap
  the export at exactly `TARGET_POSITIONS = 7_000_000` accepted positions —
  do not download the full 44 GB.
- Row fields: `fen` (4-field: pieces, side to move, castling, en-passant),
  `line` (**UCI** principal variation — first token is the best move),
  `depth` (uint8), `knodes` (int32), `cp` (int16), `mate` (int8).
- It is a *denormalized* dump: rows for the same FEN (the MultiPV lines of
  one search) are consecutive, each with its own `line`/`cp`. Grouping them
  gives soft top-k policy targets for free.
- `cp`/`mate` are from **White's perspective** (e.g. a Black-to-move mate
  line still has positive `mate` when White mates). The notebook must flip
  the sign for Black-to-move positions to get side-to-move scores, which is
  what `chessgo-slimport` FEN mode expects.
- Caveat to record in provenance: evaluations were produced by various
  Stockfish versions running in users' browsers on the Lichess analysis
  board, at varying depths. Gate quality with `knodes` (more meaningful
  than the inflated browser `depth`, which reaches 245 in endgames).

Rejected alternatives:

- `artist/chess-stockfish-analysis` — depth-20, top-3 UCI + scores, ideal
  schema, but only 2,516,094 rows (< 7M) and no license/README.
- `Pawitt/stockfish-policy` — perfect schema, but 100k rows, 10k nodes.
- `Joeyfully/chess-stockfish-il-10m-d10-mpv5` — 10M rows, MultiPV 5, but
  custom `.pt` tensor shards (own 18-plane encoding, action ids) that the
  notebook would have to reverse-decode to FEN/UCI.
- `bingbangboom/stockfish-evaluation-SAN` — same Lichess source, 41M rows,
  CC0, but best move in SAN and eval as a pawn/mate string: slower, messier
  conversion than the official UCI/`cp` fields.
- `thomas-schweich/pawn-stockfish-100m` — per-move evals exist, but the
  `nodes_1024` tier alone is a ~203 GB download in PAWN's own format.
- `mateuszgrzyb/lichess-stockfish-normalized` — eval-only (the `line`
  field was stripped): no best move, cannot train the policy head.
- `official-stockfish/fishtest_pgns` — annotated PGN (eval in comments) is
  the history-preserving route; superseded by the no-history decision, and
  1.1 TB total.

## 2. Changes to `notebooks/prepare_lichess_elite_sl.ipynb`

Rename the working copy to e.g. `prepare_stockfish_sl.ipynb`. Section by
section:

### §2 Configuration (replace wholesale)

- `SOURCE_DATASET = "Lichess/chess-position-evaluations"`, split `train`.
- `TARGET_REPO`: same repo as today (old contents are deleted by the new
  cell in §3 below before anything is pushed).
- Remove Elo/result/termination/speed filters. Add:
  - `TARGET_POSITIONS = 7_000_000` (accepted, after all filters)
  - `MIN_KNODES = 20_000`, `MIN_DEPTH = 12` (starting gates — verify the
    acceptance rate on a 100k-row scan first and tune; see §7 below)
  - `MAX_SCAN_ROWS = 40_000_000` (stop streaming if filters reject too much)
  - `MULTIPV_TOPK = 8`, `SOFT_TEMP_CP = 100.0`
  - `SCAN_OFFSETS`: start streaming at several row offsets (e.g. every
    100M rows) instead of only row 0, so the 7M are not one alphabetical
    corner of the dump. With the `datasets` streaming API use sliced
    splits (`split=f"train[{a}:{b}]"`); fall back to
    `ds.shuffle(seed=..., buffer_size=200_000)` if slicing is unavailable
    in the installed version. Note: shuffling breaks the consecutive-FEN
    grouping — with the fallback, keep only the best row per FEN and set
    `MULTIPV_TOPK` targets from that single line (one-hot).
  - `OUT_DIR = Path("prepared_stockfish_sl")`,
    `EXPORT_TSV_PATH = OUT_DIR / "stockfish_labels.tsv"`,
    `EXPORT_PARQUET_PATH = OUT_DIR / "stockfish_clean.parquet"`,
    `EXPORT_SUMMARY_PATH = OUT_DIR / "summary.json"`.

### §3 NEW: delete the current Hugging Face dataset (add this cell)

Run once, before re-pushing. Guarded by an explicit flag so it cannot fire
by accident; deleting the repo is irreversible (files, history, downloads).

```python
# ---- Delete the OLD human-games dataset from Hugging Face (one-time) ----
DELETE_OLD_HF_DATASET = False   # <-- set True to actually delete

if DELETE_OLD_HF_DATASET:
    assert HF_TOKEN, "HF_TOKEN with write access is required"
    assert TARGET_REPO and "chessgo" in TARGET_REPO.lower(), TARGET_REPO
    api_del = HfApi(token=HF_TOKEN)
    print("deleting old dataset repo:", TARGET_REPO)
    api_del.delete_repo(repo_id=TARGET_REPO, repo_type="dataset")
    print("deleted. recreating empty private/public repo...")
    api_del.create_repo(
        repo_id=TARGET_REPO, repo_type="dataset",
        private=PRIVATE_REPO, exist_ok=True, token=HF_TOKEN,
    )
    print("done:", TARGET_REPO)
else:
    print("DELETE_OLD_HF_DATASET=False — old HF dataset kept. "
          "The push cell would then ADD files next to the old "
          "elite_clean.pgn/parquet; set the flag (or delete manually) "
          "before pushing the Stockfish dataset.")
```

(Deleting per-file with `api.delete_file("pgn/elite_clean.pgn", ...)` is the
gentler variant if the repo should keep its other files/history.)

### §4 Metadata inspection — keep, update expectations

Same cell; expected features are now
`fen, line, depth, knodes, cp, mate` and `num_examples = 1_003_347_246`.

### §5 Load — change to capped streaming over offsets

```python
ds = load_dataset(
    SOURCE_DATASET, split=f"train[{SCAN_OFFSETS[0]}:{SCAN_OFFSETS[0]+MAX_SCAN_ROWS}]",
    streaming=True,
)
```

(Or iterate the offset slices in sequence in §7. Do **not** load without
`streaming=True` — the full download is ~44 GB.)

### §6 Cleaning helpers — replace `clean_row`/`row_to_pgn` entirely

New logic:

- Group consecutive rows with the same `fen` (one search's MultiPV lines).
  For each distinct `line` first-move (UCI) keep the best score; the best
  move is the first token of the highest-scoring line.
- Side-to-move score: `stm_sign = +1 if fen.split()[1] == "w" else -1`.
  - `cp` present: `stm_cp = stm_sign * cp`
  - `mate` present: convert to a cp-like score (White perspective first):
    `m > 0` (White mates): `1500 - 10*m`; `m < 0`: `-1500 + 10*abs(m)`;
    then apply `stm_sign`. Mate rows use clamped ±1500-scale scores — for
    the WDL target only the sign matters (`--cp-win-threshold 100`).
  - Soft weights: `w_i = exp(-(best_cp - cp_i) / SOFT_TEMP_CP)` over the
    top-`MULTIPV_TOPK` distinct moves, best move weight 1.0.
- Row filters: `knodes >= MIN_KNODES`, `depth >= MIN_DEPTH`, non-empty
  `line`, legal-looking best move (full legality is re-validated by the C++
  importer; the §10 sample cell spot-checks with python-chess).
- Position FEN for export: `fen + " 0 1"` (source FENs carry only 4 fields;
  halfmove/fullmove are unknown, so clock planes read 0 — recorded caveat).
- `game_key`: use the FEN itself (positions are deduplicated, so the
  importer's hash split is a per-position split with no exact-FEN leakage).

Export record per position:

```python
{
  "fen": fen + " 0 1",
  "best_move_uci": best_move,
  "stm_cp": stm_cp_best,
  "soft_targets": "e2e4:1.0,d2d4:0.42,...",   # uci:weight pairs
  "game_key": fen,
  "depth": depth, "knodes": knodes,
}
```

### §7 Stream/clean/cap — replace

Iterate the stream; maintain the current FEN group; flush a group when the
FEN changes (or the stream ends); apply §6 filters; dedupe FENs with a
`seen_fens` set (continuous stream + offsets can overlap); stop at
`TARGET_POSITIONS` accepted or `MAX_SCAN_ROWS` scanned. Track drop-reason
stats like the old cell (low knodes/depth, empty line, duplicate fen).
Spot-check first: run with `TARGET_POSITIONS=10_000` to measure acceptance
rate and rows/sec before committing to the 7M run.

### §8 Build cleaned dataset — same shape, new columns

`pd.DataFrame(clean_rows)` with the §6 columns above; dedupe on `fen`;
report adds `depth`/`knodes` percentiles and `stm_cp` distribution instead
of Elo/results.

### §9 Export — TSV for `chessgo-slimport --format fen` (replaces PGN export)

One line per position, tab-separated, exactly the columns
`cpp/src/slimport.cpp` (`importFenFile`) parses:

```
<fen>\t<best_move_uci>\tcp:<stm_cp>\t<move:weight,...>\t<game_key>
```

```python
with EXPORT_TSV_PATH.open("w", encoding="utf-8", newline="\n") as f:
    for r in export_rows:
        f.write(f"{r['fen']}\t{r['best_move_uci']}\tcp:{r['stm_cp']}\t"
                f"{r['soft_targets']}\t{r['game_key']}\n")
```

Expected size: ~7M rows × ~120 chars ≈ 0.9 GB.

### §10 Sanity check — retarget at the TSV

Sample ~200 exported rows: `chess.Board(fen)`, assert best move is legal,
parse the soft-target moves, and assert perspective handling on a known
mate row (Black-to-move FEN with `mate > 0` in the source must export a
negative `stm_cp`). Keep python-chess sample-only — it is far too slow for
7M rows in the notebook; the C++ importer validates every row anyway.

### §11 Save parquet — keep

`df.to_parquet(EXPORT_PARQUET_PATH)` as today (columns from §8).

### §12 Push to Hugging Face — replace PGN upload with TSV

After the §3 delete cell has run: push the parquet dataset as today, then
upload `stockfish_labels.tsv` to `data/stockfish_labels.tsv` in the repo
plus `meta/summary.json`. Commit messages: "Add Stockfish-labelled ChessGo
SL dataset (7M positions, Lichess evaluations CC0)".

### §13 Dataset card — rewrite provenance

Source `Lichess/chess-position-evaluations`, license CC0-1.0, note the
browser-Stockfish caveat, no-history FEN caveat (counters set to `0 1`),
filters (`MIN_KNODES`/`MIN_DEPTH`/dedupe), soft-target temperature, and the
`--format fen` import command from §3 below.

### §14 Next step — import + train commands change

```bash
./build/chessgo-slimport --format fen \
  --input prepared_stockfish_sl/stockfish_labels.tsv \
  --output-dir data/sl_stockfish_v1 \
  --source "Lichess/chess-position-evaluations (cleaned, see docs/stockfish-data-migration.md)" \
  --license CC0-1.0 \
  --cp-win-threshold 100 \
  --train-ratio 0.95 --val-ratio 0.05 --test-ratio 0.0 \
  --shard-size 10000 --max-positions 7000000

python python/scripts/train_sl.py --config configs/sl_kaggle_cpu.yaml \
  --data-dir data/sl_stockfish_v1 --work-dir runs/sl_stockfish_v1
```

7M positions ≈ 700 shards ≈ 5.7 GB (20-plane records) — fits Kaggle
`/kaggle/working` (20 GB) together with the ~0.9 GB TSV. Update the
pool-size comments in `configs/sl_kaggle_cpu.yaml` (written for ~5M) when
the training run is configured. `notebooks/train_sl_kaggle_cpu.ipynb` must
be updated in step: it currently downloads `pgn/elite_clean.pgn` and runs
`--format pgn` — change to the TSV path + `--format fen`, and delete the
PGN dedupe step (positions arrive deduplicated).

## 3. Risks / checks before the full 7M run

1. **Perspective sign** — verify with the §10 mate-row assertion on real
   samples before trusting `stm_cp` (a sign flip here poisons every value
   label for Black-to-move positions).
2. **Acceptance rate** — `MIN_KNODES=20_000`/`MIN_DEPTH=12` are starting
   guesses; measure on a 100k-row scan. If acceptance is <10%, 7M accepted
   needs >70M scanned rows — streaming time on Kaggle CPU is the constraint.
3. **Grouping assumption** — confirm same-FEN rows are consecutive in (at
   least) the first shards; if the dump ordering changes, dedupe still
   works but soft targets degrade to one-hot best move. Acceptable fallback.
4. **Distribution** — Lichess analysis positions skew toward endgames,
   studies and analysed openings vs normal game play. Accept for v1 SL;
   self-play RL fine-tuning afterwards is the corrective stage (ADR-009).
5. **Plane migration ordering** — do not train the final model until the
   20-plane migration (§1.1) is implemented consistently in importer,
   inference server and UCI; a 56-plane prototype run on zero-history
   shards is only for pipeline smoke-testing.
