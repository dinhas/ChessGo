# Dataset: `dddddfdssaer/chess-stockfish`

Hugging Face dataset (public): <https://huggingface.co/datasets/dddddfdssaer/chess-stockfish>

## Overview

This dataset holds all data for the Chessgo v3 RL fine-tuning campaign
(`docs/rl-v3-design.md`): the restored Stockfish-labelled SL corpus, its
compiled replay (`.cgr`) shards, the per-type RL start pools, evaluation
suites, the ECE calibration set, targeted SL rows, and SF-relabelled
defence positions. It contains **data only — no model weights**.

Sources/licenses: Lichess/chess-position-evaluations (CC0-1.0),
Lichess puzzles (CC0), nuriyev/lichess-elite (CC0),
lichess-org/chess-openings (CC0), EndgameAtlasBench FENs (CC-BY-4.0,
attribution in `rl_v3_pools/LICENSE-ATTRIBUTION.txt`).

## Layout

```
data/worker{1..4}/                 restored SL label corpus (7M rows total)
meta/worker{1..4}_summary.json     per-worker export summaries
rl_v3_pools/                       RL pools, suites, ECE, SL shards (below)
```

### `data/` — restored SL corpus (1.75M rows per worker)

| Path | Contents |
|---|---|
| `data/worker1/stockfish_labels.tsv` | labels TSV (304.8 MB) |
| `data/worker1/stockfish_clean.parquet` | cleaned parquet (154.4 MB) |
| `data/worker2/stockfish_labels.tsv` | labels TSV (281.1 MB) |
| `data/worker2/stockfish_clean.parquet` | cleaned parquet (146.8 MB) |
| `data/worker3/stockfish_labels.tsv` | labels TSV (275.3 MB) |
| `data/worker3/stockfish_clean.parquet` | cleaned parquet (143.2 MB) |
| `data/worker4/stockfish_labels.tsv` | labels TSV (271.5 MB) |
| `data/worker4/stockfish_clean.parquet` | cleaned parquet (142.5 MB) |

### `rl_v3_pools/sl_general_shards/` — SL reservoir (replay v3 `.cgr` shards)

Re-imported from the worker TSVs with `chessgo-slimport`. Its
`dataset_manifest.json` is byte-identical to the original dec23 import
(canonical-JSON SHA-256 `e1b2cf0e…`), so these are dec23's exact shards.

| Path | Contents |
|---|---|
| `sl_general_shards/dataset_manifest.json` | shard index, totals, CRC32 per shard |
| `sl_general_shards/train/sl_train_000000.cgr` … `…000680.cgr` | 681 train shards, 6,801,981 positions |
| `sl_general_shards/val/sl_val_000000.cgr` … `…000006.cgr` | 7 val shards, 69,249 positions |

Each `.cgr` has a `.cgr.json` sidecar. Total: 688 shards, 6,871,230 positions.

### `rl_v3_pools/sl_targeted_shards/` — targeted SL shards

Imported from `sl_targeted.tsv` (60,000 rows → 59,601 positions).

| Path | Contents |
|---|---|
| `sl_targeted.tsv` | targeted FEN/best-move/value rows (60,000) |
| `sl_targeted_shards/dataset_manifest.json` | shard index + totals |
| `sl_targeted_shards/train/sl_train_000000.cgr` … `…000005.cgr` | 6 train shards, 58,992 positions |
| `sl_targeted_shards/val/sl_val_000000.cgr` | 1 val shard, 609 positions |

### `rl_v3_pools/` — starts, suites, ECE, eval, candidates

Start pools are JSONL: `{start_fen, prefix_moves, expected_fen, type, source, …}`
(`start_fen` may be null = startpos + `prefix_moves` replay).

| File | Rows | Contents |
|---|---|---|
| `starts_type_1.jsonl` | 12,076 | opening starts (type 1) |
| `starts_type_2.jsonl` | 8,808 | sharp/tactical starts (type 2) |
| `starts_type_3.jsonl` | 11,662 | worse/defence starts (type 3) |
| `starts_type_4.jsonl` | 8,995 | conversion starts (type 4) |
| `starts_type_5.jsonl` | 58,689 | endgame starts (type 5) |
| `starts_type_6.jsonl` | 58,110 | history/clock starts (type 6) |
| `starts_type_7.jsonl` | 2,000 | Phase-B placeholder starts (type 7) |
| `suite_tactics.jsonl` | 400 | move-choice suite |
| `suite_king_safety.jsonl` | 400 | move-choice suite |
| `suite_conversion.jsonl` | 400 | move-choice suite |
| `suite_defence.jsonl` | 400 | move-choice suite |
| `suite_rules.jsonl` | 400 | rules-edge-case suite |
| `suite_opening_regret.jsonl` | 200 | report-only opening suite |
| `ece_candidates.jsonl` | 4,000 | ECE calibration set `{fen, label_cp, sf_score, construction}` |
| `eval_starts.jsonl` | 2,200 | held-out match-gate starts |
| `t3_sf_relabelled.jsonl` | 6,780 | SF-relabelled defence positions |
| `targeted_candidates.jsonl` | 60,000 | targeted SL candidates (source of `sl_targeted.tsv`) |

Suites are JSONL: `{suite, fen, moves, color, acceptable_moves, note}`.

Candidate/source pools (intermediate builder inputs, also published):

`t1_eco_prefixes.jsonl`, `t1_elite_prefixes.jsonl`, `t2_sharp_candidates.jsonl`,
`t3_worse_candidates.jsonl`, `t4_conversion_candidates.jsonl`,
`t5_endgame_candidates.jsonl`, `t6_bare_counter.jsonl`, `t6_elite_natural.jsonl`,
`t6_synthetic.jsonl`, `puzzle_candidates.jsonl`, `outpost_candidates.jsonl`,
`stalemate_traps.jsonl`.

### `rl_v3_pools/` — manifests and audits

| File | Contents |
|---|---|
| `pools_manifest.json` | pool counts, sources/licenses, sentinel audit, Stockfish info |
| `restore_manifest.json` | worker restore record (Kaggle save versions 2–5) |
| `sentinel_audit.json` | mate/cp sanity audit over the 7M rows (`mate_eq_0 = 0`) |
| `elite_audit.json`, `evals_audit.json`, `puzzle_counts.json` | builder audits |
| `stockfish_sha256.json` | frozen Stockfish binary hash record |
| `LICENSE-ATTRIBUTION.txt` | source/license attribution |

## Notes

- Type 0 (standard startpos) has no file by design — C++ self-play starts
  from the default position.
- `pools_manifest.json` counts predate the final fixup files, so its
  `suites`/`ece`/`sl_targeted` counts read `0` even though those files are
  present (counts above).
