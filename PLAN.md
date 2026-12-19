# Chessgo — Supervised-Learning-First Neural Chess Engine (v1 plan, optional self-play RL)

**Status:** Phase 2 implemented 2026-12-19 — end-to-end tiny self-play RL loop + Kaggle harness (C++ encoding/replay v2, batched self-play and match binaries, `CGN1` neural bridge, Mini 4×64 network + dynamic-step trainer with full-legal policy CE and recency sampling, coalescing inference server, stateless HF/local state orchestration with manifest CAS publishing, promotion gate and time guards). Phase 1 (rules wrapper, PUCT MCTS core, UCI shell) is verified and CI-green on `7e273c5`; Phase 2 is green locally/CE and all four GitHub Actions jobs (Linux GCC Release full + CTest, Linux ASan/UBSan quick, Python 3.12 CPU PyTorch unit + real-binary e2e smoke, Windows MSVC full) passed on `6f72172`. **Plan revised 2026-12-19 for v1:** ship a complete, playable neural chess engine via **supervised-learning (SL) pretraining** on public data and/or engine labels, with optional self-play RL fine-tuning on the same model afterwards (ADR-009). The pure-from-scratch / self-play-only constraint is lifted for v1; engineering invariants stay (C++ authoritative encoding/legality/policy indices, replay v2, tests/CI, stateless resumable state). **Next:** implement the SL data importer, SL training script, and neural UCI path. The existing Kaggle smoke session remains useful for throughput/RL validation but is no longer the v1 gate.
**Date:** 2026-12-19 (revised for the v1 SL-first plan; first version 2026-12-18)
**Workspace:** `C:\Users\Geeth\Desktop\Chessgo` (`PLAN.md`, `README.md`, `cpp/`, `configs/`, `docs/`, `python/`, `third_party/chess-library/`, `tools/ce_runner.py`, `.github/workflows/ci.yml`)

---

## 1. Executive summary

**Goal (v1):** Ship a complete, working neural chess engine — rules, search, training, evaluation, checkpoints and a playable neural UCI engine — **quickly and reproducibly**. v1 uses **supervised-learning (SL) pretraining** on public chess data and/or engine labels, followed optionally by self-play RL fine-tuning on the same network. It is not required to be pure from-scratch or self-play-only (ADR-009).

**Long-term / advanced (optional):** After v1 is done, continue improving the same architecture with self-play RL, larger models/training and rented GPUs if interested. The AlphaZero-style loop already implemented in Phase 2 is the starting point for that stage, not a prerequisite for v1.

**Actual compute available:** Kaggle notebooks with 2× NVIDIA T4 (16 GB each), 4 CPU cores, about 30 GB RAM, a 20-hour weekly budget and a 9-hour per-session cap; TPU v3-8 also available; a weak school laptop (4-core Pentium, 3.8 GB RAM, no CUDA) for coding and light testing. GPU queue waits can be long; CPU-only Kaggle sessions and the laptop are usable for data preparation, tests and a tiny SL prototype, while real training should use GPU windows or, if queueing blocks v1, a cheap rented GPU.

**Bottom line (v1):**

1. **SL is much cheaper per training position than self-play MCTS**, so a usable v1 checkpoint can be produced with far less compute than a pure RL campaign. A Mini model can even be prototyped on CPU (roughly 46–50 positions/s on 4 laptop threads); serious Mini/Base training still wants a GPU.
2. **The existing Phase 2 assets are reusable:** 56-plane encoding, replay v2 shards, model, Trainer, checkpoints and evaluation/matches all stay. What is new is an SL shard importer, an SL training entry point and neural inference in the UCI engine.
3. **RL fine-tuning is a second stage, not the definition of v1.** If SL already gives a playable engine, v1 ships; RL can then be tested as a warm-start improvement on the same checkpoint. External data/engine labels do not change the rule that the engine and its neural architecture/training loop are ours; no third-party neural weights or engine code are vendored.

---

## 2. Decisions and constraints (revised 2026-12-19 for v1)

| Item | Locked decision (v1) |
|---|---|
| Target | **Ship a complete, playable neural chess engine (v1)** with a reproducible SL → optional-RL pipeline. The v1 strength gate is modest and concrete: legal, sensible play; clearly beats random and the placeholder material evaluator in fixed-visit matches. Long-term strength scaling is optional/advanced. |
| Purity / scope | **Relaxed for v1 (ADR-009).** All engine/search/network/training/UCI code is ours except the pinned MIT rules library. External **training data** is allowed: public human games (e.g. Lichess database), external engine-generated labels (e.g. a frozen Stockfish binary), and our own self-play. No third-party neural network weights and no Stockfish/Lc0 code are linked or copied into the engine. |
| Training signal | **SL first:** policy cross-entropy toward played/best moves and WDL value from game outcomes/engine evaluations. **Then optional RL fine-tuning** using self-play MCTS targets and game outcomes on the same model. |
| Data handling | Record source, license and preprocessing; split train/validation/test by game; filter/deduplicate. Keep evaluation matches isolated from training data. C++ remains authoritative for encoding, legal-move sets and policy indices; Python never derives legal moves. |
| Evaluation | Internal matches vs random/material/previous checkpoints plus an optional frozen Stockfish binary as an external test opponent or SL labeler. Labeling jobs and evaluation matches are isolated from each other and from training targets. |
| Compute | Kaggle 2×T4 (20 h/week = 40 T4-GPU-hours/week, 9 h/session cap) for real SL/RL training when available; Kaggle CPU/local CPU for data preparation, tests and tiny Mini SL prototypes; optional cheap rented GPU if queue waits block v1. TPU deferred. |
| TPU | Optional, deferred. Not in the v1 critical path. |
| Laptop | Development, correctness tests, tiny SL prototypes/smoke tests; not for serious training. |
| Commercial use | None; personal project. |
| Rules layer | **Pinned 2026-12-18:** vendor MIT `Disservin/chess-library` v0.9.12 (commit `e6ef6b7a…`, unmodified) in `third_party/chess-library/`, used only for board state, legal move generation, make/unmake and hashing; all surrounding rules logic (FEN validation, exact-en-passant wrapper, terminal priority, UCI move handling) is ours. See ADR-001. |
| Build environment | **Cloud builds only** — Compiler Explorer compile+execute API via `tools/ce_runner.py` for iteration, GitHub Actions CI for the authoritative Linux/Windows matrix. No local compiler install; the installed WSL distro is not used for compiling unless this changes. See ADR-002. |
| Persistent state | **Private Hugging Face Hub repo** for checkpoints + replay/SL shards, write token stored in Kaggle Secrets. Kaggle Datasets may be used as an optional dataset input/mirror. |
| Tech stack | **C++20** for the rules wrapper + MCTS + self-play + UCI; **Python 3.11+ and PyTorch** for training, orchestration and evaluation tooling. No Go requirement, no `python-chess`. Cross-platform (Windows laptop, Linux Kaggle). |
| Benchmark-yardstick note | Evaluation details locked in Section 5.8; internal ladder is always primary, frozen Stockfish is an optional external benchmark. |

**Out of scope for v1:** beating Stockfish/top engines, large-scale RL from random initialization, attention/large models, opening books/tablebases as engine components, third-party neural weights, TPU/QAT, and long multi-month campaigns. These optionally return after v1.

---

## 3. Reality check: what "top tier" costs

### 3.1 The current landscape (December 2026)

- **Stockfish 19** (released 2026-09-05) is the strongest CPU engine. It uses an NNUE evaluation network plus deep alpha-beta search. Its release notes describe training on "hundreds of billions" of positions, consistently rescored using a strong Leela network. It tops engine rating lists (roughly 3800 Elo on CCRL Blitz, 8 CPU).
- **Leela Chess Zero (Lc0)** is the open-source AlphaZero-style engine: a neural network trained through years of distributed self-play by volunteers, using MCTS. It is strongest with a real GPU and is near the top of computer chess.
- Neither was built by one person on a free notebook quota. Both are the result of large, sustained compute and engineering efforts.

### 3.2 Useful reference: a limited-compute AlphaZero-style result (2026)

A September 2026 paper, *Engineering Efficient Self-Play Chess: Search, Replay, and Throughput Under Limited Compute* (Bertil Braun, arXiv:2609.37447), is the closest public blueprint to what we want. Its final run:

| Quantity | Paper's CNN run | Paper's follow-up attention run |
|---|---|---|
| Hardware | 8× RTX 4070 SUPER + 80 logical CPUs | 8× RTX 4080 SUPER |
| Run time | 2.5 effective days (60 h) | 56 h |
| Model | 6.32M-param CNN (14 blocks × 160) | 11.9M-param attention net (10 layers × 192) |
| Volume | 3.25M completed games, 209M materialized positions, 409k optimizer steps, 837M training presentations | ~1.2M games |
| Training precision | bfloat16 + INT8 QAT (TensorRT) | float16 (TensorRT) |
| Self-play search | 300 → 600 → 800 visits/move | similar |
| Training-cost record | $43.20 at recorded $0.72/node-hour (excludes dev, eval, failed branches, idle time) | ~$89 at $1.60/node-hour |
| Strength at 64 self-play-ladder searches | ~2,360 ladder Elo | ~2,480 ladder Elo |
| Headline strength | 3,251 benchmark Elo at 100,000 searches/move vs fixed-node Stockfish 13 (200k nodes) | 3,338 benchmark Elo, same protocol |
| Policy-only (no search) | 1,658 benchmark Elo | — |

Important caveats from the authors themselves:

- Their "benchmark Elo" is a **calibration against fixed-node Stockfish 13** and a historical node-strength curve. It is **not FIDE, CCRL or online Elo**, and not a claim against unrestricted current engines.
- The numbers come from **random-initialization self-play only** — no human games, no pretrained weights — which matched the original purity rule; v1 now permits external SL data (ADR-009).
- Even at 100,000 searches/move, their best model was estimated to be roughly **250 Elo below Lc0** at matched search on the same calibration. They estimated a further 24-GPU-month, 12M-game, 50M-parameter run (roughly $3,000–4,000 rental, optimistic) would reach about 3,500–3,600 on that calibration — still short of top engines.
- A 470k-parameter student distilled from their CNN still scored ~2,683–2,873 benchmark Elo at 10k–100k searches. Small networks can play well with enough search.

**We will use this paper as a design reference only.** Its code and weights are not used.

### 3.3 Translating that to Kaggle

| Resource | Kaggle (confirmed) | Paper node |
|---|---|---|
| GPU | 2× T4 16 GB (Turing; FP16 tensor cores, no bf16) | 8× RTX 4070/4080 SUPER (Ada; bf16, much faster per GPU) |
| CPU | 4 cores | 80 logical CPUs |
| RAM | ~30 GB | 241 GiB (attention run) |
| Session | 9 h max, stateless, 20 h/week budget | Persistent rented node for days |
| Saved output | 20 GB per notebook | External persistent storage |

- A T4 is roughly **3–4× slower** than a 4070 SUPER-class GPU for small mixed-precision convolutional workloads (to be measured, not assumed).
- The paper's CNN run is therefore on the order of **1,400–1,900 T4-GPU-hours**, before counting CPU limits. The attention run is roughly **1,800–2,200 T4-GPU-hours**.
- Kaggle at 40 T4-GPU-hours/week gives about **2,080 T4-GPU-hours/year** gross. So a **full year of perfect quota use** is roughly the GPU-equivalent of one paper run — and Kaggle has 4 CPU cores instead of 80, which heavily affects self-play speed.
- After setup, evaluation, failed experiments and session overhead (realistically ~60–75% effective use), six months gives roughly **600–800 effective T4-GPU-hours**, well under the paper's final run and crippled further by CPU-side search throughput.

### 3.4 Verdict

| Target | Feasible? |
|---|---|
| Beat casual players / basic chess apps | Yes, likely within the first months of real training |
| Strong club-level self-play engine on Kaggle in 6 months | Possible if engineering and throughput go well; low-thousands on the paper's 64-search ladder is the best-case planning range, not a promise |
| Reach the paper's 3,251 benchmark / 2,400 ladder level on Kaggle | Hard; roughly a year of nearly perfect quota and possibly beyond the 4-CPU search bottleneck |
| Beat full-strength Stockfish 19 on this setup | No |
| Match current top engines from scratch | No realistic solo path; needs a research-scale team and compute |

If the true goal is "beat the strongest open engine", the only honest options are: relax the compute constraint massively (rented multi-GPU cluster), relax "pure from scratch" (use external data/labels — now allowed for v1, though not external weights), or redefine the target as "a complete, strong-by-our-resources engine." **For v1 we choose a pragmatic route: supervised pretraining first, optional RL fine-tuning afterward, and GPU scaling only if the result justifies it.** The pure-from-scratch RL ceiling remains an optional advanced track.

### 3.5 What changes for v1: supervised first, RL later

The compute arithmetic above is for a pure-from-scratch AlphaZero campaign and still applies to any advanced RL phase. For v1 the target is intentionally smaller:

- **SL removes the self-play MCTS bottleneck from the critical path.** Each labeled position is generated/read once and reused across epochs; training only needs forward/backward passes through the network. The existing trainer measured ~46–50 positions/s (Mini) and ~12–14 positions/s (Base) on 4 laptop CPU threads, so a tiny Mini prototype can be trained in CPU sessions. Real v1 training should use GPU windows when available.
- **External data is allowed for v1**, so the cold-start problem disappears: a public PGN/position dataset gives policy/value labels immediately, and a frozen Stockfish binary can optionally improve label quality or provide evaluation targets.
- **Quality expectation:** a v1 SL model trained on a modest dataset and small network can learn legal move patterns and basic tactics and should beat random/material baselines, but it will still be far below strong engines. The goal is a complete working engine, not a strong rating. RL fine-tuning and larger models are optional follow-ups.

---

## 4. What we are building: system architecture

### 4.1 Design principles

1. **SL-first, RL-compatible loop:** v1 trains a policy/value network from prepared SL shards; the existing self-play → replay → train → improved-search loop can optionally fine-tune the same checkpoint afterwards.
2. **C++ does the heavy CPU work:** our rules wrapper over the vendored MIT bitboard library, PUCT MCTS, self-play game generation, SL data import/encoding, UCI engine. Python does GPU training and orchestration. No Python in the hot search loop.
3. **Optimize for 4 CPU cores and small models:** batch neural evaluations across many concurrent games; avoid costly intra-game parallel search at low visit counts; compact input/network. For SL, prioritize a clean data pipeline and small Mini/Base models over huge datasets.
4. **Built for stateless 9-hour Kaggle sessions:** every 15–30 minutes the full state (model, optimizer, scheduler, RNG, replay/data offsets) is saved and published; every session is resumable and idempotent.
5. **Measure everything:** throughput, loss, Elo curve, draw/resignation rates, replay age. Architecture and recipe decisions follow measurements, not guesses.
6. **Provenance and authority:** C++ owns encoding/legality/policy indices; external data is imported through a validated C++ SL tool with source metadata; evaluation tooling is isolated from training; third-party chess code remains limited to the rules library; no third-party neural weights are used.

### 4.2 Components

| Component | Runs on | Responsibility |
|---|---|---|
| Rules layer (`third_party/chess-library` + our `cpp/src/game.cpp`) | CPU | Vendored MIT library: board state, legal move generation, make/unmake, Zobrist hash, low-level draw/attack queries. Ours: validated FEN import, exact-en-passant wrapper, terminal priority (mate/stalemate, 50-move, insufficient material, threefold), move history, UCI move parsing/formatting |
| SL data importer (`cpp/src/slimport_main.cpp`, planned) | CPU | Reads PGN/position/engine-label files, validates and plays moves with our rules wrapper, emits replay v2-compatible SL shards + sidecars: 56-plane position, full legal list, policy target, WDL value, provenance metadata. Never derives legality in Python. |
| Search / self-play (`cpp/src/mcts.cpp`; self-play in Phase 2) | CPU | PUCT tree, evaluator abstraction, batching interface, virtual loss, tree reuse, game generation, resignation, UCI engine (`cpp/src/uci_engine.cpp`). Used for play and optional RL fine-tuning. |
| Evaluator bridge | CPU ↔ GPU | Feeds batched positions to neural inference; returns policy/value |
| Network (`py/model`) | GPU/CPU | Position encoder, trunk, policy head, WDL value head |
| Replay store (`py/replay`) | CPU/disk | Compact sharded position store for SL and self-play data, sampling, retention |
| Trainer (`py/train`) | GPU/CPU | SL epochs/validation or RL self-play batches → gradient updates, checkpointing, metrics |
| Orchestrator (`py/run`) | CPU | RL session loop: restore → self-play/training cycles → eval → publish; SL training script follows the same state/time-budget rules |
| Evaluation (`py/eval`, `tools/`) | CPU/GPU | Internal ladder, baseline/champion matches, frozen external benchmark matches, reports |
| Export / play | Both | v1 neural UCI via the existing inference server/launcher; later FP16/INT8/ONNX export and a small distilled student for laptop |

### 4.3 Dataflow

```
   external SL sources                    our self-play (optional RL)
   (public PGNs / engine labels)                  │
              │                                   │
              ▼                                   ▼
   C++ SL importer (encoding,          C++ self-play (rules + MCTS)
   legality, policy/value targets,               │
   replay v2 shards)                             │
              └───────────────┬───────────────────┘
                              ▼
                    replay v2 shards / window
                              ▼
              PyTorch trainer (SL epochs or RL steps)
                    (GPU, or CPU prototype)
                              ▼
                 checkpoints → evaluation → neural UCI / export
                              │
                              └──► optional RL fine-tune weights
```

### 4.4 Repository layout (current + planned)

```
Chessgo/
├─ PLAN.md                       ← this document
├─ README.md                     ← overview, status and how to build/test
├─ .gitignore
├─ .github/workflows/ci.yml      ← Linux GCC Release (full), Linux ASan/UBSan (quick),
│                                  Python CPU pytest + e2e smoke, Windows MSVC (full)
├─ docs/
│  ├─ decisions.md               ← ADR-001..009 (ADR-009 v1 SL-first pivot)
│  │                               rules, cloud builds, placeholder eval,
│  │                               encoding/replay v2, inference bridge + Mini + trainer,
│  │                               stateless HF state + promotion gate + time guards,
│  │                               council-review search/run-safety/tuning fixes
│  ├─ encoding.md                ← 56-plane encoding, policy index, top-32 targets + replay v2 legal sets
│  ├─ replay.md                  ← replay shard format v2 and replay window
│  ├─ inference-protocol.md      ← CGN1 TCP protocol and inference server
│  └─ kaggle-runbook.md          ← Kaggle smoke session checklist and results guide
├─ cpp/                          ← C++20: rules, MCTS, encoding, replay, self-play, match, neural client, UCI
│  ├─ CMakeLists.txt             ← chessgo_core, chessgo-uci/selfplay/match/tests; CTest
│  ├─ include/chessgo/           ← types, game, evaluator, mcts, encoding, replay, selfplay,
│  │                             neural_client, match, uci_engine
│  ├─ src/                       ← game, evaluator, mcts, encoding, replay, selfplay,
│  │                             neural_client, match, uci_engine + uci_main/selfplay_main/match_main
│  └─ tests/                     ← test_main.cpp (unity entry) + game/perft/invariants/stress/mcts/
│                                encoding/replay/batch_mcts/selfplay/match/uci suites
├─ third_party/chess-library/    ← vendored MIT Disservin/chess-library v0.9.12 (unmodified) + VENDORED.md + LICENSE
├─ tools/
│  └─ ce_runner.py               ← cloud compile+execute via Compiler Explorer (--extra-source, --stdin-file)
├─ configs/
│  ├─ mini_smoke.yaml            ← CPU/local 2-generation smoke loop
│  └─ kaggle_smoke.yaml          ← 2×T4/Kaggle ~2 h smoke session
├─ python/
│  ├─ requirements.txt           ← torch, numpy, PyYAML, huggingface_hub
│  ├─ requirements-dev.txt       ← + pytest
│  ├─ chessgo/                   ← constants, encoding, replay, model, trainer, protocol,
│  │                             inference_server, state, selfplay_bridge, match_runner, config, orchestrator
│  ├─ scripts/                   ← run_session.py (Kaggle/local session), serve_model.py (diagnostics)
│  └─ tests/                     ← unit tests, test_uci_smoke.py, test_neural_protocol_smoke.py, test_e2e_smoke.py
```

**Planned v1 additions:** `cpp/src/slimport_main.cpp` (`chessgo-slimport`, C++-authoritative SL shard writer), `python/scripts/train_sl.py` (SL epochs/validation/resumable checkpoints), SL dataset/config examples, and neural-evaluator flags/launcher for `chessgo-uci`. These are the next implementation items; the existing self-play RL harness is reused for the optional fine-tuning stage.

Phase 1 CI passed on commit `7e273c5` (Linux GCC Release full, Linux GCC
ASan/UBSan quick, Windows MSVC Release). Phase 2 adds the `python-cpu` CI job
(CPU PyTorch, real C++ binaries, full pytest including the two-session e2e
smoke) and `neural_protocol_smoke` to CTest and the Linux and Windows jobs;
Phase 2 verification status is recorded under Phase 2 below and in
`README.md`. `docs/decisions.md` is the up-to-date record of all locked
technical choices.

---

## 5. Technical design

### 5.1 Rules layer (vendored MIT library + our wrapper, C++)

**Revision 2026-12-18:** the rules layer is built on the vendored, unmodified
MIT `Disservin/chess-library` v0.9.12 (pinned commit
`e6ef6b7a54a38534864f4cdafe8354162cd3e23e`, single header `chess.hpp`, hashes in
`third_party/chess-library/VENDORED.md`). It supplies bitboard board state,
legal move generation (pins, checks, en passant, castling, promotions),
make/unmake, Zobrist hashing, FEN parsing, attack/check queries and low-level
draw queries. Rationale and scope boundary: `docs/decisions.md` ADR-001 — the
library is rules only; no search or evaluation code from it or any other engine
is used.

**Our wrapper (`cpp/include/chessgo/game.hpp`, `cpp/src/game.cpp`):**

- **FEN import with validation:** `boardFromFen` / `Game(fen)` reject malformed
  or clearly illegal FENs with `std::invalid_argument` (exactly one king each,
  kings not adjacent, no pawns on rank 1/8, side not to move must not be in
  check, at most 8 pawns and 16 pieces per side).
- **Exact en-passant semantics:** moves are applied with
  `Board::makeMove<true>` (EXACT), so the recorded en-passant square, FEN and
  Zobrist key exist only when an en-passant capture is actually legal (e.g.
  after 1.e4 the FEN has `-`; after 1.e4 c5 2.e5 d5 it has `d6`). This keeps
  FEN comparison, hashing and repetition detection FIDE-exact.
- **Terminal classification** (always from the side-to-move perspective:
  +1 win, 0 draw, −1 loss), with priority: checkmate/stalemate (no legal moves)
  → fifty-move rule → insufficient material → threefold repetition
  (`Board::isRepetition()`, placement-verified check).
- **History and move handling:** `Game` owns the played move list, validates
  every move against the legal move list before applying it (`play`, `playUci`),
  supports `unmake`, formats moves in UCI (`moveToUci`) and parses UCI text
  strictly (`uciToMove`: syntactic pre-check, library parse guarded against
  assertions, then legal-move membership check; returns `Move::NO_MOVE` on any
  failure).
- **Adjudication cap:** 512 plies, used only by the test/self-play harness to
  draw out absurd random games; real rules decide every game before the cap.
- **UCI shell (Phase 1):** `cpp/src/uci_engine.cpp` implements a worker-threaded
  UCI subset (`uci`, `isready`, `ucinewgame`, `position`, `go` with
  nodes/movetime/clock/infinite limits, `stop`, `quit`; bare `go` defaults to
  1000 ms). It runs on the placeholder `MaterialEvaluator` (ADR-003).

**Validation (all green 2026-12-19, GCC 15.2 + Clang 19.1):**

- Standard public perft positions: startpos d1–d6 (`119,060,324`), Kiwipete
  d1–d5 (`193,690,690`), position 3 d6 (`11,030,083`), position 4 and its
  mirror d5 (`15,833,292`), position 5 d5 (`89,941,194`), position 6 d5
  (`164,075,551`).
- 14 edge-case perft positions (en-passant pins and horizontal pins, castling
  through/out of/into check, promotions, rook/king endgames, etc.).
- Make/unmake and board-copy invariants: FEN, hash and legal move lists restored
  exactly after every move (including en passant, castling, promotions).
- Random-game stress: 10,000 random legal games — no crashes, no illegal
  positions, all terminate correctly (checkmate, stalemate, insufficient
  material, fifty-move, threefold, or the test-only 512-ply cap); periodic
  FEN/hash rebuild checks.
- Unit tests for FEN validation, en-passant square exactness, castling, all
  four promotions, mate/stalemate, checkmate-on-100th-halfmove priority,
  fifty-move, insufficient material, threefold and repetition reset on
  irreversible moves, UCI move parsing/formatting.
- Perft/make-unmake exercises the library's move generation, which is itself
  long-validated upstream. The originally planned hand-written slow reference
  generator was not needed in Phase 1; it remains an optional test if a rules
  discrepancy ever appears.
- Tests run in cloud CI (GitHub Actions, pending first push) and via Compiler
  Explorer; **GPU quota is never spent debugging rules.**

### 5.2 Position encoding

- Always from the **side-to-move perspective**: swap colors and flip the board so the player to move is "white" moving up the board. Castling and en-passant are mapped into this oriented frame. Policy move indices are in oriented coordinates and converted back when making real moves.
- The same 56-plane encoding is used by the SL importer, self-play, replay and inference; C++ remains the single authority for producing it (v1 ADR-009 keeps this invariant).
- Proposed v1 input: **56 × 8 × 8 planes**:
  - 4 plies of history × 12 piece planes = 48 planes (missing history = zeros)
  - Castling rights (4 planes, oriented)
  - En-passant target square (1 plane)
  - Halfmove clock bucket (1 plane, scaled)
  - Repetition count bucket (1 plane)
  - 1 padding plane to keep the tensor aligned
- Ablate later: 2 vs 4 vs 8 history plies, and clock/repetition planes. Start with 4 plies because repetition awareness matters and the cost is small.

### 5.3 Policy and value heads

- **Policy — factorized from/to head:** the network outputs embeddings per square and computes a logit for each (from, to) pair (a small bilinear/attention-style dot product), giving 64×64 from-to logits, plus promotion class logits used only for promotion moves. Illegal moves are masked; softmax over legal moves only. This is compact, fast, handles all legal moves (including underpromotions), and is more generalizable than a giant fixed move table. A full move-table head can be tested as a later ablation.
- **Value — WDL head:** 3-way softmax from side-to-move perspective: win / draw / loss. Target is the actual game outcome. Search uses Q = P(win) − P(loss) ∈ [−1, 1], with draws at 0.
- **Loss:** policy cross-entropy over the full legal-move set against SL move targets (one-hot/top-k) or MCTS visit distributions, plus 3-way WDL value cross-entropy against game outcomes or engine-eval buckets, weighted sum; optional small auxiliary regularizers only after the baseline works.

### 5.4 Network family (progressive sizing)

Compact pre-activation residual CNN with optional cheap global-context blocks (squeeze-excitation or pooled context every second block). ReLU activations; BatchNorm or GroupNorm depending on batch stability; channels-last; FP16 AMP on T4. Approximate sizes:

| Variant | Trunk | Approx. params | Use |
|---|---|---|---|
| Mini | 4 blocks × 64 | ~0.4M | Pipeline bring-up, laptop smoke tests |
| Base | 8 blocks × 96 | ~1.5M | First real Kaggle campaigns |
| Main | 10 blocks × 128 | ~3.3M | Main model if throughput allows |
| Large | 12–14 blocks × 160 | ~6M | Stretch / later GPU scale only |

- Start with Mini, move to Base for the first real campaign, and only widen to Main/Large when measured throughput shows self-play is not starving. Widen via function-preserving/warm-start growth where possible.
- Attention/transformer trunk (the paper's follow-up) is a post-v1 advanced experiment, more expensive and only worth it after the CNN pipeline works and data volume is large enough to feed it.

### 5.5 MCTS search

- PUCT: select move maximizing `Q(s,a) + c_puct · P(s,a) · sqrt(N(s)+1) / (1 + N(s,a))`, with configurable first-play urgency for unvisited children (default `fpu_reduction = 0.15`: unvisited Q = parent Q − reduction; see ADR-008). Tune `c_puct` (~1.25–2.5).
- Root exploration in self-play: Dirichlet noise (α ≈ 0.3, ε ≈ 0.25). Evaluation/play uses no root noise.
- Move sampling temperature: exploratory early (τ = 1 for roughly the first 10–15 plies), then low/argmax; tune exact schedule.
- Batched leaf evaluation + virtual loss so many leaves can be evaluated in one GPU call. Tree reuse between moves of a game.
- **Batching strategy for 4 CPU cores:** prefer batching across **many independent games** over high intra-game parallelism. The paper measured a large strength penalty for aggressive parallel search at low visit budgets (16-way parallelism cost 235 Elo at 100 searches). Keep intra-game parallel paths low (2–4) early; several interleaved games per worker (`concurrent_games`, leaf batches merged by a coalescing evaluator) fill GPU batches.
- Visit budgets: start at 64 visits/move for speed, then 128–300 as the network strengthens and throughput allows. Search budget is a tunable knob, not a fixed rule.
- Terminal values: mate = loss for side to move; draws = 0. Repetition-aware handling; calibrated resignation after the baseline is stable.
- Correctness tests: sign/value propagation tests, deterministic seeded runs, visit-count invariants, no illegal moves ever (legal mask guarantees it at inference; rules tests guarantee legality).

**Phase 1 implementation (done, `cpp/src/mcts.cpp`, `cpp/include/chessgo/evaluator.hpp`):**

- Synchronous PUCT core: each tree node owns its position (`Board` with move history for repetition detection), visits, value sum and parent/children indices in a `std::deque`; the root is expanded eagerly; terminal nodes store ±1/0 and are never expanded; backed-up values flip sign on every edge.
- Evaluator interface (`Evaluation{value, policy}` + `Evaluator` / `BatchedEvaluator`): `UniformEvaluator` for tests and a placeholder `MaterialEvaluator` for the UCI shell (ADR-003; never training data). Phase 2 added `NeuralEvaluator`/`NeuralClient` behind the same interface (ADR-005).
- Defaults: `c_puct = 1.5`, Dirichlet α = 0.3 / ε = 0.25; evaluator output sanitized (non-finite/negative policy weights → 0, normalized, uniform fallback; value clamped to [−1, 1]).
- `bestMove` = most visits (tie: higher prior, then child order); `sampleMove(temperature)` ∝ visits^(1/T) with prior fallback; `advanceRoot` reuses the subtree between moves of a game.
- Unit tests cover mate-in-one, terminal roots, value perspective flips, visit/prior invariants, Dirichlet properties, deterministic seeding, invalid-output sanitization and tree reuse. Batched leaf evaluation with virtual loss, pending-leaf dedupe/expand guards, FPU and multi-game coalesced self-play workers were added in Phase 2 (ADR-008).

### 5.6 Training data and replay format

- **Training data sources (v1, ADR-009):**
  - **SL corpus (v1 critical path):** positions from public human games and/or engine-labeled positions. Each position gets the 56-plane side-to-move encoding, the C++ legal-move list, a policy target (e.g. one-hot played/best move or a top-k move distribution stored in the existing sparse top-32 format) and a WDL value target from the side-to-move perspective (from game results or quantized engine evaluations).
  - **Self-play corpus (optional RL fine-tuning):** games played by our own network + our own MCTS, starting from the standard initial position (and later restart positions), with Dirichlet exploration; targets are the MCTS visit distribution and actual game outcome W/D/L.
- **Provenance and splits:** record dataset source/version, license and preprocessing; split by game into train/validation/test so positions from one game never span splits; filter malformed/trivial positions and deduplicate. Evaluation matches never enter training targets.
- **Targets per position:** policy distribution (sparse top-32 in replay v2) and WDL value from side-to-move perspective. Python never derives legal moves or policy indices; the C++ SL importer writes them.
- **Compute-saving features (for the optional self-play stage):**
  - calibrated resignation: resign only when root value and visit share stay beyond a conservative threshold for several consecutive moves; monitor false-resign rate in periodic full games;
  - adaptive/shortened games where safe; cap extremely long games as draws for training with real rules still governing outcomes;
  - restart positions from earlier games (paper recipe) later, once the baseline loop works.
- **Replay format:** fixed-size compact binary shards (v2), shared by SL and self-play data so the existing ReplayBuffer/Trainer/replay viewer work unchanged:
  - bit-packed input planes: 56 × 64 bits = 448 bytes;
  - full legal-move list (replay v2): legalMoveCount + 256-slot uint16 canonical-index array (512 bytes; first count active, remaining `0xFFFF`);
  - sparse policy target: top 16–32 moves (uint16 index + uint16 probability ≈ 64–128 bytes);
  - value (int8), ply/flags/metadata, legal count/reserved (~12 bytes);
  - per-record CRC32 and shard payload CRC32 with shard manifest.
  - Roughly 1.1 KB per position (1108-byte records) → 1M positions ≈ 1.1 GB; 8M ≈ 8.9 GB.
- **Replay management:** live in-session window of roughly 2–8M positions (RAM + memmap), growing retention, mix of recent data and uniform older data, optional policy-surprise sampling for hard positions. Archive finalized shards externally; prune oldest beyond retention. Start simple (uniform + recency) before adding prioritization.

### 5.7 Training recipe (starting point, tune from measurements)

**Stage A — SL pretraining (v1 critical path):**

- **Data:** replay v2-compatible shards from `chessgo-slimport`; start with a small clean subset (e.g. 250k–1M positions) to validate the pipeline, then scale to 1–10M+ as compute/quality justifies.
- **Optimizer/recipe:** AdamW (recommended starting point for SL) or SGD+Nesterov; global batch 256–512 (gradient accumulation on CPU/limited memory); 1–3 epochs with shuffle, validation split, linear warmup + cosine decay, gradient clipping and FP16 AMP on T4. Existing `Trainer`/checkpoint code is reused; SL dynamic-step accounting is replaced by epoch/step counts in `train_sl.py`.
- **Targets:** full-legal policy CE (one-hot move or top-k sparse target in replay v2) plus 3-way WDL value CE from game outcomes or engine-eval buckets.
- **v1 minimum:** a Mini model that clearly beats random/material placeholders and plays legal, sensible chess; record validation CE/top-1 and match results in the report.
- **Checkpoint state:** model, optimizer, LR scheduler, AMP scaler, RNG states, epoch/global step, dataset order/shard offset, config hash, code version. Must resume reliably across sessions.

**Stage B — optional RL fine-tuning (post-v1 or stretch):**

- Load SL weights into a fresh RL init checkpoint with the same model config, reset optimizer/scaler/global step/LR schedule, and start at a lower LR (e.g. 10× lower than from-scratch RL defaults).
- Run the existing self-play → train → eval/promote loop; keep the frozen SL checkpoint as baseline/champion and promote only when matches beat it credibly. If RL does not improve on SL at v1 compute, ship the SL model and leave RL for advanced work.

**Shared RL knobs (existing, used in Stage B):**

- **Schedule:** warmup, then cosine decay to a floor in successful optimizer steps, aligned with realistic campaign step counts; AMP-overflow skips do not advance the schedule.
- **Precision:** FP16 AMP on T4 (Turing has FP16 tensor cores, no bf16) with loss scaling; check numerical stability vs FP32 master weights. FP32 only for debugging.
- **Batch:** global 512–1024 initially (gradient accumulation if needed); 16 GB per T4 is plenty for these model sizes. SL can start at 256–512.
- **Replay ratio:** for RL, start around 2–4 presentations per newly generated position, scaled to keep trainer utilization high without overfitting stale data.
- **Metrics:** SL validation/train policy and value loss, top-1/confidence/entropy, match score/CI; RL adds game length, draw rate, resignation rate/false positives, self-play Elo vs previous champions, benchmark score, games/hour, positions/hour, samples/second, GPU utilization, CPU load, replay occupancy/age.

### 5.8 Evaluation protocol

**Internal (always available):**

- **Training ladder:** candidate checkpoint vs frozen champion/anchors at the self-play visit budget (e.g., 64–128 visits; cheaper screening budgets only for non-promoting sanity blocks), color-swapped paired openings generated by us (random legal opening plies / early self-play positions, fixed seed).
- **SL baselines (v1):** held-out validation policy CE/top-1, value CE/calibration, and matches against random, material placeholder, and previous checkpoints. For the optional RL fine-tune, the frozen SL checkpoint is the baseline/champion to beat.
- **Promotion gate:** promote a new champion only with statistically credible evidence — Wald SPRT (H0 50% vs H1 `promote_score`) or a paired/aggregate CI clearing 50% — not on noisy single results (ADR-008; distinguishing 55% from 50% needs hundreds of games).
- **Absolute internal Elo:** anchored to a fixed reference checkpoint; useful for tracking progress, not comparable to external ratings.

**External benchmark (optional frozen Stockfish binary — external test opponent and/or SL label generator, isolated from training targets):**

- Run the binary as a separate process; keep labeling jobs separate from evaluation matches and keep eval games out of replay/training. Record data provenance for engine-labeled SL data.
- Run fixed-visit model vs fixed-node Stockfish across a small matrix, e.g., our visits 64 / 256 / 1,000 / 10,000 / 100,000 vs Stockfish node budgets chosen to bracket 50% score. Report full W/D/L, score and confidence intervals, plus raw opponents' nodes — not just a headline rating. For v1 a small fixed-node sanity match is enough.
- Also run practical time-control matches (e.g., 10+0.1 s, 60+1 s) on Kaggle T4 to measure real play strength.
- Elo estimates are **calibrated benchmark values against the stated opponent/nodes**, never presented as FIDE/CCRL ratings. Drawing direct comparisons to Stockfish 19 full strength is avoided because the gap is known and time/hardware differ.

### 5.9 Playing the engine / deployment

- **UCI engine:** our C++ engine exposes UCI (`uci`, `isready`, `position`, `go`, `stop`, `quit`, `info`), visits/time/threads and (v1) loads a neural evaluator/checkpoint or connects to the local inference server.
- **v1 neural UCI (required):** add neural-evaluator support to `chessgo-uci` using the existing `CGN1` inference server/`NeuralEvaluator` (or a launcher script that starts `serve_model.py` with the selected checkpoint and launches `chessgo-uci` with host/port flags). UCI options select visits/weights/device/host-port. A single-binary exported model (ONNX/TorchScript) is a post-v1 optimization.
- **Kaggle / PC play:** use a free GUI (En Croissant, BanksiaGUI, Arena, CuteChess) pointing at our engine binary/launcher, or a small local Python board as a convenience (not part of the core).
- **Laptop export:** later distill/train a small ~0.5M-parameter student from our own search/data (or SL), export to ONNX/FP32 CPU, and run reduced visits on the school laptop. It will be far weaker than the Kaggle model but should still beat casual players.
- **Inference optimization (later):** FP16 TorchScript/ONNX for Kaggle; TensorRT/INT8 only after training is stable and with careful validation. The paper saw an early INT8 collapse — quantization is a late, measured step, not a bring-up feature.
- **Current status:** the UCI shell (`cpp/src/uci_engine.cpp`) already speaks the core subset above (`uci`, `isready`, `ucinewgame`, `position`, `go` with nodes/movetime/clock/infinite limits, `stop`, `quit`) with the placeholder `MaterialEvaluator`, and passed an end-to-end smoke test (handshake, search, mate-in-one `a1a8`, stalemate `0000`, promotion `a7a8q`, illegal-move recovery, `go infinite` + `stop`, EOF handling). v1 replaces the placeholder evaluator with the trained neural model.

---

## 6. Kaggle operating plan

### 6.1 Environment facts to design around

| Constraint | Impact |
|---|---|
| 2× T4 16 GB, 4 CPU cores, ~30 GB RAM | Self-play/search CPU is precious; the model must stay small; batch across games |
| 9 h session cap (user account) | Every session is a batch job with hard stop and publish before the end |
| 20 h/week confirmed (wall-clock on 2×T4 = 40 T4-GPU-h/week) | Two long campaign sessions + one short eval/hygiene slot per week |
| Stateless sessions, no background jobs | Full state saved externally at all times; sessions restart from published checkpoints |
| 20 GB `/kaggle/working` auto-save limit | Keep only current replay + checkpoints locally; publish incrementally and prune |
| Interactive idle timeout | Use "Save & Run All" batch mode for training/eval; no idle interactive GPU notebooks |
| Free CPU notebooks (no GPU quota) and local laptop | Use them for unit tests, data preparation/labeling smoke, tiny SL prototypes and cloud builds (Compiler Explorer + GitHub Actions CI; no local compiler) |

Quota is locked as 9 h/session and 20 h/week wall-clock on 2×T4. Only the reset day/time and TPU hours (separate quota) remain to be checked in your Kaggle account; they do not block the plan. For v1, CPU work (SL data preparation, dataset validation, tiny Mini training/eval) can proceed while waiting in the GPU queue; long unattended GPU batch sessions handle real SL/RL training, and a cheap rented GPU is an acceptable fallback if queueing blocks v1.

### 6.2 How to use the two T4s

- **SL-only sessions:** use **GPU 0 for trainer**, 4 CPU threads for data loading/prefetch; GPU 1 can stay idle or run validation/eval. The Mini/Base models fit one T4 with plenty of headroom.
- **RL fine-tuning split:** **GPU 0 = trainer**, **GPU 1 = self-play inference**. Trainer work on a 1–3M-param CNN does not need two GPUs; self-play is fed by 4 CPU cores and benefits more from a dedicated inference GPU.
- Threads on 4 CPU cores (RL): start with 3 C++ self-play worker processes + main trainer process (1 loader thread each); measure contention. Pin threads; avoid oversubscription.
- Sync new weights to self-play at clear generation boundaries (e.g., every 15–30 minutes). Self-play games started on older weights finish under the weights they started with.
- **Alternatives, chosen by telemetry:**
  - self-play-starved (GPU 1 idle): optimize C++ / shrink net / lower visits, or run extra self-play on GPU 0 between training windows;
  - training-starved (GPU 0 maxed): use DDP on both GPUs for training blocks and pause one self-play worker; for SL, use both GPUs with DDP if data loading keeps up;
  - SL CPU-bound (GPU idle while loading/decoding): increase prefetch/workers, store shards locally, or simplify the loader;
  - never guess — log GPU utilization, positions/s, games/hour and trainer throughput.

### 6.3 TPU stance

- **Do not use initially.** The main bottleneck at our scale is CPU-side self-play and small-batch inference, not GPU training FLOPs. TPU also requires JAX/PyTorch-XLA, static shapes, another trainer code path, checkpoint interop, and its own 9 h session limit.
- **Reconsider only after a gate:** baseline CNN works, training (not self-play) is >60% of wall time, architecture is frozen, and a JAX trainer with parity tests exists. At that point a TPU v3-8 could train larger batches/models from the same replay data, with inference weights exported back to the T4 pipeline. This is an optimization, not a prerequisite.

### 6.4 Persistent state and storage

- **Code:** hosted on GitHub, pinned by commit hash for every Kaggle session. C++ rebuilt at session start (~1–2 min); results of tests hashed into the run manifest.
- **State store (locked):** a private Hugging Face Hub repo for checkpoints + replay shards, accessed with a write token stored in Kaggle Secrets. Optionally mount a Kaggle Dataset mirror for faster reads. Never rely on `/kaggle/working` surviving; it is only scratch space.
- **HF repo layout:**
  - `state/latest/`: checkpoint manifest (model, optimizer, scaler, scheduler, RNG, generation, replay offsets, config/code hashes; tens of MB);
  - `state/checkpoints/`: last 2–3 checkpoints plus a known-good fallback;
  - `state/replay/`: rotating, bounded shards + shard manifest;
  - `state/eval/`: benchmark reports and match records;
  - `state/runs/`: append-only JSONL logs/metrics per session (small).
  - Tokens never enter Git, logs or notebook output.
- **SL data/checkpoints:** preprocessed SL shards can live in a private HF dataset repo or as a read-only Kaggle Dataset input; SL training checkpoints/metrics use the same atomic checkpoint format and state naming/key conventions so the chosen SL checkpoint can be frozen and used for inference or promoted into a fresh RL init manifest.
- **Publishing cadence within a session:** every 15–30 minutes: write checkpoint + new replay shard + metrics locally, then upload atomically (upload to temp names, then update latest manifest). Keep last 2–3 checkpoints. At session end, run restore-verification on the published manifest before committing.

### 6.5 Session lifecycle and time budget (9 h cap)

**SL session pattern (v1):** data preparation/labeling and pipeline tests run in CPU-only notebooks or locally with no GPU quota; GPU sessions run resumable `train_sl.py` epochs with periodic checkpoint upload, validation and (optionally) a quick baseline match, stopping inside the same 9 h cap. The table below applies to that pattern and to the optional RL fine-tuning loop.

| Phase | Budget | Notes |
|---|---|---|
| Start / clone code / compile / run tests / restore state | ~20–30 min | Fail fast if perft or integrity checks fail; free CPU work done beforehand |
| SL training (or RL self-play + training) | up to ~7.5 h | Hard wall-clock budget checked inside loops; e.g., stop launching at T−35 min |
| Periodic publishing | every 15–30 min | Overlaps with training; no lost progress on crash |
| Evaluation block | ~15–30 min (not every session) | Optional quick internal/validation check; full eval in separate session |
| Finalize / upload / verify | ~20–30 min | Never cut into the 9 h hard cap |

- Target **~7–7.5 h of effective training compute per 8h45m session** at most; always stop early enough to publish.
- Weekly template (20 h weekly budget): for v1, spend available GPU windows on SL training/validation/eval and use CPU time between sessions for data prep/tests; for the optional RL stage, two campaign sessions (~8.25 h each) + one eval/hygiene session (~2–3 h) + spare. Dev, compilation and unit tests happen on laptop/free CPU CI during the week.
- Every GPU session starts with a 5–10 minute smoke test (context/shard checks + a few optimizer steps + one match) before committing to a long run; the existing RL loop keeps perft + tiny self-play checks.
- **Idempotency:** sessions are numbered; publishing uses compare-and-swap on generation index so a stale or duplicate session cannot overwrite newer state. SL checkpoint uploads use the same atomic naming/versioning discipline.

---

## 7. Roadmap and milestones

Calendar assumes part-time development (~8–12 h/week of coding/analysis, with the Kaggle quota used steadily). The AI agent can write most code; the user must run Kaggle sessions, manage accounts and participate in decisions. Stages overlap slightly.

### Phase 0 — Setup (partly done, no GPU quota)

- **Done:** core decisions locked; repository skeleton created (`cpp/`, `third_party/chess-library/`, `tools/ce_runner.py`, `python/tests/`, `docs/`, `.github/workflows/ci.yml`, `README.md`, `.gitignore`); build environment chosen: cloud builds only — Compiler Explorer for iteration, GitHub Actions CI as the authoritative build/test matrix (ADR-002); repository pushed to <https://github.com/dinhas/ChessGo> with CI green on all three jobs (Linux GCC Release, Linux ASan/UBSan, Windows MSVC Release).
- **Remaining (user actions, non-blocking for authoring):**
  - for GPU training/RL: confirm 2×T4 access and the weekly quota reset time, create the private Hugging Face Hub repo, store the write token in Kaggle Secrets;
  - for v1 SL: choose/download a public chess dataset with acceptable license/usage terms (e.g. a Lichess PGN/position sample; keep a tiny checked-in/test fixture for CI), and optionally provide a frozen Stockfish binary path for labeling/benchmarking.
- **Exit:** repo pushed with green CI ✓; v1 SL pipeline can start immediately on CPU/CI without waiting for GPU/HF setup (Kaggle/HF remains required for GPU sessions and optional RL).

### Phase 1 — Rules wrapper + search core (weeks 1–3, CPU / cloud builds) — implemented 2026-12-19

- Vendored MIT `Disservin/chess-library` v0.9.12 (unmodified, pinned) and wrote our rules wrapper (`cpp/src/game.cpp`): validated FEN import, exact en-passant FEN/hash semantics, terminal priority, move history, strict UCI move parsing.
- Built the PUCT MCTS core (`cpp/src/mcts.cpp`) behind an `Evaluator` interface, with `UniformEvaluator` and the placeholder `MaterialEvaluator` (not training data).
- Built the UCI shell (`cpp/src/uci_engine.cpp` + `uci_main.cpp`) with worker-thread search, `go` limits, `stop`, clean `quit`/EOF handling.
- Built the test suites (perft standard + 14 edge positions; make/unmake invariants; 10k-game random stress; MCTS and UCI tests; Python UCI smoke) and ran them clean via Compiler Explorer on GCC 15.2 and Clang 19.1 with `-Wall -Wextra -Wpedantic -Werror`; heavy perft/stress all pass; UCI smoke verified against the real binary on Compiler Explorer.
- Added `cpp/CMakeLists.txt`, `.github/workflows/ci.yml` (Linux GCC Release full; Linux ASan/UBSan quick; Windows MSVC full; UCI smoke), `python/tests/test_uci_smoke.py`, docs.
- **Exit criteria status:** perft passes ✓; 10,000 random games with zero illegal/crashed games ✓; make/unmake invariants clean ✓; MCTS/UCI tests pass ✓; warning-free GCC + Clang builds ✓. **CI green:** yes — all three GitHub Actions jobs pass on `7e273c5` (Linux GCC Release full tests + UCI smoke, Linux GCC ASan/UBSan quick tests + UCI smoke, Windows MSVC Release full tests + UCI smoke). The first CI run caught a bug in the Python smoke test's transcript parsing; fixed in `7e273c5`.

### Phase 2 — End-to-end tiny RL loop + Kaggle harness (weeks 2–5, laptop + small Kaggle smoke runs) — implemented 2026-12-19

- **Encoding, policy index and replay format v2:** C++-authoritative 56-plane side-to-move encoding (4 plies × 12 pieces + castling/EP/halfmove/repetition/clock metadata, rank-flip for Black), canonical 16-bit policy index (up to 20479), top-32 quantised root-visit targets and full legal-move lists from root statistics; replay v2 shards (64-byte header, version 2, 1108-byte records with `legalMoveCount`/`reserved`/`legalMoveIndex[256]` at offsets 588..1103 and per-record CRC32 at 1104, whole-shard CRC32, JSON sidecars, atomic writes) with Python verifier/sampler/window (`docs/encoding.md`, `docs/replay.md`, ADR-004/ADR-007).
- **Batched search, self-play and matches:** `MCTS::searchBatched()` with virtual loss, pending-leaf dedupe and FPU; `chessgo-selfplay` interleaving several games per worker through a coalescing evaluator (low intra-game batch) with Dirichlet root noise, temperature sampling, ply-cap adjudication draw and replay shard output; `chessgo-match` evaluating candidate vs `random|uniform|material|neural` in colour-swapped pairs sharing random openings (baselines never used for training; ADR-005/ADR-008).
- **Neural bridge, Mini network and trainer:** local TCP `CGN1` protocol (`NeuralClient`/`NeuralEvaluator` ↔ coalescing Python `InferenceServer` with model registry `latest=0`/`champion=2`, optional CUDA FP16 autocast; `docs/inference-protocol.md`); Mini 4-block × 64-channel GroupNorm residual network (~0.40M parameters) with factorized from/to policy head (4096 logits + 4 promotion biases) and 3-way WDL value head used as `P(win) - P(loss)`; trainer with SGD+Nesterov, 2D+-only weight decay, linear warmup + cosine LR by global step, policy CE and metrics (top-1, confidence, entropy) over the full legal-move set (top-32 target mapped onto legal moves, other legal moves target 0), 3-way WDL CE with adjudicated records excluded/downweighted by `adjudicated_value_weight`, dynamic steps per generation (`replay_ratio * new_positions / (batch_size * gradient_accumulation_steps)`, clamped by `min_train_steps_per_generation`), recency-mixture replay sampling (`recent_fraction`/`recent_generations`, without replacement) with per-row metadata, AMP `GradScaler`, and atomic checkpoints restoring model/optimizer/scaler/global step/RNG states (ADR-005/ADR-007).
- **Stateless session harness:** local/HF Hub state store, manifest as single commit point with compare-and-swap publish protection, periodic + final publishes, final restore verification, replay window trimming, champion promotion gate, `eval.every_generations` with final-eval fallback, logged/skipped eval failures, time-budget guard with finalize reserve, token from env/Kaggle Secrets; `run_session.py`, `serve_model.py`, `configs/mini_smoke.yaml`, `configs/kaggle_smoke.yaml` (`docs/kaggle-runbook.md`, ADR-006).
- **Tests and verification:** C++ suites for encoding/replay/batched MCTS/self-play/match; Python unit tests plus real-binary protocol smoke, a two-session local CPU end-to-end smoke (`test_e2e_smoke.py`, 2 parallel self-play workers) and a parallel self-play smoke (`test_parallel_selfplay_smoke.py`: 3 concurrent real `chessgo-selfplay` workers against one inference server, checking shards, worker/game IDs and coalesced multi-worker forward passes). Inference-server unit tests run 4 concurrent clients and assert both coalescing and per-model batch separation. Local/CE checks: pytest **33 passed, 2 skipped** (the two real-binary smokes skip locally without binaries); Compiler Explorer GCC 15.2 `-O0 -Wall -Wextra -Wpedantic` quick C++ suite **71 passed, 0 failed, 7 skipped**. Authoritative GitHub Actions CI (Linux GCC Release + CTest incl. protocol smoke, Linux ASan/UBSan, Windows MSVC, Python 3.12 CPU PyTorch job building the binaries and running the full pytest suite incl. e2e) passed all four jobs on commit `6f72172` (run 50402224531): Linux GCC Release full + CTest, Linux ASan/UBSan quick + UCI smoke, Windows MSVC full + UCI/neural protocol smoke, and Python 3.12 unit tests + real-binary two-session e2e smoke + stdlib neural protocol smoke.
- **Exit criteria status:** the complete self-play → train → save → restore → eval loop is implemented and covered by unit and real-binary smoke tests. **The 1–2 h Kaggle smoke session has not been run yet** — it is blocked on user setup (private HF Hub repo, `HF_TOKEN` in Kaggle Secrets, 2×T4 access/quota confirmation). It is now optional for v1 (the SL path does not depend on it) but remains useful before RL fine-tuning: once run, record restore/resume continuity (`verifiedRestore`, session 2), loss decrease (`throughput.loss.first` vs `.last`), eval scores vs random/champion and promotion, and **first real throughput numbers** (inference positions/s, games/h, training samples/s, GPU utilization); then re-forecast the RL timeline.

### Phase 3 (v1) — SL data pipeline + SL trainer (1–2 weeks dev; CPU/CI)

- Implement `chessgo-slimport` (C++): read PGN/position/engine-label files, validate and play moves with the rules wrapper, emit replay v2-compatible SL shards + sidecars with 56-plane position, full legal-move list, one-hot/top-k policy target, WDL value and provenance metadata; reject illegal/malformed games; deterministic train/validation/test split by game. Add C++ unit tests and a tiny Python smoke test.
- Implement `python/scripts/train_sl.py` reusing `model.py`/`trainer.py`: streaming shard sampler, shuffle/epochs, validation, AMP, atomic resumable checkpoints, metrics/report JSON, optional HF upload; add unit tests and a tiny end-to-end CPU smoke (small fixture -> shards -> train a few steps -> reload -> finite inference). Document config/CLI.
- Add an optional engine-labeling utility: spawn a frozen Stockfish binary as an external process to label sampled positions (best move + eval), keeping provenance and isolation from eval matches.
- **Exit:** an SL shard corpus can be built from a tiny public/sample dataset; Mini trains on CPU, validation policy/value loss decreases and checkpoint reloads reproduce finite outputs; tests/CI green.

### Phase 4 (v1) — SL baseline training + playable neural UCI (2–4 weeks, CPU prototype + Kaggle GPU)

- Prepare a clean SL dataset (start 0.25–1M positions, then scale to 1–10M+ if wall time/quality justifies; prefer a few million high-quality positions over noisy volume). Train Mini first; use Base only if GPU throughput supports it. Use long unattended Kaggle GPU sessions with periodic checkpoint publishing, or continue a tiny Mini prototype on CPU while the GPU queue clears / if a cheap rented GPU is used.
- Evaluate held-out policy/value CE and matches vs random, material placeholder, previous checkpoints and optionally frozen Stockfish; freeze the best v1 checkpoint.
- Wire neural evaluation into `chessgo-uci` via the existing `CGN1` inference server and a launch script (UCI options for visits/model/device/host-port), keeping placeholder evaluator as an explicit debug/baseline mode. Add UCI smoke tests that play a full game with the neural server.
- Write v1 README/runbook/report: exact commands to import data, train, evaluate and play; record throughput, match scores, checkpoint hash and limitations.
- **Exit (v1 release):** one reproducible workflow covers data → SL train → eval → play; the v1 model plays legal, sensible chess and clearly beats random/material baselines in fixed-visit matches; UCI engine works with a GUI; tests/CI green; artifacts stored. No Elo overclaim.

### Phase 5 (optional, post-v1) — RL fine-tuning on the same model

- Add a warm-start path (`train.init_checkpoint` or convert the frozen SL checkpoint into a fresh init checkpoint with matching model config, reset optimizer/scaler/global_step/schedule and use a lower LR).
- Run the existing self-play → train → eval/promotion loop starting from SL weights; keep the frozen SL checkpoint as baseline/champion and stop early if there is no credible gain.
- **Exit:** RL clearly beats the frozen SL checkpoint on matched evaluation, or a documented conclusion that RL is not worth the compute; v1 SL model stays as fallback.

### Phase 6 (optional, advanced) — Scale, RL research and rented compute

- Only if interested after v1: larger CNN/attention models, higher visit budgets, growing replay, restart positions, policy-surprise sampling, calibrated resignation, INT8/ONNX/TensorRT, TPU or rented multi-GPU campaigns (the paper-scale options in Section 3/8).
- Revisit pure self-play from random initialization as a research track if desired; it is no longer the project gate.
- **Exit:** strongest checkpoint selected, reproducible, benchmarks published with honest calibration and limitations. Even large rented runs are not expected to beat full Stockfish 19; that would need a separate research-scale plan.

---

## 8. Compute budget and expected strength

### 8.1 Budget arithmetic (confirmed 20 h/week on 2×T4)

| Window | Notebook hours | T4-GPU-hours (2×T4) | Effective after ~70% overhead |
|---|---:|---:|---:|
| Week | 20 | 40 | ~28 |
| 4 weeks | 80 | 160 | ~112 |
| 13 weeks | 260 | 520 | ~364 |
| 26 weeks (6 months) | 520 | 1,040 | ~728 |
| 52 weeks | 1,040 | 2,080 | ~1,456 |

The paper's CNN run is roughly 1,400–1,900 T4-GPU-hours equivalent before its 80-CPU advantage; the attention run roughly 1,800–2,200+. So six months on Kaggle is a fraction of one paper run in GPU terms, and the 4-core CPU cap makes self-play the real limiting factor for an RL campaign.

### 8.2 v1 SL budget estimate (planning, to be replaced by measurements)

- **CPU prototype (4 laptop threads, measured on the current Mini trainer):** Mini ~46–50 positions/s; Base ~12–14 positions/s. One 8 h CPU session processes roughly 1.3–1.5M Mini presentations before data-loading overhead; a 1–5M-position dataset costs roughly 6–30 CPU-hours per epoch for Mini. Base is ~4–10× slower and not practical on CPU beyond smoke tests.
- **GPU:** measure positions/s in the first SL session; T4s should be dramatically faster than CPU for the same Mini/Base models. Plan the first real v1 run at 0.25–1M positions, 1–3 epochs Mini (or a Base run if throughput allows) on a GPU window, and scale to 1–10M+ only after validation/eval curves justify it.
- **Bottlenecks to watch:** shard decoding/data loading on 4 CPU cores, validation match time, checkpoint upload size/cadence; store the dataset locally/on fast read storage for the session and prefetch batches. Record positions/s, steps/s and time/epoch in the report and re-forecast.
- **Queue fallback:** CPU-only sessions can still produce a tiny Mini SL checkpoint/eval to prove the pipeline and learn basic move patterns; if the Kaggle GPU queue blocks v1 for long, a cheap single-GPU rental for a few hours is acceptable and requires no code change.

### 8.3 Rough throughput envelope for the optional RL stage

For planning only, with 100-ply games and fresh-evaluation counts:

- 128 visits/move × 100 plies = 12,800 evaluations/game (less with tree reuse; roughly 8k–13k).
- At an aggregate 500–2,000 evaluations/s (Mini/Base nets, one T4), that is roughly **140–560 games/hour**.
- 20 h/week → roughly **3k–11k games/week**; six months → roughly **75k–300k games**. At 64 visits these numbers roughly double.
- That is far less than the paper's 3.25M games and 100B simulations. Efficiency choices (small nets, low visits early, high batching, C++ hot path, calibrated resignation) matter enormously.

### 8.4 Planning range (to be replaced by measurements)

- **End of v1 (weeks 2–4):** a playable neural UCI engine with an SL-trained Mini/Base checkpoint on public data; beats random/material baselines; honest limitations documented. Likely casual/club-level at best with modest data/compute; no rating claim.
- **Optional RL fine-tune (post-v1):** if pursued, the existing loop starts from the SL checkpoint at lower LR; success means beating that frozen checkpoint credibly on matched eval. If not, ship SL and stop.
- **Long-term advanced (optional, months/rented GPU):** pure self-play/RL scaling from Section 3.3–3.4, larger CNNs/attention, and the paper-scale multi-GPU path; the paper's recipe suggests strong node-benchmark play after a 2.5-day 8-GPU run, still below top engines. AlphaZero 2018-level (~3,500–3,600 on that calibration) was estimated at 24 GPUs for a month; current top engines require far more.
- **If throughput is worse than expected:** shrink to a tiny Mini dataset/epoch budget for v1, use CPU for pipeline validation, accept a weaker but complete engine, and defer RL/large models.

---

## 9. Risks and mitigations

| Risk | Likelihood / impact | Mitigation |
|---|---|---|
| Compute gap vs "beat Stockfish 19" | Certain / high | Explicit v1 target: complete playable engine, not top-engine strength; SL first on Kaggle CPU/GPU; advanced/rented GPU only if justified; never claim top-engine strength without evidence |
| Kaggle GPU queue / 9 h session limit / quota | High / high | Do data prep/tests/tiny Mini SL on CPU (no GPU quota); run long unattended resumable GPU batch sessions with periodic checkpoint publishing; keep Kaggle state stateless; cheap rented GPU fallback if queue blocks v1 |
| 4 CPU cores bottleneck self-play (RL stage) | High / medium | RL is post-v1/optional; if pursued use C++ hot path, vendored bitboard rules library + thin wrapper, batch across games, low visits, small nets, profile early |
| External SL data quality / license / leakage | Medium / high | Record source/version/license; split by game into train/validation/test; filter malformed/trivial positions and dedupe; start with a small clean subset; keep eval matches and labeler jobs isolated; optional engine labels for higher-quality targets |
| SL imitation ceiling / bad blunders | Medium / medium | Validate policy/value CE and match strength; tune data filtering/LR/epochs/model size; optionally improve labels with engine analysis; RL fine-tuning is an optional later improvement, not a v1 blocker |
| RL warm-start collapse/forgetting (optional stage) | Medium / medium | Reset optimizer/step/schedule, lower LR, freeze SL checkpoint as baseline/champion, use promotion gate and stop if no credible gain |
| Kaggle session dies / quota wasted | Medium / high | Publish every 15–30 min, hard time guards, incremental external state, idempotent session numbering/checkpoint naming, smoke tests, two independent copies of latest state |
| Rules bugs | Medium / high | Published perft suites (standard + 14 edge positions), wrapper unit/invariant tests, 10k-game random stress, zero-illegal-move assertions in every game; pinned library version with wrapper tests around its semantics |
| Third-party rules dependency (`chess-library`) | Low / medium | Vendored single header pinned by commit + SHA-256 (`VENDORED.md`), kept unmodified; wrapper isolates it behind `chessgo/game.hpp`; no search/eval code from it; can be replaced behind the wrapper if ever needed |
| Self-play collapse / draw loops / bad resignation (RL stage) | Medium / medium | Entropy/draw/length/resignation monitoring, conservative calibrated resignation, fallback checkpoints, promotion gates, revert bad experiments cleanly |
| FP16/INT8 numerical issues (INT8 collapse seen in paper) | Medium / medium | FP16 AMP with validation vs FP32; defer INT8/QAT until stable; validate exported model parity before use |
| Evaluation noise / self-deception | Medium / high | Paired color-swapped openings, fixed seeds, enough games, report CIs, frozen anchors, raw W/D/L + opponent nodes; separate benchmark from training |
| Scope creep (features/advanced research) | High / high | Freeze v1 gate: SL pipeline + baseline eval + playable neural UCI; defer RL fine-tuning, attention/large models, TPU, INT8/QAT and rented-scale campaigns until v1 ships |
| Storage limit (20 GB) / lost replay | Medium / medium | Compact fixed ~1.1 KB replay v2 records, bounded replay, rotate/bundle shards, upload incrementally, prune old artifacts; SL shards stored read-only locally/external |
| Dev time / motivation | Medium / high | Incremental milestones with a playable result early (tiny SL checkpoint + neural UCI), short v1 timeline, honest go/no-go after v1 |

---

## 10. Locked decisions and remaining setup items

### 10.1 Locked decisions (confirmed 2026-12-18, revised 2026-12-18/19)

| # | Decision | Answer locked into this plan |
|---|---|---|
| 1 | Target after reality check | **v1: ship a complete playable neural engine** via SL pretraining, optional RL fine-tuning afterward; advanced strength scaling on Kaggle/rented GPUs is optional, and beating full Stockfish 19 is not claimed. |
| 2 | Evaluation/data exception | Frozen Stockfish binary may be used as an external test opponent and/or SL label generator in separate processes; labeler and eval jobs are isolated, eval games never enter training, and no engine code/weights are linked into our engine. |
| 3 | Quota meaning | **20 h/week on 2×T4** = 40 T4-GPU-hours/week; 9 h/session hard cap; TPU hours, if used, are separate and deferred. |
| 4 | Persistent state | **Private Hugging Face Hub repo**, write token stored in Kaggle Secrets; Kaggle Datasets only as an optional dataset input/fast-read mirror. |
| 5 | Stack | **C++20 + Python/PyTorch**; no Go requirement, no `python-chess`; search, network, training, self-play, SL importer and UCI are ours. |
| 6 | Rules layer (revised 2026-12-18) | **Vendored MIT `Disservin/chess-library` v0.9.12** (pinned commit `e6ef6b7a…`, unmodified) behind our own wrapper; rules only — see ADR-001. |
| 7 | Build environment (confirmed 2026-12-18) | **Cloud builds only:** Compiler Explorer API (`tools/ce_runner.py`) for iteration + GitHub Actions CI for the full matrix; no local compiler install and no WSL compiling — see ADR-002. |
| 8 | Training/data policy (revised 2026-12-19) | **SL-first v1 (ADR-009):** public human games and/or engine-generated labels plus own self-play are allowed training data with provenance and game-level splits; no third-party neural weights; C++ stays authoritative for encoding/legality/policy indices; RL fine-tuning is optional post-v1. |

### 10.2 Remaining setup items (non-blocking; user actions)

- **GitHub repo (done):** pushed to <https://github.com/dinhas/ChessGo>; Phase 1 was green on `7e273c5` across Linux GCC Release, Linux ASan/UBSan and Windows MSVC. Phase 2 pushes run four jobs: Linux GCC Release (full C++ + CTest incl. neural protocol smoke), Linux ASan/UBSan (quick C++ + UCI smoke), Python 3.12 CPU PyTorch (builds C++ binaries, full pytest incl. two-session real-binary e2e smoke) and Windows MSVC (full C++ + UCI + neural protocol smoke).
- **Phase 2 implementation (done 2026-12-19):** neural bridge, Mini network, batched self-play, trainer, replay format, stateless HF state/orchestrator and docs are implemented and tested locally/CE/CI (see Phase 2 and README).
- **v1 SL plan revision (done 2026-12-19):** PLAN/README/ADR-009 updated to SL-first v1 with optional RL fine-tuning; next implementation items are `chessgo-slimport`, `train_sl.py`, SL dataset/config examples and neural UCI wiring (Phases 3–4).
- **Public SL dataset (needed for Phase 4):** pick a dataset with acceptable license/usage terms (e.g. a Lichess PGN/position sample) and keep a tiny fixture for CI; record source/version/license and split by game. Optional: local path to a frozen Stockfish binary for labeling/eval.
- **Kaggle / Hugging Face (needed for GPU sessions and optional RL):** confirm 2×T4 access and note the weekly quota reset time; create a private HF Hub repo for checkpoints/replay (dataset repo, e.g. `yourname/chessgo-state`); create a write token and store it in Kaggle Secrets as `HF_TOKEN`; enable Internet in the notebook; follow `docs/kaggle-runbook.md` for RL/GPU session ops. Never commit tokens.
- **Your time:** rough hours/week available for running Kaggle sessions and reviewing results (calendar estimates assume ~8–12 h/week of development/analysis, most code written by the AI agent).
- **Next actions:** implement Phase 3 (SL importer/trainer + tests), then Phase 4 (train Mini/Base on a small public SL corpus, evaluate vs baselines, wire neural UCI and ship v1). The earlier RL smoke session becomes a pre-RL validation step rather than the v1 gate.

---

## 11. References

- Stockfish 19 release notes (2026-09-05): <https://stockfishchess.org/blog/2026/stockfish-19>
- B. Braun, *Engineering Efficient Self-Play Chess: Search, Replay, and Throughput Under Limited Compute*, arXiv:2609.37447 (2026): <https://arxiv.org/abs/2609.37447>
- Reference implementation, results and caveats (MIT; used as design reference only): <https://github.com/BertilBraun/alphazero-chess>
- Model cards and calibration details: <https://huggingface.co/BertilBraun/alphazero-chess>
- Leela Chess Zero: <https://lczero.org/>
- Lichess open database (public games; check terms/provenance before use): <https://database.lichess.org/>
- Stockfish (official binary/source; used only as an external labeler/eval opponent in v1): <https://stockfishchess.org/>
- Kaggle notebook docs (session limits, saved output, accelerators): <https://www.kaggle.com/docs/notebooks>
- Disservin, `chess-library` v0.9.12 (MIT) — vendored rules library, commit `e6ef6b7a54a38534864f4cdafe8354162cd3e23e`: <https://github.com/Disservin/chess-library>
- Compiler Explorer (cloud compile/run service used for Phase 1 iteration): <https://godbolt.org/>

---

## Revision history

- **2026-12-18:** Plan finalized; decisions locked; pre-implementation baseline.
- **2026-12-19:** Rules layer revised to vendored MIT `Disservin/chess-library` v0.9.12 behind our own wrapper (ADR-001); build environment locked to cloud builds via Compiler Explorer + GitHub Actions CI (ADR-002); Phase 1 implemented and verified (rules wrapper, PUCT MCTS core, evaluator interface + placeholders, UCI shell, C++/Python tests, CMake, CI workflow, docs); roadmap, risks, decisions and references updated.
- **2026-12-19 (follow-up):** Repository pushed to GitHub; first CI run built cleanly on all three platforms and passed all C++ tests, caught a transcript-parsing bug in the Python UCI smoke test (fixed in `7e273c5`); all three CI jobs green. Next: Phase 2.
- **2026-12-19 (Phase 2):** Implemented the end-to-end tiny RL loop — C++ 56-plane encoder/policy index, replay v1 shards with CRC32 and sidecars, batched MCTS with virtual loss, `chessgo-selfplay` and `chessgo-match`, `CGN1` neural bridge, Mini network (4×64, factorized policy + WDL), trainer with AMP and atomic checkpoints, coalescing inference server with model registry, local/HF state store with manifest CAS publishing, stateless `SessionRunner` orchestrator with promotion gate and time-budget guards, `mini_smoke`/`kaggle_smoke` configs, runbook and ADR-004..006; local pytest/CE checks green, CI matrix extended with Python CPU e2e and neural protocol smoke. Phase 2 committed and pushed as `6f72172`; all four CI jobs green (run 50402224531). Kaggle smoke session and first real throughput numbers pending user HF/Kaggle setup.
- **2026-12-19 (council review items 1-2):** Replay v2 clean break (1108-byte records; full legal-move list `legalMoveCount`/`reserved`/`legalMoveIndex[256]` + per-record CRC32 at offset 1104; header version 2/recordSize 1108; readers reject v1). C++ `makeLegalMoveIndices` emits sorted unique legality from root statistics; Python never derives legal moves. Trainer computes policy CE and top-1/confidence/entropy over the full legal action set, uses recency-mixture sampling (`recent_fraction` 0.6 over newest 4 generations, uniform older, no replacement within capacity) with replay metadata, excludes/downweights adjudicated value-loss rows (`adjudicated_value_weight` default 0.0), and replaces fixed steps with dynamic `replay_ratio * new_positions / (batch_size * gradient_accumulation_steps)` clamped to `min_train_steps_per_generation` (configs/runbook/report/tests updated; ADR-007). Viewer updated to v2. Local pytest 33 passed, 2 skipped; C++ validation via Compiler Explorer recorded in final summary. Items 3-6 were implemented in the follow-up entry below.
- **2026-12-19 (council review items 3-6):** Implemented ADR-008: SPRT/CI promotion gate (`promote_method`, `promote_min_games` floor, paired CI), aligned eval visits with `screening_visits`, eval retry (`completed|partial|failed|skipped` status tracking) and config validation; FPU, lower intra-game batch defaults, multi-game coalesced self-play, duplicate-leaf MCTS backup/expand guards; strict checkpoint train-config validation plus `CODE_VERSION`, AMP skip accounting/backoff without advancing step or LR, periodic publish default, self-play timeout capping/min-time guard, zero-step generations skipping checkpoint save/register, richer diagnostics; AdamW option and coupled-L2 wording, gradient accumulation, `decay_steps`; plane-55 halfmove/threefold metadata, He/Kaiming + LayerScale init, squeeze-excite option and model presets, invalid-promotion gather fix, explicit NumPy RNG split, unweighted loss logging. Local pytest **46 passed, 2 skipped**; Compiler Explorer GCC 15.2 `-O0 -Wall -Wextra -Wpedantic --quick` **73 passed, 0 failed, 7 skipped**.
- **2026-12-19 (v1 plan revision, ADR-009):** Pivoted the v1 plan to supervised-learning-first (public games and/or engine-generated labels, plus own self-play allowed), with optional self-play RL fine-tuning on the same checkpoint afterwards. Relaxed the pure-from-scratch/self-play-only constraint for v1 while retaining engineering invariants (C++ authoritative encoding/legality/policy indices, replay v2 compatibility, tests/CI, stateless resumable state). Rewrote executive summary, decisions, dataflow, training/evaluation sections, Kaggle/CPU operation, roadmap (Phases 3–4 v1 SL + neural UCI; Phases 5–6 optional RL/advanced), budget estimates, risks, setup items and README; appended ADR-009. Existing self-play/RL code remains the post-v1 fine-tuning track; next implementation items are `chessgo-slimport`, `train_sl.py`, SL fixtures/configs and neural UCI wiring.
