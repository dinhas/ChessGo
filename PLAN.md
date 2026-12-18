# Chessgo — From-Scratch Self-Play Chess RL Engine

**Status:** Phase 2 implemented 2026-12-19 — end-to-end tiny RL loop + Kaggle harness (C++ encoding/replay v1, batched self-play and match binaries, `CGN1` neural bridge, Mini 4×64 network + trainer, coalescing inference server, stateless HF/local state orchestration with manifest CAS publishing, promotion gate and time guards). Phase 1 (rules wrapper, PUCT MCTS core, UCI shell) is verified and CI-green on `7e273c5`; Phase 2 is green locally/CE and all four GitHub Actions jobs (Linux GCC Release full + CTest, Linux ASan/UBSan quick, Python 3.12 CPU PyTorch unit + real-binary e2e smoke, Windows MSVC full) passed on `6f72172`. **Next:** first 1–2 h Kaggle smoke session (pending private HF Hub repo + `HF_TOKEN` in Kaggle Secrets + 2×T4 access) to record real throughput numbers, loss curve and eval/promotion results.
**Date:** 2026-12-19 (revised; first version 2026-12-18)
**Workspace:** `C:\Users\Geeth\Desktop\Chessgo` (`PLAN.md`, `README.md`, `cpp/`, `configs/`, `docs/`, `python/`, `third_party/chess-library/`, `tools/ce_runner.py`, `.github/workflows/ci.yml`)

---

## 1. Executive summary

**Goal:** Build a chess-playing reinforcement-learning engine **from scratch** (our own search, neural network, data and training loop — with a pinned, unmodified MIT-licensed rules library behind our own wrapper; no Stockfish/Lc0 code or weights, no human games, no external engine-generated training data) and make it as strong as possible.

**Target as understood:** play like / compete with the best open-source chess engines (Stockfish 19, Leela Chess Zero).

**Actual compute available:** Kaggle notebooks with 2× NVIDIA T4 (16 GB each), 4 CPU cores, about 30 GB RAM, a 20-hour weekly budget and a 9-hour per-session cap; TPU v3-8 also available; a weak school laptop (4-core Pentium, 3.8 GB RAM, no CUDA) for coding and light testing.

**Bottom line:**

1. **This plan cannot produce an engine that beats Stockfish 19 at full strength.** That is not a coding limitation; it is a compute limitation. A September 2026 research project needed 8× RTX 4070 SUPER GPUs plus 80 logical CPU cores for 2.5 days just to reach a strong-but-still-below-top result using AlphaZero-style self-play. Stockfish 19 and Lc0 sit far above that, built from years of large-scale training and engineering.
2. **What is achievable on Kaggle is a genuinely strong from-scratch self-play neural engine** — a real AlphaZero-style system that learns only by playing itself — if the engineering is efficient and the 20 h/week is used consistently for 6+ months. Realistic best-case outcome after 6 months is roughly the low-thousands range on a fixed-node benchmark ladder (club-level play at normal search budgets). It will beat casual players and earlier checkpoints, not top engines. Exact strength will be forecast properly after the first real throughput measurements.
3. **The plan is built for two outcomes:** (a) maximize strength under the free Kaggle quota, and (b) keep a clean, documented path to scale to rented GPUs later if you ever want to push toward the paper's level. Reaching AlphaZero's 2018 level is a plausible later target with a rented multi-GPU node; matching current top engines is research-scale and not realistically a solo/from-scratch goal.

---

## 2. Decisions and constraints (locked 2026-12-18)

| Item | Locked decision |
|---|---|
| Target | **Strongest possible pure-from-scratch engine within the Kaggle quota, with a scale-up path.** Not literally beating Stockfish 19; "best open-source chess strength" remains the north star for long-term scaling. |
| Purity | **Pure from scratch** for search, network, training, self-play, data, evaluation and UCI code — all written by us. The rules layer uses the pinned, unmodified MIT `Disservin/chess-library` behind our own wrapper (`cpp/src/game.cpp`); no other chess code. Standard math/ML libraries (PyTorch, NumPy) are allowed. No Stockfish/Lc0 code or weights, no `python-chess`, no pretrained weights, no human games, no opening books, no tablebases as training data, no external engine-generated training data. |
| Training signal | Self-play only. Game outcomes (win/draw/loss) only. |
| Distillation | Allowed only from our own self-play / own search outputs (self-distillation), never from external engines or humans. |
| Evaluation | **Confirmed:** a frozen Stockfish binary may be used **only as an external test opponent / yardstick**, completely isolated from training, targets, code and data. The training data path never reads eval games. |
| Compute | **Confirmed:** Kaggle 2× T4; 20 notebook hours/week wall-clock on 2×T4 = 40 T4-GPU-hours/week; 9 h/session hard cap. TPU quota, if used, is separate. |
| TPU | Optional, deferred. Not in the critical path. |
| Laptop | Development, correctness tests, tiny smoke tests only. No real training there. |
| Commercial use | None; personal project. |
| Tech stack | **Confirmed:** C++20 for the rules wrapper + MCTS + self-play + UCI; Python 3.11+ and PyTorch for training, orchestration and evaluation tooling. No Go requirement, no `python-chess`. Cross-platform (Windows laptop, Linux Kaggle). |
| Rules layer | **Revised 2026-12-18:** vendor MIT `Disservin/chess-library` v0.9.12 (commit `e6ef6b7a…`, unmodified) in `third_party/chess-library/`, used only for board state, legal move generation, make/unmake and hashing; all surrounding rules logic (FEN validation, exact-en-passant wrapper, terminal priority, UCI move handling) is ours. See ADR-001. |
| Build environment | **Confirmed 2026-12-18:** cloud builds only — Compiler Explorer compile+execute API via `tools/ce_runner.py` for iteration, GitHub Actions CI for the authoritative Linux/Windows matrix. No local compiler install; the installed WSL distro is not used for compiling unless this changes. See ADR-002. |
| Persistent state | **Confirmed:** private Hugging Face Hub repo for checkpoints + replay shards, write token stored in Kaggle Secrets. Kaggle Datasets may be used only as an optional fast-read mirror. |
| Benchmark-yardstick note | Evaluation details locked in Section 5.8; internal ladder is always primary, frozen Stockfish is an optional external benchmark. |

**Out of scope for the RL agent itself:** human games, online games as training data, Stockfish/Lc0 evaluations as learning targets, opening books, endgame tablebases, and any third-party chess engine code beyond the vendored MIT rules library.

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
- The numbers come from **random-initialization self-play only** — no human games, no pretrained weights — which matches our purity rule.
- Even at 100,000 searches/move, their best model was estimated to be roughly **250 Elo below Lc0** at matched search on the same calibration. They estimated a further 24-GPU-month, 12M-game, 50M-parameter run (roughly $3,000–4,000 rental, optimistic) would reach about 3,500–3,600 on that calibration — still short of top engines.
- A 470k-parameter student distilled from their CNN still scored ~2,683–2,873 benchmark Elo at 10k–100k searches. Small networks can play well with enough search.

**We will use this paper as a design reference only.** Its code and weights are not used, in line with the from-scratch rule.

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

If the true goal is "beat the strongest open engine", the only honest options are: relax the compute constraint massively (rented multi-GPU cluster), relax "pure from scratch" (use Lc0 weights or Stockfish — not what you chose), or redefine the target as "strongest possible from-scratch engine within my resources." This plan is built for the third option and keeps the door open to the first.

---

## 4. What we are building: system architecture

### 4.1 Design principles

1. **AlphaZero-style loop:** self-play generates games → replay buffer → train policy/value network → improved search produces better games → repeat.
2. **C++ does the heavy CPU work:** our rules wrapper over the vendored MIT bitboard library, PUCT MCTS, self-play game generation, UCI engine. Python does GPU training and orchestration. No Python in the hot search loop.
3. **Optimize for 4 CPU cores and small models:** batch neural evaluations across many concurrent games; avoid costly intra-game parallel search at low visit counts; compact input/network.
4. **Built for stateless 9-hour Kaggle sessions:** every 15–30 minutes the full state (model, optimizer, scheduler, RNG, replay, data offsets) is saved and published; every session is resumable and idempotent.
5. **Measure everything:** throughput, loss, Elo curve, draw/resignation rates, replay age. Architecture and recipe decisions follow measurements, not guesses.
6. **Purity is enforced structurally:** the training data path cannot read external engine games; evaluation tooling is a separate module that only outputs metrics; third-party chess code is limited to the pinned rules library (rules only — no search or evaluation).

### 4.2 Components

| Component | Runs on | Responsibility |
|---|---|---|
| Rules layer (`third_party/chess-library` + our `cpp/src/game.cpp`) | CPU | Vendored MIT library: board state, legal move generation, make/unmake, Zobrist hash, low-level draw/attack queries. Ours: validated FEN import, exact-en-passant wrapper, terminal priority (mate/stalemate, 50-move, insufficient material, threefold), move history, UCI move parsing/formatting |
| Search / self-play (`cpp/src/mcts.cpp`; self-play in Phase 2) | CPU | PUCT tree, evaluator abstraction, batching interface, virtual loss, tree reuse, game generation, resignation, UCI engine (`cpp/src/uci_engine.cpp`) |
| Evaluator bridge | CPU ↔ GPU | Feeds batched positions to neural inference; returns policy/value |
| Network (`py/model`) | GPU | Position encoder, trunk, policy head, WDL value head |
| Replay store (`py/replay`) | CPU/disk | Compact sharded position store, sampling, retention |
| Trainer (`py/train`) | GPU | Self-play data → gradient updates, checkpointing, metrics |
| Orchestrator (`py/run`) | CPU | Session loop: restore → self-play/training cycles → eval → publish |
| Evaluation (`py/eval`, `tools/`) | CPU/GPU | Internal ladder, champion gauntlets, frozen external benchmark matches, reports |
| Export / play | Both | Export FP16/INT8 inference model; small distilled student for laptop; UCI wrapper + GUI |

### 4.3 Dataflow

```
                 ┌──────────────────────────┐
                 │      C++ self-play        │
                 │  rules lib + MCTS (CPU)  │
                 └────────────┬─────────────┘
                              │ batched positions (encoded)
                              ▼
                 ┌──────────────────────────┐
                 │  Neural inference (GPU 1) │◄──── latest weights
                 │  policy + WDL value       │
                 └────────────┬─────────────┘
                              │ game records (π, z)
                              ▼
                 ┌──────────────────────────┐
                 │  Compact replay shards   │
                 └────────────┬─────────────┘
                              │ sampled batches
                              ▼
                 ┌──────────────────────────┐
                 │   PyTorch trainer (GPU 0) │──► checkpoints / logs
                 └────────────┬─────────────┘
                              │ new weights every generation
                              └──────────► back to self-play / eval / export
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
│  ├─ decisions.md               ← ADR-001..006 (rules, cloud builds, placeholder eval,
│  │                               encoding/replay v1, inference bridge + Mini + trainer,
│  │                               stateless HF state + promotion gate + time guards)
│  ├─ encoding.md                ← 56-plane encoding, policy index, top-32 targets
│  ├─ replay.md                  ← replay shard format v1 and replay window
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
draw queries. Rationale and purity boundary: `docs/decisions.md` ADR-001 — the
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
- **Loss:** policy cross-entropy against MCTS visit distribution + value cross-entropy against game outcome, weighted sum; optional small auxiliary regularizers only after the baseline works.

### 5.4 Network family (progressive sizing)

Compact pre-activation residual CNN with optional cheap global-context blocks (squeeze-excitation or pooled context every second block). ReLU activations; BatchNorm or GroupNorm depending on batch stability; channels-last; FP16 AMP on T4. Approximate sizes:

| Variant | Trunk | Approx. params | Use |
|---|---|---|---|
| Mini | 4 blocks × 64 | ~0.4M | Pipeline bring-up, laptop smoke tests |
| Base | 8 blocks × 96 | ~1.5M | First real Kaggle campaigns |
| Main | 10 blocks × 128 | ~3.3M | Main model if throughput allows |
| Large | 12–14 blocks × 160 | ~6M | Stretch / later GPU scale only |

- Start with Mini, move to Base for the first real campaign, and only widen to Main/Large when measured throughput shows self-play is not starving. Widen via function-preserving/warm-start growth where possible.
- Attention/transformer trunk (the paper's follow-up) is a Phase 4+ optional experiment, more expensive and only worth it after the CNN pipeline works and data volume is large enough to feed it.

### 5.5 MCTS search

- PUCT: select move maximizing `Q(s,a) + c_puct · P(s,a) · sqrt(N(s)+1) / (1 + N(s,a))`; in Phase 1 unvisited children have Q = 0. Tune `c_puct` (~1.25–2.5), and consider first-play urgency (FPU) reduction in Phase 2.
- Root exploration in self-play: Dirichlet noise (α ≈ 0.3, ε ≈ 0.25). Evaluation/play uses no root noise.
- Move sampling temperature: exploratory early (τ = 1 for roughly the first 10–15 plies), then low/argmax; tune exact schedule.
- Batched leaf evaluation + virtual loss so many leaves can be evaluated in one GPU call. Tree reuse between moves of a game.
- **Batching strategy for 4 CPU cores:** prefer batching across **many independent games** over high intra-game parallelism. The paper measured a large strength penalty for aggressive parallel search at low visit budgets (16-way parallelism cost 235 Elo at 100 searches). Keep intra-game parallel paths at 1–2 early; let several games per worker fill GPU batches.
- Visit budgets: start at 64 visits/move for speed, then 128–300 as the network strengthens and throughput allows. Search budget is a tunable knob, not a fixed rule.
- Terminal values: mate = loss for side to move; draws = 0. Repetition-aware handling; calibrated resignation after the baseline is stable.
- Correctness tests: sign/value propagation tests, deterministic seeded runs, visit-count invariants, no illegal moves ever (legal mask guarantees it at inference; rules tests guarantee legality).

**Phase 1 implementation (done, `cpp/src/mcts.cpp`, `cpp/include/chessgo/evaluator.hpp`):**

- Synchronous PUCT core: each tree node owns its position (`Board` with move history for repetition detection), visits, value sum and parent/children indices in a `std::deque`; the root is expanded eagerly; terminal nodes store ±1/0 and are never expanded; backed-up values flip sign on every edge.
- Evaluator interface (`Evaluation{value, policy}` + `Evaluator` / `BatchedEvaluator`): `UniformEvaluator` for tests and a placeholder `MaterialEvaluator` for the UCI shell (ADR-003; never training data). Phase 2 added `NeuralEvaluator`/`NeuralClient` behind the same interface (ADR-005).
- Defaults: `c_puct = 1.5`, Dirichlet α = 0.3 / ε = 0.25; evaluator output sanitized (non-finite/negative policy weights → 0, normalized, uniform fallback; value clamped to [−1, 1]).
- `bestMove` = most visits (tie: higher prior, then child order); `sampleMove(temperature)` ∝ visits^(1/T) with prior fallback; `advanceRoot` reuses the subtree between moves of a game.
- Unit tests cover mate-in-one, terminal roots, value perspective flips, visit/prior invariants, Dirichlet properties, deterministic seeding, invalid-output sanitization and tree reuse. Batched leaf evaluation with virtual loss and one game per worker were added in Phase 2; multi-game batched workers remain Phase 3 work.

### 5.6 Self-play and replay data

- **Rule:** all training positions come from games played by our own network + our own MCTS, starting from the standard initial position, with Dirichlet exploration.
- **Targets per position:** MCTS visit distribution (policy), game outcome W/D/L from side-to-move perspective (value).
- **Compute-saving features (once stable):**
  - calibrated resignation: resign only when root value and visit share stay beyond a conservative threshold for several consecutive moves; monitor false-resign rate in periodic full games;
  - adaptive/shortened games where safe; cap extremely long games as draws for training with real rules still governing outcomes;
  - restart positions from earlier games (paper recipe) later, once the baseline loop works.
- **Replay format:** fixed-size compact binary shards:
  - bit-packed input planes: 56 × 64 bits = 448 bytes;
  - sparse policy target: top 16–32 moves (uint16 index + uint16 probability ≈ 64–128 bytes);
  - value (int8), ply/flags/metadata (~8–16 bytes);
  - checksum and shard manifest.
  - Roughly 0.5–0.7 KB per position → 1M positions ≈ 0.5–0.7 GB; 8M ≈ 4–6 GB.
- **Replay management:** live in-session window of roughly 2–8M positions (RAM + memmap), growing retention, mix of recent data and uniform older data, optional policy-surprise sampling for hard positions. Archive finalized shards externally; prune oldest beyond retention. Start simple (uniform + recency) before adding prioritization.

### 5.7 Training recipe (starting point, tune from measurements)

- **Optimizer:** SGD + Nesterov momentum 0.9 (paper's CNN recipe) with weight decay; AdamW as an alternative if switching to attention. Start with conservative shared defaults.
- **Schedule:** warmup, then decay from a high initial LR toward a floor (the paper used 0.1 → 0.01 for SGD); tune batch/LR when moving from 8 GPUs to 2 T4.
- **Precision:** FP16 AMP on T4 (Turing has FP16 tensor cores, no bf16) with loss scaling; check numerical stability vs FP32 master weights. FP32 only for debugging.
- **Batch:** global 512–1024 initially (gradient accumulation if needed); 16 GB per T4 is plenty for these model sizes.
- **Replay ratio:** start around 2–4 presentations per newly generated position, scaled to keep trainer utilization high without overfitting stale data.
- **Checkpoint state:** model, optimizer, LR scheduler, AMP scaler, RNG states, generation index, replay shard offsets, config hash, code commit. Must resume bit-for-bit reasonably across sessions.
- **Metrics:** policy loss, value loss, value accuracy, policy entropy, game length, draw rate, resignation rate/false positives, self-play Elo vs previous champions, benchmark score, games/hour, positions/hour, samples/second, GPU utilization, CPU load, replay occupancy/age.

### 5.8 Evaluation protocol

**Internal (always available, pure from scratch):**

- **Training ladder:** candidate checkpoint vs frozen champion/anchors at fixed low visit count (e.g., 64–128 visits), color-swapped paired openings generated by us (random legal opening plies / early self-play positions, fixed seed), roughly 50–100 games per comparison.
- **Promotion gate:** promote a new champion only with statistically credible evidence (score/CI or SPRT), not on noisy single results.
- **Absolute internal Elo:** anchored to a fixed reference checkpoint; useful for tracking progress, not comparable to external ratings.

**External benchmark (approved: frozen Stockfish binary as test opponent only — never training, targets, code or data):**

- Download an official Stockfish binary into the eval environment only. Keep eval and training directories/secrets separate; audit that no eval games enter replay.
- Run fixed-visit model vs fixed-node Stockfish across a small matrix, e.g., our visits 64 / 256 / 1,000 / 10,000 / 100,000 vs Stockfish node budgets chosen to bracket 50% score. Report full W/D/L, score and confidence intervals, plus raw opponents' nodes — not just a headline rating.
- Also run practical time-control matches (e.g., 10+0.1 s, 60+1 s) on Kaggle T4 to measure real play strength.
- Elo estimates are **calibrated benchmark values against the stated opponent/nodes**, never presented as FIDE/CCRL ratings. Drawing direct comparisons to Stockfish 19 full strength is avoided because the gap is known and time/hardware differ.

### 5.9 Playing the engine / deployment

- **UCI engine:** our C++ engine exposes UCI (`uci`, `isready`, `position`, `go`, `stop`, `quit`, `info`), loads exported weights, supports visits/time/threads.
- **Kaggle / PC play:** use a free GUI (En Croissant, BanksiaGUI, Arena, CuteChess) pointing at our engine binary, or a small local Python board as a convenience (not part of the core).
- **Laptop export:** distill our strongest teacher (own search/replay only) into a small ~0.5M-parameter student, export to ONNX/FP32 CPU, and run reduced visits on the school laptop. It will be far weaker than the Kaggle teacher but should still beat casual players.
- **Inference optimization (later):** FP16 TorchScript/ONNX for Kaggle; TensorRT/INT8 only after training is stable and with careful validation. The paper saw an early INT8 collapse — quantization is a late, measured step, not a bring-up feature.
- **Phase 1 status:** the UCI shell (`cpp/src/uci_engine.cpp`) already speaks the core subset above (`uci`, `isready`, `ucinewgame`, `position`, `go` with nodes/movetime/clock/infinite limits, `stop`, `quit`) with the placeholder `MaterialEvaluator`, and passed an end-to-end smoke test (handshake, search, mate-in-one `a1a8`, stalemate `0000`, promotion `a7a8q`, illegal-move recovery, `go infinite` + `stop`, EOF handling). Learned weights, `setoption` for visits/threads and the neural evaluator arrive in Phase 2+.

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
| Free CPU notebooks (no GPU quota) and local laptop | Use them for unit tests, tiny dry runs, and cloud builds (Compiler Explorer + GitHub Actions CI; no local compiler) |

Quota is locked as 9 h/session and 20 h/week wall-clock on 2×T4. Only the reset day/time and TPU hours (separate quota) remain to be checked in your Kaggle account; they do not block the plan.

### 6.2 How to use the two T4s

- **Default split:** **GPU 0 = trainer**, **GPU 1 = self-play inference**. Trainer work on a 1–3M-param CNN does not need two GPUs; self-play is fed by 4 CPU cores and benefits more from a dedicated inference GPU.
- Threads on 4 CPU cores: start with 3 C++ self-play worker processes + main trainer process (1 loader thread each); measure contention. Pin threads; avoid oversubscription.
- Sync new weights to self-play at clear generation boundaries (e.g., every 15–30 minutes). Self-play games started on older weights finish under the weights they started with.
- **Alternatives, chosen by telemetry after Phase 2:**
  - self-play-starved (GPU 1 idle): optimize C++ / shrink net / lower visits, or run extra self-play on GPU 0 between training windows;
  - training-starved (GPU 0 maxed): use DDP on both GPUs for training blocks and pause one self-play worker;
  - never guess — log GPU utilization, games/hour, positions/hour and trainer throughput.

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
- **Publishing cadence within a session:** every 15–30 minutes: write checkpoint + new replay shard + metrics locally, then upload atomically (upload to temp names, then update latest manifest). Keep last 2–3 checkpoints. At session end, run restore-verification on the published manifest before committing.

### 6.5 Session lifecycle and time budget (9 h cap)

| Phase | Budget | Notes |
|---|---|---|
| Start / clone code / compile / run tests / restore state | ~20–30 min | Fail fast if perft or integrity checks fail; free CPU work done beforehand |
| Self-play + training loops | up to ~7.5 h | Hard wall-clock budget checked inside loops; e.g., stop launching at T−35 min |
| Periodic publishing | every 15–30 min | Overlaps with training; no lost progress on crash |
| Evaluation block | ~15–30 min (not every session) | Optional quick internal check; full eval in separate session |
| Finalize / upload / verify | ~20–30 min | Never cut into the 9 h hard cap |

- Target **~7–7.5 h of effective training compute per 8h45m session** at most; always stop early enough to publish.
- Weekly template (20 h weekly budget): two campaign sessions (~8.25 h each on separate days) + one eval/hygiene session (~2–3 h) + spare. Dev, compilation and unit tests happen on laptop/free CPU CI during the week.
- Every session starts with a 5–10 minute smoke test (perft + tiny self-play games + one optimizer step) before committing to a long run.
- **Idempotency:** sessions are numbered; publishing uses compare-and-swap on generation index so a stale or duplicate session cannot overwrite newer state.

---

## 7. Roadmap and milestones

Calendar assumes part-time development (~8–12 h/week of coding/analysis, with the Kaggle quota used steadily). The AI agent can write most code; the user must run Kaggle sessions, manage accounts and participate in decisions. Stages overlap slightly.

### Phase 0 — Setup (partly done, no GPU quota)

- **Done:** core decisions locked; repository skeleton created (`cpp/`, `third_party/chess-library/`, `tools/ce_runner.py`, `python/tests/`, `docs/`, `.github/workflows/ci.yml`, `README.md`, `.gitignore`); build environment chosen: cloud builds only — Compiler Explorer for iteration, GitHub Actions CI as the authoritative build/test matrix (ADR-002); repository pushed to <https://github.com/dinhas/ChessGo> with CI green on all three jobs (Linux GCC Release, Linux ASan/UBSan, Windows MSVC Release).
- **Remaining (user actions, non-blocking for authoring):**
  - before the first Kaggle GPU run: confirm 2×T4 access and the weekly quota reset time, create the private Hugging Face Hub repo, store the write token in Kaggle Secrets.
- **Exit:** repo pushed with green CI ✓; Kaggle/HF ready by the Phase 2 Kaggle smoke run (pending).

### Phase 1 — Rules wrapper + search core (weeks 1–3, CPU / cloud builds) — implemented 2026-12-19

- Vendored MIT `Disservin/chess-library` v0.9.12 (unmodified, pinned) and wrote our rules wrapper (`cpp/src/game.cpp`): validated FEN import, exact en-passant FEN/hash semantics, terminal priority, move history, strict UCI move parsing.
- Built the PUCT MCTS core (`cpp/src/mcts.cpp`) behind an `Evaluator` interface, with `UniformEvaluator` and the placeholder `MaterialEvaluator` (not training data).
- Built the UCI shell (`cpp/src/uci_engine.cpp` + `uci_main.cpp`) with worker-thread search, `go` limits, `stop`, clean `quit`/EOF handling.
- Built the test suites (perft standard + 14 edge positions; make/unmake invariants; 10k-game random stress; MCTS and UCI tests; Python UCI smoke) and ran them clean via Compiler Explorer on GCC 15.2 and Clang 19.1 with `-Wall -Wextra -Wpedantic -Werror`; heavy perft/stress all pass; UCI smoke verified against the real binary on Compiler Explorer.
- Added `cpp/CMakeLists.txt`, `.github/workflows/ci.yml` (Linux GCC Release full; Linux ASan/UBSan quick; Windows MSVC full; UCI smoke), `python/tests/test_uci_smoke.py`, docs.
- **Exit criteria status:** perft passes ✓; 10,000 random games with zero illegal/crashed games ✓; make/unmake invariants clean ✓; MCTS/UCI tests pass ✓; warning-free GCC + Clang builds ✓. **CI green:** yes — all three GitHub Actions jobs pass on `7e273c5` (Linux GCC Release full tests + UCI smoke, Linux GCC ASan/UBSan quick tests + UCI smoke, Windows MSVC Release full tests + UCI smoke). The first CI run caught a bug in the Python smoke test's transcript parsing; fixed in `7e273c5`.

### Phase 2 — End-to-end tiny RL loop + Kaggle harness (weeks 2–5, laptop + small Kaggle smoke runs) — implemented 2026-12-19

- **Encoding, policy index and replay format v1:** C++-authoritative 56-plane side-to-move encoding (4 plies × 12 pieces + castling/EP/halfmove/repetition/padding, rank-flip for Black), canonical 16-bit policy index (up to 20479) and top-32 quantised root-visit targets; fixed-size replay shards (64-byte header, 592-byte records, per-record + whole-shard CRC32, JSON sidecars, atomic writes) with Python verifier/sampler/window (`docs/encoding.md`, `docs/replay.md`, ADR-004).
- **Batched search, self-play and matches:** `MCTS::searchBatched()` with virtual loss and leaf deduplication; `chessgo-selfplay` running one game per worker with Dirichlet root noise, temperature sampling, ply-cap adjudication draw and replay shard output; `chessgo-match` evaluating candidate vs `random|uniform|material|neural` in colour-swapped pairs sharing random openings (baselines never used for training; ADR-005).
- **Neural bridge, Mini network and trainer:** local TCP `CGN1` protocol (`NeuralClient`/`NeuralEvaluator` ↔ coalescing Python `InferenceServer` with model registry `latest=0`/`champion=2`, optional CUDA FP16 autocast; `docs/inference-protocol.md`); Mini 4-block × 64-channel GroupNorm residual network (~0.40M parameters) with factorized from/to policy head (4096 logits + 4 promotion biases) and 3-way WDL value head used as `P(win) - P(loss)`; trainer with SGD+Nesterov, 2D+-only weight decay, linear warmup + cosine LR by global step, support-softmax policy CE over top-32 targets, WDL CE, AMP `GradScaler`, and atomic checkpoints restoring model/optimizer/scaler/global step/RNG states (ADR-005).
- **Stateless session harness:** local/HF Hub state store, manifest as single commit point with compare-and-swap publish protection, periodic + final publishes, final restore verification, replay window trimming, champion promotion gate, `eval.every_generations` with final-eval fallback, logged/skipped eval failures, time-budget guard with finalize reserve, token from env/Kaggle Secrets; `run_session.py`, `serve_model.py`, `configs/mini_smoke.yaml`, `configs/kaggle_smoke.yaml` (`docs/kaggle-runbook.md`, ADR-006).
- **Tests and verification:** C++ suites for encoding/replay/batched MCTS/self-play/match; Python unit tests plus real-binary protocol smoke, a two-session local CPU end-to-end smoke (`test_e2e_smoke.py`, 2 parallel self-play workers) and a parallel self-play smoke (`test_parallel_selfplay_smoke.py`: 3 concurrent real `chessgo-selfplay` workers against one inference server, checking shards, worker/game IDs and coalesced multi-worker forward passes). Inference-server unit tests run 4 concurrent clients and assert both coalescing and per-model batch separation. Local/CE checks: pytest **23 passed, 2 skipped** (the two real-binary smokes skip locally without binaries); Compiler Explorer GCC 15.2 `-O0` quick C++ suite **68 passed, 0 failed, 7 skipped**. Authoritative GitHub Actions CI (Linux GCC Release + CTest incl. protocol smoke, Linux ASan/UBSan, Windows MSVC, Python 3.12 CPU PyTorch job building the binaries and running the full pytest suite incl. e2e) passed all four jobs on commit `6f72172` (run 50402224531): Linux GCC Release full + CTest, Linux ASan/UBSan quick + UCI smoke, Windows MSVC full + UCI/neural protocol smoke, and Python 3.12 unit tests + real-binary two-session e2e smoke + stdlib neural protocol smoke.
- **Exit criteria status:** the complete self-play → train → save → restore → eval loop is implemented and covered by unit and real-binary smoke tests. **The 1–2 h Kaggle smoke session has not been run yet** — it is blocked on user setup (private HF Hub repo, `HF_TOKEN` in Kaggle Secrets, 2×T4 access/quota confirmation). Once it runs, record from its report: restore/resume continuity (`verifiedRestore`, session 2), loss decrease (`throughput.loss.first` vs `.last`), eval scores vs random/champion and promotion, and **first real throughput numbers** (inference positions/s, games/h, training samples/s, GPU utilization); then re-forecast timeline and Elo.

### Phase 3 — First real Kaggle campaigns (weeks 5–12, ~months 2–3)

- Move to Base 8×96 (or 6×96) model, 64–128 self-play visits, FP16, batched multi-game self-play in C++.
- Weekly rhythm: 2 campaign sessions, 1 eval/hygiene block; track ladder, promote champion via gate; keep replay healthy.
- Tune one or two knobs per week (LR, visits, batch, replay mix, exploration), log every experiment.
- **Exit:** clear strength improvement over multiple weeks; beats Mini, random, and simple own baselines decisively; internal ladder and first frozen-Stockfish benchmark results; throughput stable enough to forecast 3 months ahead.

### Phase 4 — Scale, tune, and ship playable engine (months 4–6)

- Scale to Main (10×128) if telemetry supports it; 128–300 visits; larger/growing replay, restart positions, policy-surprise sampling, calibrated resignation, FP16/INT8 inference experiments, optional attention architecture test.
- Final evaluation matrix at multiple search budgets and time controls; produce report with honest calibration and limitations.
- Export: UCI wrapper + GUI instructions; distill a small student (~0.5M params) for the school laptop; verify it runs and plays legal, sensible chess.
- **Exit:** strongest checkpoint selected, fully reproducible, all artifacts stored, benchmark table published in `docs/`.

### Phase 5 — Go / no-go on more compute (month 6+)

- Review Elo/hour and plateau. Options: continue Kaggle quota; rent an 8-GPU consumer node for multi-day runs (the paper's scale: tens to low hundreds of dollars in node time at recorded 2026 rates, excluding dev/eval); or reframe target.
- Even Phase 5 is not expected to beat full Stockfish 19. A separate, much larger plan would be required for that.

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

The paper's CNN run is roughly 1,400–1,900 T4-GPU-hours equivalent before its 80-CPU advantage; the attention run roughly 1,800–2,200+. So six months on Kaggle is a fraction of one paper run in GPU terms, and the 4-core CPU cap makes self-play the real limiting factor.

### 8.2 Rough throughput envelope to measure in Phase 2

For planning only, with 100-ply games and fresh-evaluation counts:

- 128 visits/move × 100 plies = 12,800 evaluations/game (less with tree reuse; roughly 8k–13k).
- At an aggregate 500–2,000 evaluations/s (Mini/Base nets, one T4), that is roughly **140–560 games/hour**.
- 20 h/week → roughly **3k–11k games/week**; six months → roughly **75k–300k games**. At 64 visits these numbers roughly double.
- That is far less than the paper's 3.25M games and 100B simulations. Efficiency choices (small nets, low visits early, high batching, C++ hot path, calibrated resignation) matter enormously.

### 8.3 Planning range (to be replaced by measurements)

- **End of Phase 3 (month 2–3):** a working, clearly learning AlphaZero-style engine; competitive with casual players; no reliable Elo claim yet.
- **End of Phase 4 (month 6, best case):** solid club-level play at normal search budgets; roughly low-thousands on the paper's fixed-node 64-visit ladder (planning range, not a promise). With more play-time search it is stronger than its self-play ladder number, but still nowhere near full Stockfish 19/Lc0.
- **If throughput is worse than expected** (likely if CPU search is slow): reduce visits/model size, prioritize C++ optimization, and expect a proportionally lower plateau.
- **With rented multi-GPU compute later:** the paper's recipe suggests high thousands on its benchmark at 100k searches after a 2.5-day 8-GPU run, with further gains from larger attention nets and more games — strong by any normal standard, still below top engines. AlphaZero 2018-level (~3,500–3,600 on that calibration) was estimated at 24 GPUs for a month in their extrapolation; current top engines require far more.

---

## 9. Risks and mitigations

| Risk | Likelihood / impact | Mitigation |
|---|---|---|
| Compute gap vs "beat Stockfish 19" | Certain / high | Explicit target reset; optimize within Kaggle; Phase 5 paid-GPU option; never claim top-engine strength without evidence |
| 4 CPU cores bottleneck self-play | High / high | C++ hot path, vendored bitboard rules library + thin wrapper, batch across games, low early visits, small nets, profile early in Phase 2; consider rented CPU/GPU later |
| Kaggle session dies / quota wasted | Medium / high | Publish every 15–30 min, hard time guards, incremental external state, idempotent session numbering, smoke tests, two independent copies of latest state |
| Rules bugs | Medium / high | Published perft suites (standard + 14 edge positions), wrapper unit/invariant tests, 10k-game random stress, zero-illegal-move assertions in every game; pinned library version with wrapper tests around its semantics |
| Third-party rules dependency (`chess-library`) | Low / medium | Vendored single header pinned by commit + SHA-256 (`VENDORED.md`), kept unmodified; wrapper isolates it behind `chessgo/game.hpp`; no search/eval code from it; can be replaced behind the wrapper if ever needed |
| Self-play collapse / draw loops / bad resignation | Medium / medium | Entropy/draw/length/resignation monitoring, conservative calibrated resignation, fallback checkpoints, promotion gates, revert bad experiments cleanly |
| FP16/INT8 numerical issues (INT8 collapse seen in paper) | Medium / medium | FP16 AMP with validation vs FP32; defer INT8/QAT until stable; validate exported model parity before use |
| Evaluation noise / self-deception | Medium / high | Paired color-swapped openings, fixed seeds, enough games, report CIs, frozen anchors, raw W/D/L + opponent nodes; separate benchmark from training |
| Scope creep (purity, features) | Medium / medium | No human data/books/tablebases/external weights; eval module isolated; no TPU/attention/QAT before baseline gates |
| Storage limit (20 GB) / lost replay | Medium / medium | Compact ~0.5–0.7 KB records, bounded replay, rotate shards, upload incrementally, prune old artifacts |
| Dev time / motivation over months | Medium / high | Incremental milestones with playable results early, weekly telemetry, reversible experiments, Phase 5 honest go/no-go |

---

## 10. Locked decisions and remaining setup items

### 10.1 Locked decisions (confirmed 2026-12-18, revised 2026-12-18/19)

| # | Decision | Answer locked into this plan |
|---|---|---|
| 1 | Target after reality check | **Strongest within Kaggle** — maximize strength on 2×T4 / 20 h/week over ~6 months, with a scale-up path to rented GPUs later; do not claim to beat full Stockfish 19. |
| 2 | Evaluation exception | **Yes, eval only** — a frozen Stockfish binary is allowed only as an external test opponent, never in training, targets, code or data. Internal ladder remains primary; Stockfish matches are an external benchmark. |
| 3 | Quota meaning | **20 h/week on 2×T4** = 40 T4-GPU-hours/week; 9 h/session hard cap; TPU hours, if used, are separate and deferred. |
| 4 | Persistent state | **Private Hugging Face Hub repo**, write token stored in Kaggle Secrets; Kaggle Datasets only as an optional fast-read mirror. |
| 5 | Stack | **C++20 + Python/PyTorch**; no Go requirement, no `python-chess`; search, network, training, self-play and UCI are ours. |
| 6 | Rules layer (revised 2026-12-18) | **Vendored MIT `Disservin/chess-library` v0.9.12** (pinned commit `e6ef6b7a…`, unmodified) behind our own wrapper; rules only — see ADR-001. |
| 7 | Build environment (confirmed 2026-12-18) | **Cloud builds only:** Compiler Explorer API (`tools/ce_runner.py`) for iteration + GitHub Actions CI for the full matrix; no local compiler install and no WSL compiling — see ADR-002. |

### 10.2 Remaining setup items (non-blocking; user actions)

- **GitHub repo (done):** pushed to <https://github.com/dinhas/ChessGo>; Phase 1 was green on `7e273c5` across Linux GCC Release, Linux ASan/UBSan and Windows MSVC. Phase 2 pushes run four jobs: Linux GCC Release (full C++ + CTest incl. neural protocol smoke), Linux ASan/UBSan (quick C++ + UCI smoke), Python 3.12 CPU PyTorch (builds C++ binaries, full pytest incl. two-session real-binary e2e smoke) and Windows MSVC (full C++ + UCI + neural protocol smoke).
- **Phase 2 implementation (done 2026-12-19):** go-ahead executed — neural bridge, Mini network, batched self-play, trainer, replay format, stateless HF state/orchestrator and docs are implemented and tested locally/CE/CI (see Phase 2 and README).
- **Kaggle / Hugging Face (needed before the Phase 2 Kaggle smoke run):** confirm 2×T4 access and note the weekly quota reset time; create a private HF Hub repo for checkpoints/replay (dataset repo, e.g. `yourname/chessgo-state`); create a write token and store it in Kaggle Secrets as `HF_TOKEN`; enable Internet in the notebook; then follow `docs/kaggle-runbook.md` with `configs/kaggle_smoke.yaml`. Never commit tokens.
- **Your time:** rough hours/week available for running Kaggle sessions and reviewing results (calendar estimates assume ~8–12 h/week of development/analysis, most code written by the AI agent).
- **First smoke run (next action):** run the 1–2 h Kaggle smoke session, then record the real throughput numbers, loss curve and eval/promotion results in `PLAN.md` and `README.md` and re-forecast Phase 3.

---

## 11. References

- Stockfish 19 release notes (2026-09-05): <https://stockfishchess.org/blog/2026/stockfish-19>
- B. Braun, *Engineering Efficient Self-Play Chess: Search, Replay, and Throughput Under Limited Compute*, arXiv:2609.37447 (2026): <https://arxiv.org/abs/2609.37447>
- Reference implementation, results and caveats (MIT; used as design reference only): <https://github.com/BertilBraun/alphazero-chess>
- Model cards and calibration details: <https://huggingface.co/BertilBraun/alphazero-chess>
- Leela Chess Zero: <https://lczero.org/>
- Kaggle notebook docs (session limits, saved output, accelerators): <https://www.kaggle.com/docs/notebooks>
- Disservin, `chess-library` v0.9.12 (MIT) — vendored rules library, commit `e6ef6b7a54a38534864f4cdafe8354162cd3e23e`: <https://github.com/Disservin/chess-library>
- Compiler Explorer (cloud compile/run service used for Phase 1 iteration): <https://godbolt.org/>

---

## Revision history

- **2026-12-18:** Plan finalized; decisions locked; pre-implementation baseline.
- **2026-12-19:** Rules layer revised to vendored MIT `Disservin/chess-library` v0.9.12 behind our own wrapper (ADR-001); build environment locked to cloud builds via Compiler Explorer + GitHub Actions CI (ADR-002); Phase 1 implemented and verified (rules wrapper, PUCT MCTS core, evaluator interface + placeholders, UCI shell, C++/Python tests, CMake, CI workflow, docs); roadmap, risks, decisions and references updated.
- **2026-12-19 (follow-up):** Repository pushed to GitHub; first CI run built cleanly on all three platforms and passed all C++ tests, caught a transcript-parsing bug in the Python UCI smoke test (fixed in `7e273c5`); all three CI jobs green. Next: Phase 2.
- **2026-12-19 (Phase 2):** Implemented the end-to-end tiny RL loop — C++ 56-plane encoder/policy index, replay v1 shards with CRC32 and sidecars, batched MCTS with virtual loss, `chessgo-selfplay` and `chessgo-match`, `CGN1` neural bridge, Mini network (4×64, factorized policy + WDL), trainer with AMP and atomic checkpoints, coalescing inference server with model registry, local/HF state store with manifest CAS publishing, stateless `SessionRunner` orchestrator with promotion gate and time-budget guards, `mini_smoke`/`kaggle_smoke` configs, runbook and ADR-004..006; local pytest/CE checks green, CI matrix extended with Python CPU e2e and neural protocol smoke. Phase 2 committed and pushed as `6f72172`; all four CI jobs green (run 50402224531). Kaggle smoke session and first real throughput numbers pending user HF/Kaggle setup.
