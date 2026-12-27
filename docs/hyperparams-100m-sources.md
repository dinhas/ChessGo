# 100M SL hyperparameters — sources, extracted pro recipes, reasoning

Status: round-1 evidence pack for subagent verification. Every external number
below was extracted from the linked full text (arXiv HTML/PDF), not from
memory. Local repo facts cite files in this repo. Round 1 attempt died on the
agent usage limit before returning; this is the relaunch pack.

Local arithmetic re-verified 2026-12-27 by executing `build_model` +
`parameter_count` (python/chessgo/model.py) on this machine:
- 96ch×8 emb32 val32×128 = 1,619,623 params, ~0.087 GMACs/pos (v2 ✓ matches
  `configs/sl_kaggle_gpu.yaml:7`)
- 128ch×10 emb32 val32×128 = **3,252,583 params** ✓, ~0.191 GMACs/pos
  (2.2× v2 trunk MACs); +SE = 3,294,983 params, same trunk MACs to 3 dp
- 160ch×12 emb32 = 5,844,519 params, ~0.357 GMACs/pos (4.1× v2)
- Steps @100M unique: bs512 → 195,313/ep; **bs1024 → 97,657/ep**
  (2ep = 195,314 ✓); bs2048 → 48,829/ep
- Wall-clock @100M/epoch: 1500 pos/s → 18.5h; 2200 → 12.6h; 3000 → 9.3h;
  5000 → 5.6h. (2ep doubles these.)
- Cumulative AdamW decay exponent ≈ avg_lr × wd × T (cosine avg ≈ peak/2):
  wd1e-4 → 0.020; wd1e-3 → 0.195; **wd5e-3 → 0.98**; wd1e-2 → 1.95.
  [ROUND-1 AUDIT CORRECTION: the earlier "Braun ≈2.25 in the same units —
  pros run ~10× our cum-exp" framing is WITHDRAWN. Realized Braun avg LR
  is (0.1+0.0266)/2 = 0.0633 (cum-exp 2.59, not 2.25 — 0.055 was the
  full-schedule average, and he never reached his 0.01 floor), and
  cum-exp is not comparable across optimizer families anyway (Braun:
  coupled L2 with momentum amplification up to ×1/(1−0.9); Muennighoff:
  coupled Adam wd gets adaptively rescaled; ours: direct decoupled
  shrink). Valid common currency = peak lr×wd per step: Braun 1e-5,
  Muennighoff 2e-5, ours@wd1e-3 was 2e-6 (5–10× BELOW both) → proposal
  raised to **wd5e-3 = 1e-5/step exactly**, cum-exp 0.98 (see §2).]
- Trainer support check (grep python/chessgo): **no EMA, no label smoothing,
  no dropout** anywhere. Flagging any of those as a knob would be inventing
  features. Existing TrainConfig knobs confirmed present: optimizer,
  batch_size, gradient_accumulation_steps, lr_max/lr_min, warmup_steps,
  decay_steps, weight_decay, momentum, nesterov, adam_beta1/2/eps,
  policy_weight/value_weight, grad_clip, amp, inference_zero_planes.

## 0. Problem restated + hard constraints (local facts)

- Task: from-scratch SL pretrain (`python/scripts/train_sl.py`) on ~100M
  Stockfish-labelled positions (assumed same provenance as the 7M pool:
  soft top-k policy target + cp-threshold WDL, FEN counters fixed `0 1` so
  planes 17–19 are constant zero — see `configs/sl_kaggle_gpu.yaml:82-84`).
- Compute: free Kaggle only, 1×T4 16GB for SL (`train_sl.py` is single-device;
  no DDP), ~20 h/week quota, ~600 min/session, resume via `last.pt`.
  T4 has FP16 tensor cores, no BF16 (`configs/sl_kaggle_gpu.yaml:3-4`).
- Trainer options that actually exist: AdamW or SGD+Nesterov
  (`python/chessgo/trainer.py:361-396`); linear warmup + cosine to `lr_min`
  as a pure function of step (`trainer.py:198-210`); grad-clip;
  weight decay on `ndim>=2` params only (`trainer.py:346-359`).
  No label smoothing, no dropout, no augmentation hooks in the SL path.
- v2 baseline (proven in this repo): 96ch×8blk emb32 val32×128 (1,619,623
  params), AdamW bs512 lr1.5e-3→0 cosine, warmup100, wd1e-4, value_weight0.5,
  clip1.0, FP16, 3 epochs×7M ≈40k steps; run ended with val loss still
  improving (`configs/sl_kaggle_gpu.yaml:6-15`, `docs/rl-v3-design.md` §1.1
  best val ≈2.369). That file pre-plans the next step: "128ch x10 (3.25M) is
  the next step only if this run still underfits" — condition met.
- Strict resume: optimizer fields incl. batch-schedule-relevant lr/warmup/
  decay/weight_decay are locked at first checkpoint
  (`trainer.py:65-79` OPTIMIZER_CONFIG_FIELDS; `configs/sl_kaggle_cpu.yaml:51-55`).

## 1. Sources (links verified live; numbers extracted from full text)

### S1. Braun 2026 — limited-compute AlphaZero chess (closest pro analogue)
https://arxiv.org/abs/2609.37447 (full text: https://arxiv.org/html/2609.37447v1)
Self-play RL on 8×RTX 4070 SUPER, 2.5 days, 6.32M-param 14×160 CNN,
836.6M presentations over ~209M materialized positions (16M live replay),
408,500 optimizer steps. Extracted recipe (App. D.3 + §3.8/4.3.5):
- Global batch **2048** (8 ranks ×256), "selected as part of the learning
  recipe rather than for throughput alone"
- **Nesterov SGD**, momentum 0.9, **weight decay 0.0001**, **grad clip 1.0**
- LR **warms 0→0.1 over 1,000 steps**, then **linear schedule to 0.01**
  (final LR at checkpoint selection ≈0.0266 — schedule endpoint is a floor
  ~10% of peak, not zero)
- **4 presentations per admitted replay position** (reuse ratio 4)
- Primary policy + value losses weight **1.0 each**
- "**AdamW had also trained successful models**; the choice of SGD does not
  mean AdamW failed" — [ROUND-1 CORRECTION: frozen-replay tests are tied
  to warm-up/LR settings per §4.3.5 verbatim ("Frozen-replay tests helped
  choose warm-up and learning-rate settings before committing to self-play
  runs"); the AdamW sentence is separate. Do not claim the optimizer itself
  was A/B-selected on frozen replay.]
- Progressive sizing: 12×128 → 14×160 (reported) → 19×176 continuation
  "recovered parity but did not establish a higher plateau" (limited test);
  function-preserving growth vs independent catch-up unresolved
- Distillation student (470k params) trained 110k steps on frozen 20M
  snapshot (~23 epochs in §4.3.8 counting) still gained from many epochs
- torch.compile **disabled** for training stability
Limits: RL/self-play targets (not SL teacher), 8×4070S ≫ 1×T4, BF16 available.

### S2. Silver et al. 2017 — AlphaZero
https://arxiv.org/abs/1712.01815 (full text: https://arxiv.org/html/1712.01815v1)
- **700,000 steps × mini-batch 4096** (≈2.9B presentations), chess: 44M games
- LR **0.2**, dropped ×0.1 three times (0.02, 0.002, 0.0002) — i.e. step
  decay to 0.1% of peak, no cosine, no zero floor
- Loss = MSE(value) + CE(policy) + c‖θ‖² L2 (§2, eq.1); chess data NOT
  symmetry-augmented (rules asymmetric)
Limits: TPU-scale RL; optimizer details not stated in the HTML Methods.

### S3. McIlroy-Young et al. 2020 — Maia (supervised chess SL, closest task)
https://arxiv.org/abs/2006.01855 (full text: https://arxiv.org/html/2006.01855v3)
- **Adam**, **batch 1024**, **400,000 steps** (409.6M presentations), 6blk×64ch
- Step decay factor 0.1 at steps 80k/200k/360k (Table 3; prose says two
  drops from 200k — table is authoritative) ⇒ final LR ≈0.1% of initial
- Policy+value heads trained jointly (equal weights in prose)
- Size chosen under compute: "Going to a larger network, such as 24 blocks
  and 320 filters, yielded a small performance boost at a significant cost
  in compute" — i.e. modest net preferred at fixed compute for SL chess
- Inputs sampled 1/32 of moves during training; hyperparams tuned on val
Limits: human-move prediction (one-hot), TensorFlow Adam constants from
table/prose are partially garbled in HTML conversion (initial LR shown as
0.1 in Table 3, 0.01 in prose) — cite only batch/steps/decay-pattern/optimizer
family from Maia, NOT its absolute LR.

### S4. Muennighoff et al. 2023 — data-constrained scaling (epochs question)
https://arxiv.org/abs/2305.16264 (full text: https://arxiv.org/html/2305.16264v5)
- "training with **up to 4 epochs** of repeated data yields negligible
  changes to loss compared to having unique data" at fixed compute;
  beyond ~4 epochs the value of repeating decays toward zero
- BUT for repeated data the compute-optimal allocation shifts to
  **smaller models for more epochs** vs naive Chinchilla extrapolation
  (Fig.1 right) — excess parameters are wasted when data repeats
- Their setup (App. S): **Adam (not AdamW)**, β1=0.9, β2=0.999 default
  (0.95 used except at the two largest budgets — "slightly lower final loss
  and fewer loss spikes"), ε=1e-8, **weight decay 0.1** (coupled into Adam,
  hence adaptively rescaled — NOT directly comparable to decoupled AdamW
  decay), **dropout 0.1** (not adoptable here: no dropout in trainer),
  clip 1.0, **1% linear warmup**, cosine decay **10×** over training
  (floor = 10% of peak, not zero)
- Worked example in text: compute-optimal params for 100M tokens ≈7M
  (LLM tokens — NOT directly chess positions; flagged, see §3)
Limits: LLMs/text; transfer of epoch-count conclusion is qualitative.

### S5. Hoffmann et al. 2022 — Chinchilla (compute-optimal sizing + schedule)
https://arxiv.org/abs/2203.15556 (full text: https://arxiv.org/html/2203.15556v1)
- For fixed FLOPs: scale params and tokens **equally** (~20 tokens/param
  at the frontier); **cosine cycle length should match total tokens**
  (App. B: decay ~10× over the run is near-optimal)
- AdamW ≥ Adam at matched schedule ("independent of the learning rate
  schedule, AdamW trained models outperform models trained with Adam");
  AdamW only overtakes Adam ~80% through the cosine — endpoint matters
Limits: LLMs again; 20 tok/param does not transfer numerically to chess
positions (each position carries a full legal-move policy distribution).

### S6. Goyal et al. 2018 — large-minibatch scaling (SGD only)
https://arxiv.org/abs/1706.02677 (full text: https://arxiv.org/html/1706.02677v2)
- **Linear scaling rule**: batch ×k ⇒ LR ×k (SGD+momentum, ResNet/ImageNet),
  plus gradual warmup; accuracy invariant up to batch 8192
Limits: explicitly SGD. For AdamW the repo's proven anchor (bs128→512,
lr 7e-4→1.5e-3, i.e. √-scaling, `configs/sl_kaggle_gpu.yaml:14`) is the
empirical basis used here; a 2× batch extrapolation (512→1024) is small.

### S7. Loshchilov & Hutter — cosine annealing (SGDR) + AdamW
https://arxiv.org/abs/1608.03983 (cosine formula ηt = ηmin + ½(ηmax−ηmin)
(1+cos(π Tcur/Ti)); one finite cosine to ηmin≈0 is the degenerate case)
https://arxiv.org/abs/1711.05101 (decoupled WD: optimal WD decouples from LR
for Adam; AdamW "allows it to compete with SGD with momentum" on images)

### S8. McCandlish et al. 2018 — critical batch size
https://arxiv.org/abs/1812.06162
Gradient-noise scale predicts the largest useful batch; it grows as loss
falls. Supports bs1024 being far below the useful-batch ceiling for a
~200-step-thousands run (AZ 4096, Braun 2048, Maia 1024 all ≥ ours).

### S9. "Neural Networks for Chess" (2022) — NOT a pro recipe (downgraded)
https://arxiv.org/abs/2209.01506 (PDF extracted 2026-12-27, 268 pp.)
Inspected: it is a tutorial book — toy Keras examples (AND/XOR, polynomial
fit) and a HexapawnZero demo trained with `epochs=256, batch_size=16`
(§5.9 listing), plus general advice ("Adam usually converges much faster…
but can also fail"). **No production Lc0 training constants.** Listed here
only so nobody cites it later as Lc0 evidence. No number from S9 is used.

## 2. Current proposal (`configs/sl_100m_kaggle_gpu.yaml`) + per-knob reasoning

| Knob | Value | Reasoning (source) |
|---|---|---|
| Architecture | 128ch×10blk emb32 val32×128 (3,252,583p) | MAIN preset pre-planned in v2 config conditional on underfit (local). Braun needed 6.32M @836M pres.; Maia SL (6blk×64ch, heads differ) found 24blk×320ch gave "small performance boost at significant cost" — i.e. modest net preferred at fixed compute. [ROUND-1: earlier "0.72M" deleted — that's this repo's own 64×6/emb32 count (sl_kaggle_cpu.yaml:18), not Maia's.] 100M unique ≈31 pos/param at 1 epoch (S4 worked example ≈7M params/100M tokens is LLM-only). 160×12 rejected on FLOPs/time + inference cost. Equal-FLOPs 96×8×4ep (34.4 vs 38.0 ×10¹⁵ MACs) not excluded by evidence; docs-only fallback if benchmark <2200 pos/s (round-2 erratum: it is NOT in the YAML — YAML fallbacks are bs512 batch + epochs:1 quota only) (S4: https://arxiv.org/html/2305.16264v5). |
| Epochs / presentations | 2 (200M pres., ~195k steps @bs1024) **+ binding quota gate** | S4: ≤4 epochs ≈ fresh data; Braun reuse=4 (S1). [ROUND-1: "≈one quota week" was wrong at the 2200 pos/s midpoint (25.3h). Gate: 2ep fits 20h only at ≥~2,800 pos/s; below that epochs:1 pre-checkpoint or plan a 2-week span. 2 not 4 because wall-clock + S4's decaying value of epochs 3–4.] |
| Batch size | 1024 | Maia SL exactly 1024 (S3); Braun 2048/AZ 4096 ≥ ours (S1,S2); S8 ceiling far above. **Gated by binding frozen-replay A/B (§3b), not throughput alone** (round-1 Required #2). |
| Optimizer | AdamW β(0.9,0.999) ε1e-8 **+ pre-registered A/B switch rule** | SL task ⇒ Maia precedent is Adam (S3); S5: AdamW ≥ Adam endpoint; Braun: AdamW "also trained successful models" (S1 §4.3.5 — frozen-replay tied to warmup/LR only). In-repo v2 AdamW evidence, zero in-repo SGD SL evidence. Switch to SGD only if it wins the A/B by ≥1% relative val policy loss (§3b). |
| LR peak | 2.0e-3 @bs1024 | √-scaling from proven repo anchor bs512/1.5e-3 (S6 is SGD-only; 2× extrapolation; 1.5e-3×√2=2.12e-3, proposal 6% below). Conservative vs linear rule (would be 3e-3). Maia absolute LR not transferred (garbled, Adam≠AdamW). Validated by A/B gate, not assumed. |
| LR schedule | cosine → **0**, warmup 1000 steps | S7 cosine formula; S5 match cycle to total tokens. Warmup 1000 = Braun's exact step count at bs2048 (2.05M samples vs our 1.02M — step-exact, sample-halved); ≈0.5% of run (S4: 1%). **lr_min=0 deliberate** (best.pt selection by val loss makes a fully-annealed tail safe; Braun never reached his 0.01 floor — selected at 0.0266 — so he's weak evidence for a floor; Chinchilla App. B: 10×-decay only "slightly more performant" than →0). Optional 10% floor 0.0002 in §3. |
| Weight decay | **0.005** (AdamW, matrices only) [round-1 fix from 0.001] | Peak lr×wd/step is the valid cross-family currency: Braun 1e-5, Muennighoff 2e-5 (coupled Adam caveat), ours@1e-3 was 2e-6 (5–10× below). **0.005@2e-3 = 1e-5/step = Braun's product exactly** (7.5e-6 at bs512 fallback, still in bracket), cum-exp ≈0.98, still 20× below Muennighoff's 0.1. Products not strictly comparable across families (coupled+momentum vs decoupled) — bracket, not equality. |
| Value weight | 0.5 (policy 1.0) | Repo SL precedent (policy-primary). Braun RL uses 1.0/1.0 (S1), Maia equal (S3) — both different target types (game outcome/human move) vs our engine-WDL; keeping repo value is the conservative choice. Flagged §3. |
| Grad clip | 1.0 | Unanimous: S1, S4 (1.0). |
| Precision/layout | FP16 AMP, channels_last, no compile | T4 has no BF16 (local); Braun also disables compile for training (S1). |
| SE blocks | off | Repo presets all off; Braun §4.3.3: global pooling "appeared to learn faster, with no clear final-strength difference… qualitative observation" (SE was the other implemented mechanism). Don't gamble the main run. |
| Val split/every | ~0.2% val, every 10k steps | Local trainer evaluates FULL val dir per validation (`train_sl.py`), so 1% val would dominate runtime at 100M scale. |
| Data storage | mmap from mounted dataset | 100M×820B≈82GB ≫ /kaggle/working ~20GB (local). Gating constraint, not a hyperparameter. |

## 3. Open uncertainties explicitly handed to the verifier

1. **Optimizer**: SGD+Nesterov (Braun/AZ lineage, lr≈0.05@bs1024 by linear
   scaling from 0.1@2048, wd1e-4 coupled) vs AdamW (Maia SL lineage + repo
   v2 evidence). Is keeping AdamW defensible for a from-scratch SL run, or
   should the config switch / mandate a frozen-replay A/B first (S1 method)?
2. **Weight decay magnitude**: is 1e-3 defensible, or do S1/S4 products
   imply 5e-3–1e-2 at lr2e-3? Consider GN scale-invariance + only 2 epochs.
3. **Architecture vs epochs tradeoff at fixed FLOPs** (S4's
   smaller-model-more-epochs correction vs S1's 6.32M@reuse4): is
   128×10×2ep the right cell, vs 96×8×4ep at similar FLOPs, vs 128×10×1ep
   + warm-restart second cosine?
4. **lr_min**: 0 (repo) vs 10%-of-peak floor (S1/S4/S5)? Effect on
   best-checkpoint quality if the run is stopped at quota end.
5. **Batch/LR pair**: bs1024/lr2e-3 (sqrt) vs bs512/lr1.5e-3 (proven) vs
   bs2048 (Braun)? Is the benchmark gate sufficient?
6. **Value weight 0.5** vs pro 1.0 (S1/S3) — any evidence engine-WDL SL
   should differ?
7. Any knob missing entirely that pros use and this trainer supports
   (e.g. EMA — check trainer.py; if unsupported, say so, don't invent).

## 3b. Resolution protocol — BINDING pre-flight gate (round-1 Required #2)

Braun's method (S1 §4.3.5): frozen-replay tests chose warm-up/LR before
committing. Applied as a binding gate (now in the YAML header, not docs-only):
- Freeze a fixed ~5M-position subset + fixed val set from the 100M pool.
- Short A/B, ~5k-step cosines @bs1024: (a) AdamW lr2e-3 wd0.005 warmup250
  (proposal), (b) SGD+Nesterov lr0.05 wd1e-4 momentum0.9 warmup100–250
  (Braun's 1000 steps = 20% of the test would distort it — scaled down).
  Compare val policy loss/top1 + value accuracy.
- PRE-REGISTERED RULE: default AdamW (Maia + in-repo v2); switch YAML train
  block to SGD ONLY if SGD wins val policy loss by ≥1% relative (offsets
  short-horizon AdamW bias). Cost: 5k steps = 5.12M samples/arm ≈39 min/arm
  @2200 pos/s, ~1.3h total ≈6.5% of weekly quota. (Round-1 corrected the
  earlier "15–30 min/arm, <1h" estimate.)
- The 50-step throughput benchmark measures pos/s ONLY; it cannot validate
  lr2e-3@bs1024 (never run in-repo; v2 ran bs512).
- Honest limit: a 5k-step A/B cannot measure wd/memorization — wd stays a
  literature+arithmetic call (peak-product bracket, §2).

## 4. Verification log

- Round 1 attempt #1: subagent died on agent usage limit (no verdict).
- Round 1 (ses_d4a8ae8a8ffeo2TIIXzQZtBbZu): **REQUEST_CHANGES**. Required:
  (1) wd 0.001→0.005 [DONE], (2) binding A/B gate in YAML + pre-registered
  rule + scaled SGD warmup + corrected cost [DONE], (3) absolute quota gate
  ≥2,800 pos/s [DONE], (4) batch_size-unlocked/decay_steps-locked correction
  + edit-into-YAML rule [DONE], (5) pack corrections (Muennighoff Adam+dropout,
  cum-exp withdrawal, Maia 0.72M deletion, §4.3.3 SE, frozen-replay scope)
  [DONE]. Approved knobs: arch 128×10, AdamW family, cosine→0+w1000, value_wt
  0.5, clip, FP16/no-compile (Braun −18% verified verbatim by grep), SE off,
  planes mask, no-EMA restraint. Optionals: lr_min 10% floor 0.0002 (kept 0,
  deliberate), value_weight 1.0 A/B arm (not adopted; retunable live),
  memory_format split-brain note, fail-loud from_dict (code change, out of
  scope for a config task), 96×8×4ep fallback if <2200 pos/s [docs-only;
  round-2 erratum corrected the "noted in YAML" claim].
  Verifier also confirmed: all YAML keys parse (no typos), params/steps/
  wall-clock arithmetic correct, Braun compile −18% verbatim.
- Round 2: **APPROVE (fully, no required changes)**. All 5 required items
  re-verified (arithmetic re-executed, YAML re-parsed, citations re-read).
  One cosmetic erratum (fallback-location claim + stale duplicate log block)
  — fixed, see above/below.
- Round 3: **APPROVE (fully)** — cosmetic fixes confirmed (single §4 log,
  96×8×4ep correctly docs-only, YAML values unchanged, no unknown keys).
