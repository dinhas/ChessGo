# Chessgo web UI

A local browser UI to **play your trained bot**, **watch two checkpoints duel
live**, and run **batch matches** — without giving up the repo's core rule:
C++ is authoritative for encoding, legal moves and game-end classification.

## How it works

```
browser (React + react-chessboard)
   │  REST + WebSocket
   ▼
python/chessgo/ui_server.py  (FastAPI, one active game)
   │  spawns per-colour UCI subprocesses
   ▼
chessgo-uci --evaluator neural ──CGN1──▶ InferenceServer (python/chessgo)
   (model_id 0/1 per checkpoint)          (checkpoints registered on demand)
```

- The backend sends full `position … moves …` lines to `chessgo-uci` and reads
  back three Chessgo UCI extension replies (ADR-010):
  `legalmoves: e2e4 …`, `fen: …`, `status: playing|check|checkmate|…`.
  Legal-move hint dots, the board FEN and mate/draw detection all come from C++.
- `chess.js` runs in the browser **only** as a display mirror for SAN text and
  captured pieces. It never decides whether a move is legal or the game ended;
  the backend asks C++ again after every move and the engine's answer wins.
- One inference server serves both colours (`model_id` registry already existed
  for matches), so bot-vs-bot duels and batch matches can mix checkpoints.
- The eval bar shows UCI's `score cp` converted to White's perspective;
  note the UCI shell's cp is `round(rootValue × 400)`, so treat it as the
  engine's value scaled to pawns, not a true centipawn evaluation.

## Prerequisites

1. **Built C++ binaries** — `chessgo-uci` (all modes) and `chessgo-match`
   (batch panel). Easiest on this repo's cloud setup: build via GitHub Actions
   or any machine with CMake ≥ 3.20 + a C++20 compiler, then point the UI at
   the binary (auto-discovery checks `build/`, `build/Release/`, … then PATH;
   override with `--uci-bin`/`--match-bin` or `CHESSGO_UCI`/`CHESSGO_MATCH`).
   The binary must be current: older builds without the
   `legalmoves`/`fen`/`status` replies time out and the UI says so.
2. **A checkpoint** to play a trained bot — any SL/RL `.pt` (the UI scans
   `runs/**/*.pt`, `state/**/*.pt`, `checkpoints/**/*.pt` and also registers
   whatever path you pick/launch with). With none selected the bot is the
   material placeholder toy (clearly labelled; never training data, ADR-003).
3. **Python deps:** `python -m pip install -r python/requirements-ui.txt`
   (FastAPI/uvicorn on top of the normal requirements).
4. **Node ≥ 18** for the frontend build/dev server.

## Run it

Production-style (backend serves the built frontend):

```sh
cd ui/frontend && npm install && npm run build && cd ../..
python python/scripts/play_ui.py --model-a runs/sl_mini_cpu/best.pt
# → http://127.0.0.1:8911
```

Without a checkpoint preloaded: the UI still starts an empty inference server,
so you can pick/register a discovered checkpoint from the UI after launch. The
material placeholder remains available without loading any model.

```sh
python python/scripts/play_ui.py
```

Development (hot reload; Vite proxies `/api` and `/ws` to the backend):

```sh
python python/scripts/play_ui.py --port 8911        # terminal 1
cd ui/frontend && npm install && npm run dev        # terminal 2 → http://localhost:5173
```

Useful launcher flags: `--model-a/--model-b` (initial checkpoints, ids 0/1),
`--device cpu|cuda…`, `--amp`, `--uci-bin`, `--match-bin`, `--port`.

## Modes

- **Play the bot** — you vs a checkpoint/placeholder, colour choice, visits
  slider (search nodes per move), drag or click-to-move, promotion picker,
  takeback, resign, board flip, FEN load (validated by C++), sounds, themes.
- **Bot vs bot** — pick both models + per-side visits, watch one live game
  with pace control, pause/resume/stop, eval bar + per-ply eval graph.
  Set a side to **MCTS only** (the preset buttons do this for White/candidate)
  to run plain `chessgo-uci` material evaluation with no inference server,
  e.g. MCTS-only vs model+MCTS; the batch-match tab accepts the same pick.
- **Batch match** — runs `chessgo-match` headless via `match_runner.py` and
  shows W/D/L, score, 95% CI and Elo diff. Honest limitation: the match
  binary prints only at the end and its details file contains **no move
  lists**, so batch games cannot be replayed in the UI (yet) and there is no
  per-game progress — just elapsed time while it runs.

## Tests

- `python/tests/test_ui_server.py` drive the backend against a stdlib fake
  UCI engine (`python/tests/fake_uci.py`) — no C++ binary needed.
- `python/tests/test_uci_smoke.py` (real binary, CI) also asserts the
  `legalmoves`/`fen`/`status` extension replies.
- Frontend: `cd ui/frontend && npm run build` type-checks and bundles.
