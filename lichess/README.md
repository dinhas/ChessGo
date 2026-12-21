# Testing Chessgo on Lichess — free only

No paid hosting, no rented GPU, no paid APIs. Everything below is free:
a throwaway Lichess **bot account** + the external [`lichess-bot`](https://github.com/lichess-bot-devs/lichess-bot)
driver running on **this laptop**, playing casual (unrated) games against
your main account. The bot plays with `models/best.pt` through the real
`chessgo-uci` engine (`chessgo_engine.py` → `play_uci.py` → inference server).

> ⚠️ **The bot-account upgrade is irreversible.** A bot account can never
> become a normal account again. Use a brand-new throwaway account for
> testing — **never upgrade your main account.**

## Step 0 — No-account preflight (do this first, takes ~1 min)

Verify the engine entry point lichess-bot will spawn speaks UCI and loads
your checkpoint, without any Lichess account:

```powershell
# from repo root — expect: id name ..., readyok, info ..., bestmove <move>
@('uci','isready','position startpos','go nodes 32','quit') | python lichess/chessgo_engine.py
```

If this fails (checkpoint load error, binary missing), fix that first —
see `docs/ui.md` prerequisites (`build/Release/chessgo-uci.exe`).

## Step 1 — Throwaway bot account (free, ~2 min)

1. Create a **new** Lichess account, e.g. `ChessgoTestBot`. Don't play any
   games on it yet.
2. While logged into it: lichess.org → your profile menu → **Upgrade to BOT
   account**, confirm. (Upgrade before playing games on that account.)
3. Create an OAuth token: **lichess.org/account/oauth/token**
   - Description: `Chessgo test bot`
   - Scopes: enable the **bot** scopes (`bot:play` — just tick all boxes)
   - Copy the `lp_…` token (shown once).

## Step 2 — Config (token stays local, gitignored)

```powershell
Copy-Item lichess/config.yml.example lichess/config.yml
# edit lichess/config.yml: paste your token (replace the lp_xxx placeholder)
```

`config.yml.example` is already set for safe testing: casual only (rated
commented out by omission), rapid/classical only, one game at a time,
matchmaking off, ponder off, fixed 1.5 s/move (`go_commands.movetime` —
CPU-friendly; remove those lines to use the game clock instead).

## Step 3 — Install lichess-bot (free, external tool)

Clone it next to this config (gitignored path):

```powershell
git clone https://github.com/lichess-bot-devs/lichess-bot.git lichess/lichess-bot
python -m pip install -r lichess/lichess-bot/requirements.txt
```

## Step 4 — Run + challenge yourself

Terminal, from the **repo root** (paths in config.yml are relative to it):

```powershell
python lichess/lichess-bot/lichess-bot.py --config lichess/config.yml
```

Leave it running (laptop on + online). Then from your **main** Lichess
account, open the bot's profile and send a **casual** challenge
(e.g. 15+10 rapid). The bot accepts, greets you, and plays with
`models/best.pt`. Ctrl+C stops it (in-flight game gets aborted — finish or
resign the game first if you care about the record; it's casual anyway).

## Notes / gotchas

- **Rated games:** deliberately disabled. Enable only by adding `rated`
  under `challenge.modes` — and only once the bot plays sanely; a weak
  just-trained net will bleed rating fast.
- **Speed:** laptop CPU inference is slow; that's why the example config
  uses fixed `movetime` and long time controls. Bullet/blitz will flag.
- **`chessgo_engine.py` env overrides:** `CHESSGO_CHECKPOINT`,
  `CHESSGO_UCI`, `CHESSGO_DEVICE` (e.g. `cuda` on Kaggle). Defaults:
  `models/best.pt`, `build/Release/chessgo-uci.exe`, CPU.
- **Tokens:** `lichess/config.yml` is gitignored. Never commit it, never
  paste the token anywhere else. Revoke/regenerate at the token page if leaked.
- **Kaggle hosting is not recommended** for the Lichess bot: sessions die
  after ≤9 h mid-game. Kaggle is for training/self-play (free quota);
  the laptop hosts Lichess tests. (See `configs/kaggle_smoke.yaml`.)
- lichess-bot is an external driver only (separate process, like the frozen
  Stockfish exception in ADR-009) — no lichess-bot code is vendored here.
