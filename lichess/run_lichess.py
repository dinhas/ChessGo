#!/usr/bin/env python3
"""Normal Lichess runner for the Chessgo test bot, with a Stockfish mode.

Without any extra flag this launches the external lichess-bot driver
(``lichess/lichess-bot/lichess-bot.py``, gitignored clone) with the usual
config, exactly as in lichess/README.md step 4 — the bot accepts incoming
challenges and does its configured matchmaking.

With ``--vs-stockfish`` the same bot is started and, once its Lichess
account answers, this runner sends one outgoing challenge to a Stockfish
bot account through the Lichess API (the same
``POST /api/challenge/{username}`` call lichess-bot's own matchmaking makes,
see ``lib/matchmaking.py`` in the lichess-bot clone). The running bot then
plays that game with chessgo_engine.py as usual. If the Stockfish bot is
offline or declines, the failure is printed and the bot simply keeps
running its normal accept/matchmaking behaviour — Ctrl+C stops everything.

Examples (run from the repo root, laptop on + online):

    python lichess/run_lichess.py                       # normal mode
    python lichess/run_lichess.py --vs-stockfish        # vs @StockfishLowDepth, casual 10+10
    python lichess/run_lichess.py --vs-stockfish StockfishLowDepth --minutes 15 --rated

Extra lichess-bot arguments go after ``--``, e.g. ``-- -v`` for verbose
bot logging. The bot token is read from the config file and never printed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "lichess" / "config.yml"
DEFAULT_STOCKFISH_USER = "StockfishLowDepth"
TOKEN_PLACEHOLDER = "lp_xxxxxxxxxxxxxxxxxxxx"


def bot_script_path() -> Path:
    return REPO_ROOT / "lichess" / "lichess-bot" / "lichess-bot.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="lichess-bot config (default: lichess/config.yml; relative paths resolve from the cwd)",
    )
    parser.add_argument(
        "--vs-stockfish",
        nargs="?",
        const=DEFAULT_STOCKFISH_USER,
        default=None,
        metavar="USERNAME",
        help=(
            "also challenge this Stockfish bot account once the bot is online "
            f"(default user: {DEFAULT_STOCKFISH_USER}; bare --vs-stockfish uses it). "
            "Without this flag the runner is the normal lichess-bot launcher."
        ),
    )
    parser.add_argument("--minutes", type=int, default=10, help="challenge base time in minutes (default 10)")
    parser.add_argument("--increment", type=int, default=10, help="challenge increment in seconds (default 10)")
    parser.add_argument("--rated", action="store_true", help="send a rated challenge (default: casual)")
    return parser


def build_bot_command(config: Path, passthrough: list[str]) -> list[str]:
    """lichess-bot argv for this runner (testable without launching anything)."""
    return [sys.executable, str(bot_script_path()), "--config", str(config), *passthrough]


def build_challenge_payload(*, rated: bool, minutes: int, increment: int) -> dict[str, object]:
    """Challenge body, mirroring lichess-bot's matchmaking payload keys."""
    return {
        "rated": rated,
        "variant": "standard",
        "clock.limit": minutes * 60,
        "clock.increment": increment,
    }


def read_config(config_path: Path) -> dict[str, str]:
    """Token + base URL from the lichess-bot config (token never printed by callers).

    Uses PyYAML when available (a lichess-bot dependency) and falls back to a
    plain ``token:``/``url:`` line scan so this runner still works without it.
    """
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415 - optional, lichess-bot dep

        loaded = yaml.safe_load(text) or {}
        token = str(loaded.get("token") or "")
        url = str(loaded.get("url") or "https://lichess.org/")
    except Exception:  # noqa: BLE001 - fall back to line scan below
        token_match = re.search(r'^\s*token:\s*"?([^"\s#]+)"?', text, flags=re.MULTILINE)
        url_match = re.search(r'^\s*url:\s*"?([^"\s#]+)"?', text, flags=re.MULTILINE)
        token = token_match.group(1) if token_match else ""
        url = url_match.group(1) if url_match else "https://lichess.org/"
    return {"token": token.strip(), "url": url.strip().rstrip("/") or "https://lichess.org"}


def _request_json(url: str, token: str, *, payload: dict[str, object] | None = None, timeout: float = 10.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        method="POST" if payload is not None else "GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if payload is not None else {}),
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
    parsed = json.loads(body) if body.strip() else {}
    return parsed if isinstance(parsed, dict) else {}


def wait_for_account(base_url: str, token: str, proc: subprocess.Popen, timeout_seconds: float = 30.0) -> bool:
    """Poll GET /api/account until the bot account answers (or the bot dies)."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            _request_json(f"{base_url}/api/account", token, timeout=5.0)
            return True
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):  # bad token: retrying cannot help
                return False
        except Exception:  # noqa: BLE001 - transient network error, keep polling
            pass
        time.sleep(1.0)
    return False


def create_challenge(base_url: str, token: str, username: str, payload: dict[str, object]) -> tuple[bool, str]:
    """Send one outgoing challenge; return (ok, human-readable detail)."""
    url = f"{base_url}/api/challenge/{urllib.parse.quote(username, safe='')}"
    try:
        response = _request_json(url, token, payload=payload)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").strip()
        try:
            detail = str(json.loads(detail).get("error") or detail)
        except Exception:  # noqa: BLE001 - keep the raw body as the detail
            pass
        return False, f"HTTP {error.code}: {detail or error.reason}"
    except Exception as error:  # noqa: BLE001 - report, do not crash the bot
        return False, str(error)
    challenge_id = str(response.get("id") or "")
    if challenge_id:
        return True, f"challenge {challenge_id} sent to {username} ({base_url}/@/{username})"
    return False, f"no challenge id in Lichess response: {response.get('error') or response}"


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw:  # everything after the first -- goes to lichess-bot verbatim
        split = raw.index("--")
        raw, passthrough = raw[:split], raw[split + 1 :]

    args = build_parser().parse_args(raw)
    config = args.config if args.config.is_absolute() else (Path.cwd() / args.config).resolve()
    script = bot_script_path()
    if not script.is_file():
        print(
            f"run_lichess: lichess-bot not found at {script}\n"
            "Clone it (see lichess/README.md step 3):\n"
            "  git clone https://github.com/lichess-bot-devs/lichess-bot.git lichess/lichess-bot",
            file=sys.stderr,
        )
        return 2
    if not config.is_file():
        print(
            f"run_lichess: config not found: {config}\n"
            "Create it from the example (see lichess/README.md step 2):\n"
            "  Copy-Item lichess/config.yml.example lichess/config.yml",
            file=sys.stderr,
        )
        return 2

    settings: dict[str, str] | None = None
    if args.vs_stockfish is not None:
        settings = read_config(config)
        if not settings["token"] or settings["token"] == TOKEN_PLACEHOLDER or "xxxx" in settings["token"]:
            print(
                f"run_lichess: no real bot token in {config} — replace the placeholder "
                "(lichess.org/account/oauth/token, scopes: all bot scopes). See lichess/README.md step 1-2.",
                file=sys.stderr,
            )
            return 2

    command = build_bot_command(config, passthrough)
    print(f"run_lichess: starting {' '.join(command)}", flush=True)
    proc = subprocess.Popen(command, cwd=REPO_ROOT)
    try:
        if args.vs_stockfish is not None and settings is not None:
            print(f"run_lichess: waiting for the bot account to come online...", flush=True)
            if not wait_for_account(settings["url"], settings["token"], proc):
                print("run_lichess: account check failed/timed out; trying the challenge anyway.", flush=True)
            payload = build_challenge_payload(rated=args.rated, minutes=args.minutes, increment=args.increment)
            ok, detail = create_challenge(settings["url"], settings["token"], args.vs_stockfish, payload)
            print(f"run_lichess: {'Stockfish challenge OK — ' if ok else 'Stockfish challenge FAILED — '}{detail}", flush=True)
            if not ok:
                print("run_lichess: bot keeps running normally (accept/matchmaking per config). Ctrl+C to stop.", flush=True)
        return int(proc.wait())
    except KeyboardInterrupt:
        print("\nrun_lichess: stopping the bot...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        return 130
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
