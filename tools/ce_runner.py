#!/usr/bin/env python3
"""Run Chessgo C++ tests on Compiler Explorer (godbolt.org) -- no local toolchain needed.

The script bundles the entry .cpp file together with every local project header it
includes (recursively) into a single translation unit, submits it to the public
Compiler Explorer compile+execute API, and prints the compiler diagnostics and the
program's stdout/stderr.

Usage:
    python tools/ce_runner.py cpp/tests/test_main.cpp
    python tools/ce_runner.py cpp/tests/test_main.cpp -- --quick --filter=perft
    python tools/ce_runner.py --list-compilers

Requires only Python 3.9+ and internet access. Compiler Explorer's public service is
rate-limited and has execution-time limits, so this is a convenience runner for quick
checks; GitHub Actions CI remains the source of truth for full test runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = [
    ROOT / "cpp" / "include",
    ROOT / "third_party" / "chess-library",
]
CE_BASE = "https://godbolt.org/api"
DEFAULT_COMPILER = "g152"  # x86-64 GCC 15.2
DEFAULT_CXXFLAGS = "-std=c++20 -O2 -Wall -Wextra"

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
PRAGMA_ONCE_RE = re.compile(r"^\s*#\s*pragma\s+once\b")


def resolve_local_include(name: str, current_file: Path) -> Path | None:
    candidates = [current_file.parent / name]
    candidates += [d / name for d in INCLUDE_DIRS]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def bundle(entry: Path, extra_sources: list[Path] | None = None) -> str:
    """Inline local project includes into a single translation unit."""
    seen: set[Path] = set()
    out: list[str] = []

    def emit(path: Path) -> None:
        if path in seen:
            return
        seen.add(path)
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if PRAGMA_ONCE_RE.match(line):
                continue
            m = INCLUDE_RE.match(line)
            if m:
                target = resolve_local_include(m.group(2), path)
                if target is not None:
                    emit(target)
                    continue
            out.append(line)
        out.append("")

    # Extra translation units (e.g. cpp/src/*.cpp when running the UCI shell) are
    # emitted before the entry file so the entry's main() comes last.
    for source in extra_sources or []:
        emit(source.resolve())
    emit(entry.resolve())
    return "\n".join(out) + "\n"


def http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="GET" if payload is None else "POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "chessgo-ce-runner/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def text_of(blocks) -> str:
    if not blocks:
        return ""
    text = "\n".join(b.get("text", "") for b in blocks)
    return text if text.endswith("\n") else text + "\n"


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("entry", nargs="?", help="entry .cpp file (e.g. cpp/tests/test_main.cpp)")
    parser.add_argument("--compiler", default=DEFAULT_COMPILER, help=f"Compiler Explorer compiler id (default {DEFAULT_COMPILER})")
    parser.add_argument("--cxxflags", default=DEFAULT_CXXFLAGS, help="compiler flags passed to the compiler")
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP timeout in seconds")
    parser.add_argument("--save-bundle", type=Path, help="write the bundled single-file source here")
    parser.add_argument("--extra-source", action="append", default=[], metavar="FILE",
                        help="additional .cpp translation unit to bundle before the entry (repeatable)")
    parser.add_argument("--stdin-file", type=Path, help="feed this file to the program's stdin")
    parser.add_argument("--stdin-text", default="", help="feed this text to the program's stdin")
    parser.add_argument("--dry-run", action="store_true", help="bundle only; do not contact the server")
    parser.add_argument("--list-compilers", action="store_true", help="list available C++ compilers and exit")
    parser.add_argument("run_args", nargs="*", help="program arguments (after --)")
    args = parser.parse_args(argv)

    if args.list_compilers:
        compilers = http_json(f"{CE_BASE}/compilers/c++", timeout=60)
        for c in compilers:
            name = c.get("name", "")
            if "gcc 1" in name or "clang 1" in name:
                print(f"{c.get('id'):>24}  {name}  {c.get('semver', '')}")
        return 0

    if not args.entry:
        parser.error("entry .cpp file is required (or use --list-compilers)")
    entry = Path(args.entry)
    if not entry.is_absolute():
        entry = ROOT / entry
    if not entry.is_file():
        print(f"error: entry file not found: {entry}", file=sys.stderr)
        return 2

    extra_sources: list[Path] = []
    for raw in args.extra_source:
        extra = Path(raw)
        if not extra.is_absolute():
            extra = ROOT / extra
        if not extra.is_file():
            print(f"error: extra source not found: {extra}", file=sys.stderr)
            return 2
        extra_sources.append(extra)
    if args.stdin_file and args.stdin_text:
        parser.error("--stdin-file and --stdin-text are mutually exclusive")

    stdin_text = args.stdin_text
    if args.stdin_file:
        stdin_text = args.stdin_file.read_text(encoding="utf-8")

    source = bundle(entry, extra_sources)
    if args.save_bundle:
        args.save_bundle.parent.mkdir(parents=True, exist_ok=True)
        args.save_bundle.write_text(source, encoding="utf-8")
    try:
        entry_label = str(entry.relative_to(ROOT))
    except ValueError:
        entry_label = str(entry)
    extra_label = f" (+{len(extra_sources)} extra source(s))" if extra_sources else ""
    print(f"[ce_runner] bundled {entry_label}{extra_label} -> {len(source.encode('utf-8')) / 1024:.0f} KiB, "
          f"{len(source.splitlines())} lines; compiler={args.compiler}", flush=True)
    if args.dry_run:
        return 0

    payload = {
        "source": source,
        "options": {
            "userArguments": args.cxxflags,
            "compilerOptions": {"executorRequest": True},
            "filters": {"execute": True, "commentOnly": True, "labels": True},
            "executeParameters": {"args": " ".join(args.run_args), "stdin": stdin_text},
        },
    }

    t0 = time.time()
    try:
        result = http_json(f"{CE_BASE}/compiler/{args.compiler}/compile", payload, timeout=args.timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"[ce_runner] HTTP {exc.code}: {body[:2000]}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"[ce_runner] request failed: {exc}", file=sys.stderr)
        return 3
    elapsed = time.time() - t0

    build = result.get("buildResult") or {}
    build_out = text_of(build.get("stderr")) + text_of(build.get("stdout"))
    stdout = text_of(result.get("stdout"))
    stderr = text_of(result.get("stderr"))

    if build.get("code", 0) != 0:
        print(f"[ce_runner] compile FAILED (build code {build.get('code')}) in {elapsed:.1f}s", file=sys.stderr)
        print(build_out.rstrip(), file=sys.stderr)
        return 1
    if build_out.strip():
        print("[ce_runner] compiler diagnostics:")
        print(build_out.rstrip())

    print(f"[ce_runner] build ok ({build.get('execTime', '?')} ms); execute time {result.get('execTime', '?')} ms; "
          f"round trip {elapsed:.1f}s")
    if stdout:
        print(stdout, end="" if stdout.endswith("\n") else "\n")
    if stderr:
        print("[ce_runner] program stderr:")
        print(stderr.rstrip(), file=sys.stderr)

    if result.get("timedOut") or build.get("timedOut"):
        print("[ce_runner] EXECUTION TIMED OUT on the server", file=sys.stderr)
        return 4
    code = result.get("code")
    if code is None:
        code = build.get("code", 0)
    return int(code) if isinstance(code, int) and 0 <= int(code) < 256 else (1 if code else 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
