#!/usr/bin/env python3
"""Head-to-head dec27 vs dec23: 10 matches across search settings & openings.

Reuses the repo match harness end-to-end (single InferenceServer holding both
models + chessgo-match binary + paired colour-swapped games + SPRT verdict),
so masks/featuresets match exactly what the play UI uses:

  * dec27 = models/dec27.pt  (128ch x10, 20 planes, mask [17,18,19] declared)
  * dec23 = models/dec23.pt  (96ch x8,  20 planes, masked via legacy source rule)

Every match is colour-swapped pairs (each engine plays White once and Black
once per pair), so "different sides" is covered by construction; matches
vary visits (16..512), batch size, c_puct, opening randomness, and seed.
A grand SPRT (promote_score=0.55, alpha=beta=0.05) over all games gives the
credible verdict; per-match scores show *where* any edge lives (fast vs deep
search matters: dec27 is ~2.2x the FLOPs, so at fixed visits it thinks with
the same budget but slower wall-clock; at fixed time it would search less).

    python python/scripts/match_dec27_vs_dec23.py               # full 10
    python python/scripts/match_dec27_vs_dec23.py --quick       # smoke (2 tiny)
    python python/scripts/match_dec27_vs_dec23.py --matches 1,3,7
    python python/scripts/match_dec27_vs_dec23.py --device cpu  # default cpu

Outputs: stdout table + runs/dec27_vs_dec23/report.json (+ per-match details).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.checkpoint_mask import mask_for_checkpoint  # noqa: E402
from chessgo.inference_server import InferenceServer  # noqa: E402
from chessgo.match_runner import (  # noqa: E402
    MatchSettings,
    MatchSide,
    paired_candidate_scores,
    promotion_decision,
    run_match,
    score_interval,
)
from chessgo.trainer import read_checkpoint_metadata  # noqa: E402

CANDIDATE = _REPO_ROOT / "models" / "dec27.pt"
OPPONENT = _REPO_ROOT / "models" / "dec23.pt"
ID_CANDIDATE, ID_OPPONENT = 0, 1


def default_match_binary() -> str:
    for cand in (_REPO_ROOT / "build" / "Release" / "chessgo-match.exe",
                 _REPO_ROOT / "build" / "chessgo-match"):
        if cand.is_file():
            return str(cand)
    return "chessgo-match"


# 10 matches: (label, visits, games, batch, c_puct, opening_plies, seed)
# games are colour-swapped pairs (even counts). Seeds differ per match so
# openings don't repeat across settings. Total = 520 games.
MATCHES: list[dict[str, Any]] = [
    {"label": "fast-16v",      "visits": 16,  "games": 40, "batch": 4,  "c_puct": 1.5,  "opening_plies": 4,  "seed": 101},
    {"label": "fast-32v",      "visits": 32,  "games": 40, "batch": 4,  "c_puct": 1.5,  "opening_plies": 4,  "seed": 202},
    {"label": "mid-64v",       "visits": 64,  "games": 60, "batch": 8,  "c_puct": 1.5,  "opening_plies": 6,  "seed": 303},
    {"label": "mid-128v",      "visits": 128, "games": 60, "batch": 8,  "c_puct": 1.5,  "opening_plies": 6,  "seed": 404},
    {"label": "deep-256v",     "visits": 256, "games": 60, "batch": 16, "c_puct": 1.5,  "opening_plies": 8,  "seed": 505},
    {"label": "deep-512v",     "visits": 512, "games": 40, "batch": 16, "c_puct": 1.5,  "opening_plies": 8,  "seed": 606},
    {"label": "wide-128v",     "visits": 128, "games": 60, "batch": 4,  "c_puct": 2.0,  "opening_plies": 10, "seed": 707},
    {"label": "narrow-128v",   "visits": 128, "games": 60, "batch": 4,  "c_puct": 1.0,  "opening_plies": 10, "seed": 808},
    {"label": "startpos-128v", "visits": 128, "games": 40, "batch": 8,  "c_puct": 1.5,  "opening_plies": 0,  "seed": 909},
    {"label": "longopen-256v", "visits": 256, "games": 60, "batch": 16, "c_puct": 1.5,  "opening_plies": 16, "seed": 1010},
]

QUICK: list[dict[str, Any]] = [
    {"label": "smoke-16v", "visits": 16, "games": 4, "batch": 4, "c_puct": 1.5, "opening_plies": 4, "seed": 1},
    {"label": "smoke-32v", "visits": 32, "games": 4, "batch": 4, "c_puct": 1.5, "opening_plies": 4, "seed": 2},
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", type=Path, default=CANDIDATE, help="candidate checkpoint (default models/dec27.pt)")
    p.add_argument("--opponent", type=Path, default=OPPONENT, help="opponent checkpoint (default models/dec23.pt)")
    p.add_argument("--match-bin", default=None, help="chessgo-match binary (default build/Release/chessgo-match.exe)")
    p.add_argument("--device", default="cpu", help="inference device (cpu|cuda); CPU is the safe laptop default")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False, help="FP16 autocast (cuda only)")
    p.add_argument("--quick", action="store_true", help="2 tiny smoke matches instead of the full 10")
    p.add_argument("--matches", default=None, help="comma-separated 1-based match numbers to run, e.g. 1,3,7")
    p.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "runs" / "dec27_vs_dec23")
    p.add_argument("--timeout-seconds", type=float, default=3600.0, help="per-match timeout")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path, tag in ((args.candidate, "candidate"), (args.opponent, "opponent")):
        if not path.is_file():
            print(f"error: {tag} checkpoint not found: {path}", file=sys.stderr)
            return 2
    binary = args.match_bin or default_match_binary()
    if not Path(binary).is_file():
        print(f"error: chessgo-match binary not found: {binary} (build it or pass --match-bin)", file=sys.stderr)
        return 2

    plan = list(QUICK) if args.quick else list(MATCHES)
    if args.matches and not args.quick:
        wanted = {int(t.strip()) for t in args.matches.split(",") if t.strip()}
        plan = [m for i, m in enumerate(MATCHES, start=1) if i in wanted]
        if not plan:
            print(f"error: no matches selected by --matches {args.matches!r}", file=sys.stderr)
            return 2

    server = InferenceServer(host="127.0.0.1", port=0, device=args.device, amp=args.amp,
                             max_forward_batch=64, coalesce_seconds=0.0, use_onnx_cpu=False)
    server.start()
    results: list[dict[str, Any]] = []
    tot_w = tot_d = tot_l = 0
    all_pairs: list[float] = []
    started_all = time.monotonic()
    try:
        meta = {}
        for mid, path in ((ID_CANDIDATE, args.candidate), (ID_OPPONENT, args.opponent)):
            model = server.register_checkpoint(mid, str(path))
            mask = mask_for_checkpoint(str(path))
            if mask:
                server.set_zero_planes(mid, mask)
            m = read_checkpoint_metadata(str(path))
            meta[mid] = {"path": str(path), "model_config": m.get("model_config"),
                         "input_planes": m.get("input_planes"), "mask": list(mask),
                         "params": sum(p.numel() for p in model.parameters())}
            print(f"[model {mid}] {path.name}: ch={model.config.channels} blk={model.config.blocks} "
                  f"planes={server.model_input_planes(mid)} mask={list(mask)} params={meta[mid]['params']:,}")
        port = server.port

        def side(mid: int, visits: int) -> MatchSide:
            return MatchSide(kind="neural", visits=int(visits), host="127.0.0.1", port=port,
                             model_id=int(mid), featureset=server.model_input_planes(mid))

        print(f"\n{'#':<3} {'match':<15} {'v':>5} {'g':>4}  {'W-D-L (dec27)':<15} {'score':>6} {'Elo':>7}  95% CI       time")
        for idx, spec in enumerate(plan, start=1):
            details_out = args.out_dir / f"match{idx}_{spec['label']}_details.jsonl"
            settings = MatchSettings(
                games=int(spec["games"]), visits=int(spec["visits"]), batch_size=int(spec["batch"]),
                c_puct=float(spec["c_puct"]), opening_plies=int(spec["opening_plies"]),
                seed=int(spec["seed"]), swap_colors=True, details_out=details_out,
                timeout_seconds=float(args.timeout_seconds),
            )
            t0 = time.monotonic()
            summary = run_match(binary, side(ID_CANDIDATE, spec["visits"]), side(ID_OPPONENT, spec["visits"]), settings)
            elapsed = time.monotonic() - t0
            w, d, l = int(summary["wins"]), int(summary["draws"]), int(summary["losses"])
            tot_w += w; tot_d += d; tot_l += l
            pairs = paired_candidate_scores(summary.get("details"))
            if pairs:
                all_pairs.extend(pairs)
            lo, hi = summary["score_ci95"]
            elo = summary["elo_diff"]
            print(f"{idx:<3} {spec['label']:<15} {spec['visits']:>5} {spec['games']:>4}  "
                  f"{w}-{d}-{l:<11} {summary['score']:>6.3f} {elo if elo is None else round(elo, 1)!s:>7}  "
                  f"[{lo:.3f},{hi:.3f}]  {elapsed:.0f}s", flush=True)
            results.append({**spec, "wins": w, "draws": d, "losses": l, "score": summary["score"],
                            "ci95": summary["score_ci95"], "elo_diff": elo,
                            "paired_scores": pairs, "elapsed_s": round(elapsed, 1)})

        grand = score_interval(tot_w, tot_l, tot_d)
        verdict = promotion_decision(tot_w, tot_d, tot_l, method="sprt", promote_score=0.55,
                                     promote_min_games=100, paired_scores=all_pairs or None)
        stronger = ("dec27" if verdict["decision"] == "promote"
                    else "dec23 (dec27 rejected)" if verdict["decision"] == "reject"
                    else "INCONCLUSIVE — keep playing / more games")
        print(f"\nGRAND TOTAL (dec27 vs dec23): {tot_w}W-{tot_d}D-{tot_l}L over {tot_w+tot_d+tot_l} games")
        print(f"score={grand['score']:.4f}  95% CI {grand['score_ci95']}  Elo diff={grand['elo_diff']}")
        print(f"SPRT(0.55, a=b=0.05): decision={verdict['decision']} llr={verdict.get('llr')}")
        print(f"VERDICT: stronger model = {stronger}   (wall {time.monotonic()-started_all:.0f}s)")

        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = {"candidate": meta[ID_CANDIDATE], "opponent": meta[ID_OPPONENT],
                  "device": args.device, "matches": results,
                  "grand": {"wins": tot_w, "draws": tot_d, "losses": tot_l, **grand},
                  "sprt": verdict, "stronger": stronger,
                  "wall_seconds": round(time.monotonic() - started_all, 1)}
        (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report: {args.out_dir / 'report.json'}")
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
