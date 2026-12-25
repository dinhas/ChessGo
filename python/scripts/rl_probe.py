#!/usr/bin/env python3
"""RL v3 admission probe (docs/rl-v3-design.md §10.1).

Plays a fixed number of self-play games per start type (0-6) with the
warm-start checkpoint served exactly as it will be played (its declared /
legacy inference mask applied), aggregates per-type outcome statistics from
the C++ sidecars, evaluates the frozen probe gates, and measures raw
throughput for the §10.4 cost model. Probe shards are copied flat into
``<work-dir>/probe_gen0/`` so a passing probe with unchanged settings can
seed generation 0 of the campaign (``state.probe_seed_dir``).

Smoke usage (notebook, a few samples per type):
    python python/scripts/rl_probe.py --config configs/rl_v3_kaggle.yaml \
        --work-dir /kaggle/working/rl_v3_probe --games-per-type 4 --visits 64

Full admission probe (frozen campaign settings):
    python python/scripts/rl_probe.py --config configs/rl_v3_kaggle.yaml \
        --work-dir /kaggle/working/rl_v3_probe --strict
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.checkpoint_mask import mask_for_checkpoint  # noqa: E402
from chessgo.config import load_config  # noqa: E402
from chessgo.constants import START_TYPE_NAMES  # noqa: E402
from chessgo.gates import cluster_bootstrap_ratio  # noqa: E402
from chessgo.inference_server import InferenceServer  # noqa: E402
from chessgo.orchestrator import _splitmix_worker_seed  # noqa: E402
from chessgo.replay import load_sidecar_entries  # noqa: E402
from chessgo.rl_pools import PoolManager  # noqa: E402
from chessgo.selfplay_bridge import SelfPlayWorkerSpec, run_selfplay_workers  # noqa: E402
from chessgo.trainer import resolve_device  # noqa: E402

LOGGER = logging.getLogger("chessgo.rl_probe")

# Frozen §10.1 probe gates.
GATE_MATE_CONVERSION = 0.45
GATE_MATE_ENDGAME = 0.45
GATE_DECIDED_SHARP = 0.20
GATE_DECIDED_DEFAULT = 0.15
GATE_DECISIVE_ROWS = 0.25
GATE_CAP_DEFAULT = 0.30
GATE_CAP_TIGHT_TYPES = {4, 5, 6}
GATE_CAP_TIGHT = 0.15
GATE_REPETITION_BEFORE_30 = 0.10
GATE_MEDIAN_MATING_PLIES = 40


def _parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"--set expects dotted.path=value, got {raw!r}")
        key, text = raw.split("=", 1)
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        overrides[key.strip()] = value
    return overrides


def _type_params(config: Any, start_type: int) -> dict[str, Any]:
    """Per-type exploration table (§5.4); mirrors SessionRunner._type_selfplay_params."""
    sp = config.selfplay
    if start_type == 0:
        return {
            "temperature_plies": int(sp.temperature_plies),
            "temperature": float(sp.temperature),
            "dirichlet_epsilon": float(sp.dirichlet_epsilon),
            "use_noise": True,
            "noise_plies": None,
        }
    if start_type == 1:
        return {
            "temperature_plies": 0,
            "temperature": 1.0,
            "dirichlet_epsilon": 0.10,
            "use_noise": True,
            "noise_plies": 6,
        }
    return {
        "temperature_plies": 0,
        "temperature": 1.0,
        "dirichlet_epsilon": 0.0,
        "use_noise": False,
        "noise_plies": 0,
    }


def _default_binary(name: str) -> str:
    import os

    env_value = os.environ.get("CHESSGO_" + name.upper().replace("-", "_"))
    if env_value:
        return env_value
    for candidate in (
        _REPO_ROOT / "build" / name,
        _REPO_ROOT / "build" / "Release" / f"{name}.exe",
        _REPO_ROOT / "build" / f"{name}.exe",
        Path(f"/kaggle/working/Chessgo/build/{name}"),
    ):
        if candidate.is_file():
            return str(candidate)
    return name


def aggregate_type(entries: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(entries)
    mate = [e for e in entries if str(e.get("reason")) == "checkmate"]
    decided = [e for e in entries if int(e.get("result", 0)) != 0]
    capped = [e for e in entries if bool(e.get("adjudicated"))]
    repetition_early = [
        e
        for e in entries
        if str(e.get("reason")) == "threefold_repetition" and int(e.get("plies", 0)) < 30
    ]
    plies = [int(e.get("plies", e.get("records", 0))) for e in entries]
    mating_plies = [int(e.get("plies", 0)) for e in mate]
    total_rows = sum(int(e.get("records", 0)) for e in entries)
    decisive_rows = sum(int(e.get("records", 0)) for e in mate)
    draw_reasons: dict[str, int] = {}
    for entry in entries:
        if int(entry.get("result", 0)) == 0:
            reason = str(entry.get("reason") or "unknown")
            draw_reasons[reason] = draw_reasons.get(reason, 0) + 1
    denom = float(games) if games else 1.0
    return {
        "games": games,
        "positions": total_rows,
        "matePct": len(mate) / denom,
        "decidedPct": len(decided) / denom,
        "capPct": len(capped) / denom,
        "repetitionBefore30Pct": len(repetition_early) / denom,
        "drawReasonMix": draw_reasons,
        "avgPlies": float(statistics.mean(plies)) if plies else 0.0,
        "medianMatingPlies": float(statistics.median(mating_plies)) if mating_plies else None,
        "decisiveRowFraction": decisive_rows / total_rows if total_rows else 0.0,
        "_per_game": [(int(e.get("records", 0)) if str(e.get("reason")) == "checkmate" else 0, int(e.get("records", 0))) for e in entries],
    }


def evaluate_probe_gates(per_type: dict[str, Any], overall_decisive: dict[str, float]) -> dict[str, Any]:
    gates: list[dict[str, Any]] = []

    def check(name: str, value: Any, threshold: float, passed: bool, detail: str = "") -> None:
        gates.append(
            {
                "name": name,
                "value": value,
                "threshold": threshold,
                "pass": bool(passed),
                **({"detail": detail} if detail else {}),
            }
        )

    def pct(type_id: int, key: str) -> float:
        entry = per_type.get(str(type_id), {})
        return float(entry.get(key, 0.0))

    check("mate_conversion", pct(4, "matePct"), GATE_MATE_CONVERSION, pct(4, "matePct") >= GATE_MATE_CONVERSION)
    check("mate_endgame", pct(5, "matePct"), GATE_MATE_ENDGAME, pct(5, "matePct") >= GATE_MATE_ENDGAME)
    check("decided_sharp", pct(2, "decidedPct"), GATE_DECIDED_SHARP, pct(2, "decidedPct") >= GATE_DECIDED_SHARP)
    for type_id in (0, 1, 3, 6):
        check(
            f"decided_type{type_id}",
            pct(type_id, "decidedPct"),
            GATE_DECIDED_DEFAULT,
            pct(type_id, "decidedPct") >= GATE_DECIDED_DEFAULT,
        )
    check(
        "overall_decisive_rows",
        overall_decisive.get("ratio"),
        GATE_DECISIVE_ROWS,
        float(overall_decisive.get("ratio", 0.0)) >= GATE_DECISIVE_ROWS,
        detail=f"cluster-bootstrap CI [{overall_decisive.get('lo')}, {overall_decisive.get('hi')}]",
    )
    for type_id in range(7):
        cap_limit = GATE_CAP_TIGHT if type_id in GATE_CAP_TIGHT_TYPES else GATE_CAP_DEFAULT
        check(f"cap_type{type_id}", pct(type_id, "capPct"), cap_limit, pct(type_id, "capPct") <= cap_limit)
        check(
            f"repetition30_type{type_id}",
            pct(type_id, "repetitionBefore30Pct"),
            GATE_REPETITION_BEFORE_30,
            pct(type_id, "repetitionBefore30Pct") <= GATE_REPETITION_BEFORE_30,
        )
    for type_id in (4, 5):
        median = per_type.get(str(type_id), {}).get("medianMatingPlies")
        check(
            f"median_mating_plies_type{type_id}",
            median,
            GATE_MEDIAN_MATING_PLIES,
            median is not None and float(median) <= GATE_MEDIAN_MATING_PLIES,
        )
    return {"pass": all(g["pass"] for g in gates), "gates": gates}


def cost_projection(
    per_type: dict[str, Any], measured_games_per_hour_at_visits: float, probe_visits: int, config: Any
) -> dict[str, Any]:
    """§10.4-style projection from probe measurements (linear in visits)."""
    target_steps = int(getattr(config, "target_global_steps", 0) or 0)
    train = config.train
    if target_steps <= 0 or measured_games_per_hour_at_visits <= 0:
        return {"note": "no target_global_steps in config or no measurement; skipped"}
    rl_share = 1.0 - float(getattr(train, "quota_sl_general", 0.14)) - float(getattr(train, "quota_sl_targeted", 0.06))
    unique_rl = target_steps * int(train.batch_size) * int(train.gradient_accumulation_steps) * rl_share / float(train.replay_ratio)
    shares = {int(k): float(v) for k, v in (getattr(train, "quota_rl", {}) or {}).items()}
    games_total = 0.0
    for type_id, share in shares.items():
        entry = per_type.get(str(type_id), {})
        avg_plies = float(entry.get("avgPlies", 0.0) or 0.0)
        row_share = share / rl_share if rl_share > 0 else 0.0
        if avg_plies > 0 and row_share > 0:
            games_total += unique_rl * row_share / avg_plies
    campaign_visits = int(config.selfplay.visits)
    games_per_hour = measured_games_per_hour_at_visits * (probe_visits / max(1, campaign_visits))
    selfplay_hours = games_total / games_per_hour if games_per_hour > 0 else 0.0
    return {
        "targetGlobalSteps": target_steps,
        "uniqueRlPositions": round(unique_rl),
        "estimatedSelfplayGames": round(games_total),
        "assumedGamesPerHourAtCampaignVisits": round(games_per_hour, 2),
        "estimatedSelfplayHours": round(selfplay_hours, 2),
        "note": "self-play only; add gates/training per §10.4 formulas with measured trainer sec/step",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL v3 admission probe (§10.1)")
    parser.add_argument("--config", default=str(_REPO_ROOT / "configs" / "rl_v3_kaggle.yaml"))
    parser.add_argument("--set", action="append", default=[], dest="sets")
    parser.add_argument("--selfplay-bin", default="")
    parser.add_argument("--work-dir", default=str(_REPO_ROOT / "runs" / "rl_v3_probe"))
    parser.add_argument("--checkpoint", default="", help="checkpoint to probe (default: train.init_checkpoint)")
    parser.add_argument("--pools-dir", default="", help="override selfplay.starts_dir")
    parser.add_argument("--games-per-type", type=int, default=100)
    parser.add_argument("--visits", type=int, default=0, help="0 = config selfplay.visits")
    parser.add_argument("--workers", type=int, default=0, help="0 = config selfplay.workers")
    parser.add_argument("--generation", type=int, default=0)
    parser.add_argument("--report-out", default="")
    parser.add_argument("--strict", action="store_true", help="exit 2 when any §10.1 gate fails")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(message)s")
    overrides = _parse_overrides(args.sets)
    if args.checkpoint:
        overrides.setdefault("train.init_checkpoint", args.checkpoint)
        overrides.setdefault("eval.anchor_checkpoint", args.checkpoint)
    elif "train.init_checkpoint" in overrides:
        overrides.setdefault("eval.anchor_checkpoint", str(overrides["train.init_checkpoint"]))
    config = load_config(args.config, overrides)
    sp = config.selfplay
    visits = int(args.visits or sp.visits)
    workers = int(args.workers or sp.workers)
    checkpoint = args.checkpoint or str(config.train.init_checkpoint or "").strip()
    if not checkpoint or not Path(checkpoint).is_file():
        raise SystemExit(f"probe checkpoint not found: {checkpoint!r} (set --checkpoint or train.init_checkpoint)")
    if str(config.eval.gates_mode) == "rl_v3" and not str(config.eval.anchor_checkpoint or "").strip():
        # The probe measures the warm-start checkpoint itself; in campaign
        # configs it is also the frozen anchor.
        config.eval.anchor_checkpoint = checkpoint
    starts_dir = args.pools_dir or str(sp.starts_dir or "")
    pool_manager = PoolManager(starts_dir) if starts_dir else None

    binary = args.selfplay_bin or _default_binary("chessgo-selfplay")
    work_dir = Path(args.work_dir)
    probe_root = work_dir / "probe"
    probe_root.mkdir(parents=True, exist_ok=True)
    seed_dir = work_dir / "probe_gen0"
    seed_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.inference_device)
    server = InferenceServer(
        host="127.0.0.1",
        port=0,
        device=device,
        amp=bool(config.inference_amp),
        max_forward_batch=config.max_forward_batch,
        coalesce_seconds=config.coalesce_ms / 1000.0,
        use_onnx_cpu=True,
    )
    mask = mask_for_checkpoint(checkpoint)
    server.register_checkpoint(0, checkpoint)
    if callable(getattr(server, "set_zero_planes", None)):
        server.set_zero_planes(0, mask)
    server.start()
    LOGGER.info("probe serving %s on 127.0.0.1:%d mask=%s visits=%d", checkpoint, server.port, mask, visits)

    per_type: dict[str, Any] = {}
    all_games: list[tuple[int, int]] = []
    probe_started = time.monotonic()
    try:
        for start_type in range(7):
            params = _type_params(config, start_type)
            type_dir = probe_root / f"type_{start_type}"
            type_dir.mkdir(parents=True, exist_ok=True)
            base_games, remainder = divmod(int(args.games_per_type), workers)
            specs: list[SelfPlayWorkerSpec] = []
            for worker_id in range(workers):
                worker_games = base_games + (1 if worker_id < remainder else 0)
                if worker_games <= 0:
                    continue
                starts_file = ""
                if start_type > 0:
                    if pool_manager is None:
                        raise SystemExit("starts_dir required for start types > 0 (--pools-dir or selfplay.starts_dir)")
                    rng = np.random.default_rng(
                        (int(config.seed) ^ (start_type * 10_007) ^ worker_id) & 0xFFFFFFFF
                    )
                    materialized = pool_manager.materialize(
                        start_type,
                        worker_games,
                        type_dir / f"starts_w{worker_id}.jsonl",
                        rng,
                        explore_fraction=float(sp.explore_fraction),
                    )
                    starts_file = str(materialized)
                specs.append(
                    SelfPlayWorkerSpec(
                        binary=binary,
                        output_dir=type_dir,
                        host="127.0.0.1",
                        port=server.port,
                        model_id=0,
                        worker_id=worker_id,
                        generation=int(args.generation),
                        seed=_splitmix_worker_seed(config.seed, int(args.generation), worker_id, 0),
                        games=worker_games,
                        visits=visits,
                        batch_size=sp.batch_size,
                        temperature_plies=int(params["temperature_plies"]),
                        temperature=float(params["temperature"]),
                        c_puct=sp.c_puct,
                        dirichlet_alpha=sp.dirichlet_alpha,
                        dirichlet_epsilon=float(params["dirichlet_epsilon"]),
                        fpu_reduction=sp.fpu_reduction,
                        fpu_value=sp.fpu_value,
                        mate_discount=sp.mate_discount,
                        concurrent_games=sp.concurrent_games,
                        max_plies=sp.max_plies,
                        timeout_seconds=float(sp.timeout_seconds),
                        use_noise=bool(params["use_noise"]),
                        starts_file=starts_file,
                        start_type=start_type,
                        noise_plies=params["noise_plies"],
                        explore_temp_plies=8 if start_type >= 2 else -1,
                        explore_temperature=0.8,
                    )
                )
            type_started = time.monotonic()
            run_selfplay_workers(specs)
            entries = load_sidecar_entries(type_dir)
            stats = aggregate_type(entries)
            stats["seconds"] = round(time.monotonic() - type_started, 3)
            # Copy shards flat for optional gen-0 seeding.
            for entry in entries:
                src = type_dir / str(entry["file"])
                if src.is_file() and not (seed_dir / src.name).is_file():
                    shutil.copy2(src, seed_dir / src.name)
                sidecar = type_dir / (str(entry["file"]) + ".json")
                if sidecar.is_file() and not (seed_dir / sidecar.name).is_file():
                    shutil.copy2(sidecar, seed_dir / sidecar.name)
            all_games.extend(stats.pop("_per_game"))
            per_type[str(start_type)] = stats
            LOGGER.info(
                "probe type %d (%s): %d games mate=%.1f%% decided=%.1f%% cap=%.1f%% avg=%.1f plies",
                start_type,
                START_TYPE_NAMES[start_type],
                stats["games"],
                100 * stats["matePct"],
                100 * stats["decidedPct"],
                100 * stats["capPct"],
                stats["avgPlies"],
            )
    finally:
        server.stop()

    probe_seconds = time.monotonic() - probe_started
    overall = cluster_bootstrap_ratio(all_games, seed=int(config.seed), n_resamples=2000) if all_games else {
        "ratio": 0.0,
        "lo": 0.0,
        "hi": 0.0,
        "n_clusters": 0.0,
    }
    gates = evaluate_probe_gates(per_type, overall)
    total_games = sum(int(s["games"]) for s in per_type.values())
    total_positions = sum(int(s["positions"]) for s in per_type.values())
    games_per_hour = (total_games * 3600.0 / probe_seconds) if probe_seconds > 0 else 0.0
    report = {
        "format": "chessgo-rl-probe-v1",
        "checkpoint": checkpoint,
        "mask": list(mask),
        "visits": visits,
        "gamesPerType": int(args.games_per_type),
        "generation": int(args.generation),
        "perType": per_type,
        "overallDecisiveRows": overall,
        "gates": gates,
        "pass": bool(gates["pass"]),
        "measured": {
            "seconds": round(probe_seconds, 3),
            "games": total_games,
            "positions": total_positions,
            "gamesPerHour": round(games_per_hour, 2),
            "positionsPerSecond": round(total_positions / probe_seconds, 2) if probe_seconds > 0 else 0.0,
        },
        "costProjection": cost_projection(per_type, games_per_hour, visits, config),
        "probeSeedDir": str(seed_dir),
    }
    report_out = Path(args.report_out) if args.report_out else work_dir / "probe_report.json"
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("probe %s: %d/%d gates passed; report=%s", "PASS" if report["pass"] else "FAIL", sum(g["pass"] for g in gates["gates"]), len(gates["gates"]), report_out)
    for gate in gates["gates"]:
        if not gate["pass"]:
            LOGGER.info("  gate miss: %s value=%s threshold=%s", gate["name"], gate["value"], gate["threshold"])
    if args.strict and not report["pass"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
