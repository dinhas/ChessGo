"""Lean RL self-play session runner (fresh implementation).

One generation is: generate self-play shards with ``chessgo-selfplay``
against the in-process inference server (model 0 = generation network,
model 2 = frozen champion) -> ingest them into the recency-mixture
``ReplayBuffer`` -> ``Trainer.train_steps`` for
``training_steps_for_generation`` steps -> save a candidate checkpoint ->
SPRT/CI gate against the champion via ``chessgo-match`` -> promote
(hot-swap model 0/2) or discard. Evaluation games never enter replay.

The trainer already implements the frozen value target
``t = (1-r)*onehot(z) + r*WDL(root_q)`` (``train.q_value_ratio``); this
module only generates and stores pi/z/root_q correctly (see
``chessgo-selfplay``) and orchestrates the loop. Speed comes from
parallelism and batching only (many self-play workers coalesced by the
inference server); visit budgets and model size are never traded away.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpoint_mask import mask_for_checkpoint
from .constants import INPUT_PLANES
from .inference_server import InferenceServer
from .match_runner import MatchSettings, MatchSide, paired_candidate_scores, promotion_decision, run_match
from .model import ModelConfig
from .replay import ReplayBuffer, read_replay_header
from .trainer import Trainer, TrainConfig, learning_rate, read_checkpoint_metadata, training_steps_for_generation

GENERATION_MODEL_ID = 0
CANDIDATE_MODEL_ID = 1
CHAMPION_MODEL_ID = 2
_GEN_COMPLETE_MARKER = "_complete.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_copy(src: str | Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copyfile(src, temporary)
        os.replace(temporary, dst)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}][rl] {message}", file=sys.stderr, flush=True)


def _summarize_step_metrics(metrics: list[dict[str, float]]) -> dict[str, Any]:
    if not metrics:
        return {}
    keys = (
        "total_loss",
        "policy_loss",
        "weighted_policy_loss",
        "value_loss",
        "weighted_value_loss",
        "policy_top1_accuracy",
        "value_accuracy",
        "policy_confidence",
        "policy_entropy",
        "policy_target_entropy",
        "policy_mass_outside_target",
        "grad_norm",
        "adjudicated_fraction",
        "history_plane_nonzero_fraction",
        "replay_generation_mean",
    )
    summary: dict[str, Any] = {}
    for key in keys:
        vals = [float(m[key]) for m in metrics if key in m]
        if vals:
            summary[key] = {
                "mean": sum(vals) / len(vals),
                "first": vals[0],
                "last": vals[-1],
                "min": min(vals),
                "max": max(vals),
            }
    summary["lr_first"] = float(metrics[0]["lr"])
    summary["lr_last"] = float(metrics[-1]["lr"])
    summary["amp_skipped_in_gen"] = int(sum(m.get("amp_skipped", 0.0) for m in metrics))
    return summary


def _load_or_init_training_log(
    log_path: Path,
    *,
    resume: bool,
    config: "RLSessionConfig",
    model_config: ModelConfig,
    train_cfg: TrainConfig,
    init_checkpoint: str,
    num_parameters: int,
    start_generation: int,
) -> dict[str, Any]:
    if resume and log_path.is_file():
        try:
            existing = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("generations"), list):
                existing.setdefault("runs", [])
                existing["status"] = "running"
                existing["updated_at"] = _utc_now_iso()
                existing["last_error"] = None
                existing["runs"].append(
                    {
                        "started_at": _utc_now_iso(),
                        "resume": True,
                        "start_generation": int(start_generation),
                        "requested_generations": int(config.generations),
                    }
                )
                return existing
        except (OSError, json.JSONDecodeError) as error:
            _log(f"warning: could not parse existing log {log_path} ({error}); starting fresh log")
    now = _utc_now_iso()
    return {
        "schema": "chessgo-rl-session-log-v1",
        "name": config.name,
        "status": "running",
        "started_at": now,
        "updated_at": now,
        "finished_at": None,
        "last_error": None,
        "work_dir": str(config.work_dir),
        "log_file": str(log_path),
        "init_checkpoint": init_checkpoint,
        "trainer_device": config.trainer_device,
        "inference_device": config.inference_device,
        "num_parameters": int(num_parameters),
        "config": {
            "name": config.name,
            "seed": int(config.seed),
            "init_checkpoint": init_checkpoint,
            "work_dir": config.work_dir,
            "trainer_device": config.trainer_device,
            "inference_device": config.inference_device,
            "inference_devices": config.generation_devices,
            "inference_amp": bool(config.inference_amp),
            "max_forward_batch": int(config.max_forward_batch),
            "coalesce_ms": float(config.coalesce_ms),
            "eval_cache_size": int(config.eval_cache_size),
            "use_compile": bool(config.use_compile),
            "channels_last": bool(config.channels_last),
            "generations": int(config.generations),
            "max_minutes": config.max_minutes,
            "max_replay_positions": config.max_replay_positions,
            "selfplay": dict(config.selfplay.__dict__),
            "gate": dict(config.gate.__dict__),
        },
        "model_config": model_config.to_dict(),
        "train_config": train_cfg.to_dict(),
        "runs": [
            {
                "started_at": now,
                "resume": bool(resume),
                "start_generation": int(start_generation),
                "requested_generations": int(config.generations),
            }
        ],
        "generations": [],
    }


def _save_training_log(log_path: Path, payload: dict[str, Any]) -> None:
    payload["updated_at"] = _utc_now_iso()
    _atomic_write_text(log_path, json.dumps(payload, indent=2, sort_keys=False))


def _clear_directory(directory: Path) -> None:
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


@dataclass
class SelfPlaySettings:
    workers: int = 4
    games_per_worker: int = 16
    visits: int = 256
    batch_size: int = 4
    temperature: float = 0.8
    temperature_decay: float = 0.93
    dirichlet_alpha: float = 0.2
    dirichlet_epsilon: float = 0.25
    c_puct: float = 1.5
    fpu_reduction: float = 0.15
    fpu_value: float = 0.0
    max_plies: int = 512
    shard_size: int = 10000
    starts_file: str = ""
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.workers <= 0 or self.games_per_worker <= 0 or self.visits <= 0 or self.batch_size <= 0:
            raise ValueError("selfplay workers/games_per_worker/visits/batch_size must be positive")
        if not 0.0 < float(self.temperature_decay) <= 1.0:
            raise ValueError("selfplay.temperature_decay must be in (0, 1]")

    @property
    def games(self) -> int:
        return int(self.workers) * int(self.games_per_worker)


@dataclass
class GateSettings:
    enabled: bool = True
    games: int = 100
    promote_min_games: int = 100
    visits: int = 256
    batch_size: int = 4
    max_plies: int = 512
    method: str = "sprt"
    promote_score: float = 0.55
    promote_alpha: float = 0.05
    promote_beta: float = 0.05
    opening_plies: int = 4
    timeout_seconds: float | None = 1800.0


@dataclass
class RLSessionConfig:
    name: str = "rl"
    seed: int = 20261219
    init_checkpoint: str = ""
    work_dir: str = "runs/rl_session"
    log_file: str = ""
    trainer_device: str = "cuda:0"
    inference_device: str = "cuda:1"
    # Optional extra inference devices for generation-phase parallelism
    # (e.g. ["cuda:0", "cuda:1"]): one inference server and one concurrent
    # self-play subprocess per device, with summaries/stats merged. Empty =
    # legacy single server on inference_device.
    inference_devices: list[str] = field(default_factory=list)
    inference_amp: bool = True
    max_forward_batch: int = 256
    coalesce_ms: float = 1.0
    eval_cache_size: int = 250000
    use_compile: bool = False
    channels_last: bool = True
    generations: int = 1
    max_minutes: float | None = None
    max_replay_positions: int | None = 4_000_000
    selfplay_binary: str = ""
    match_binary: str = ""
    # Model shape used only when there is no init checkpoint (fresh start);
    # with an init checkpoint the shape always comes from that checkpoint.
    model: dict[str, Any] = field(default_factory=dict)
    train: dict[str, Any] = field(default_factory=dict)
    selfplay: SelfPlaySettings = field(default_factory=SelfPlaySettings)
    gate: GateSettings = field(default_factory=GateSettings)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLSessionConfig":
        known = {
            key: value
            for key, value in data.items()
            if key in cls.__dataclass_fields__ and key not in ("selfplay", "gate")
        }
        selfplay_raw = data.get("selfplay")
        gate_raw = data.get("gate")
        if isinstance(selfplay_raw, SelfPlaySettings):
            selfplay = selfplay_raw
        else:
            selfplay = SelfPlaySettings(
                **{k: v for k, v in dict(selfplay_raw or {}).items() if k in SelfPlaySettings.__dataclass_fields__}
            )
        if isinstance(gate_raw, GateSettings):
            gate = gate_raw
        else:
            gate = GateSettings(
                **{k: v for k, v in dict(gate_raw or {}).items() if k in GateSettings.__dataclass_fields__}
            )
        config = cls(**known, selfplay=selfplay, gate=gate)
        return config

    @property
    def generation_devices(self) -> list[str]:
        devices = list(dict.fromkeys(str(d) for d in (self.inference_devices or []) if str(d)))
        return devices or [str(self.inference_device)]

    @property
    def train_config(self) -> TrainConfig:
        return TrainConfig.from_dict(dict(self.train or {}))

    def model_config_for(self, init_checkpoint: str = "") -> ModelConfig:
        """Model shape from the init checkpoint when present, else the YAML block."""
        train_init = ""
        if isinstance(self.train, dict):
            train_init = str(self.train.get("init_checkpoint") or "")
        source = init_checkpoint or self.init_checkpoint or train_init
        if source:
            metadata = read_checkpoint_metadata(source)
            model_config = ModelConfig.from_dict(metadata.get("model_config") or {})
            planes = int(metadata.get("input_planes") or model_config.input_planes)
            if int(model_config.input_planes) != planes:
                from dataclasses import replace

                model_config = replace(model_config, input_planes=planes)
            return model_config
        return ModelConfig.from_dict(dict(self.model or {}))


def find_binary(explicit: str, name: str) -> str:
    """Resolve a C++ binary: explicit path, else build/ or build/Release/."""
    if explicit:
        return explicit
    exe = f"{name}.exe" if sys.platform.startswith("win") else name
    for candidate in (Path("build") / exe, Path("build") / "Release" / exe):
        if candidate.is_file():
            return str(candidate)
    return exe


def _register(server: InferenceServer, model_id: int, checkpoint: str | Path) -> None:
    server.register_checkpoint(model_id, str(checkpoint))
    # Always set (even empty) so a reused model_id never keeps a stale mask.
    server.set_zero_planes(model_id, mask_for_checkpoint(checkpoint))


def _featureset_name(checkpoint: str | Path) -> tuple[str, int]:
    metadata = read_checkpoint_metadata(checkpoint)
    planes = int(metadata.get("input_planes") or INPUT_PLANES)
    name = str(metadata.get("featureset") or ("history56" if planes == 56 else "nohistory20"))
    return name, planes


def _split_workers(total: int, parts: int) -> list[int]:
    base, extra = divmod(int(total), max(1, int(parts)))
    return [base + (1 if i < extra else 0) for i in range(max(1, int(parts)))]


def _merge_generation_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if len(summaries) == 1:
        return summaries[0]
    merged: dict[str, Any] = dict(summaries[0])
    summed = (
        "games", "positions", "whiteWins", "blackWins", "draws", "adjudicated",
        "checkmates", "stalemates", "insufficientMaterial", "fiftyMoveRule",
        "threefoldRepetition", "workers",
    )
    for key in summed:
        merged[key] = sum(int(s.get(key, 0) or 0) for s in summaries)
    merged["elapsedMs"] = max(float(s.get("elapsedMs", 0) or 0) for s in summaries)
    merged["devices"] = len(summaries)
    return merged


def _combined_stats(servers: list[InferenceServer]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for srv in servers:
        for key, value in srv.stats().items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
            else:
                totals[key] = value
    return totals


def _run_selfplay_binary(
    binary: str,
    config: RLSessionConfig,
    generation: int,
    output_dir: Path,
    port: int,
    featureset: str,
    *,
    workers: int | None = None,
    seed_offset: int = 0,
) -> dict[str, Any]:
    sp = config.selfplay
    run_workers = int(workers) if workers else int(sp.workers)
    gen_seed = int(config.seed) + int(generation) * 1_000_003 + int(seed_offset)
    command = [
        binary,
        "--output-dir", str(output_dir),
        "--games", str(run_workers * int(sp.games_per_worker)),
        "--workers", str(run_workers),
        "--visits", str(sp.visits),
        "--batch", str(sp.batch_size),
        "--temperature", repr(float(sp.temperature)),
        "--temperature-decay", repr(float(sp.temperature_decay)),
        "--dirichlet-alpha", repr(float(sp.dirichlet_alpha)),
        "--dirichlet-epsilon", repr(float(sp.dirichlet_epsilon)),
        "--c-puct", repr(float(sp.c_puct)),
        "--fpu-reduction", repr(float(sp.fpu_reduction)),
        "--fpu-value", repr(float(sp.fpu_value)),
        "--max-plies", str(int(sp.max_plies)),
        "--seed", str(gen_seed),
        "--generation", str(int(generation)),
        "--shard-size", str(int(sp.shard_size)),
        "--evaluator", "neural",
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--model-id", str(GENERATION_MODEL_ID),
        "--featureset", featureset,
    ]
    if sp.starts_file:
        command.extend(["--starts-file", str(sp.starts_file)])
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=sp.timeout_seconds, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"chessgo-selfplay failed with exit code {completed.returncode}: "
            f"{(completed.stderr or completed.stdout).strip()[-2000:]}"
        )
    summary: dict[str, Any] | None = None
    for line in reversed(completed.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                summary = parsed
                break
    if summary is None:
        raise RuntimeError(f"chessgo-selfplay produced no JSON summary; stdout={completed.stdout!r}")
    return summary


def run_session(config: RLSessionConfig, *, resume: bool = False) -> list[dict[str, Any]]:
    """Run ``config.generations`` generations; returns per-generation reports."""
    work = Path(config.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    replay_root = work / "replay"
    reports_dir = work / "reports"
    replay_root.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    champion_path = work / "champion.pt"
    last_candidate_path = work / "last_candidate.pt"
    session_path = work / "session.json"
    log_path = Path(config.log_file) if config.log_file else (work / "training_log.json")

    train_cfg = config.train_config
    # The frozen reward target needs root_q blending in RL runs; the YAML
    # sets train.q_value_ratio=0.15 (kept outside optimizer-locked fields).
    # Top-level init_checkpoint wins; train.init_checkpoint (the field the
    # trainer config already carries) is honoured as a fallback so
    # `--set train.init_checkpoint=...` is not silently ignored.
    init_checkpoint = str(config.init_checkpoint or getattr(train_cfg, "init_checkpoint", "") or "")
    resuming = bool(resume and last_candidate_path.is_file())
    model_source = str(last_candidate_path) if (resuming and not init_checkpoint) else init_checkpoint
    model_config = config.model_config_for(model_source)
    trainer = Trainer(
        model_config,
        train_cfg,
        device=config.trainer_device,
        seed=int(config.seed),
        memory_format=str(train_cfg.memory_format),
    )

    start_generation = 0
    if resuming:
        loaded = trainer.load_checkpoint(last_candidate_path, strict_config=True)
        state = json.loads(session_path.read_text(encoding="utf-8")) if session_path.is_file() else {}
        # If the process crashed after saving last_candidate.pt for generation G
        # but before updating session.json, advance past G rather than training
        # the same generation twice on top of last_candidate.pt.
        start_generation = max(int(state.get("next_generation", 0)), int(loaded.get("generation", -1)) + 1)
        _log(
            f"resumed from {last_candidate_path} (loaded gen={loaded.get('generation')}, "
            f"global_step={trainer.global_step}, next_generation={start_generation})"
        )
    elif init_checkpoint:
        zero_planes: tuple[int, ...] = ()
        if bool(getattr(train_cfg, "history_unmask", False)) and int(model_config.input_planes) == INPUT_PLANES:
            zero_planes = (17, 18, 19)
        ws_info = trainer.load_weights_only(init_checkpoint, zero_input_planes=zero_planes)
        _log(
            f"warm-started weights from {init_checkpoint} "
            f"(source_gen={ws_info['source_generation']}, source_step={ws_info['source_global_step']}, "
            f"zeroed_stem_planes={ws_info['zeroed_input_planes']})"
        )
    elif not champion_path.is_file():
        trainer.save_checkpoint(champion_path, generation=0, extra={"kind": "rl-initial"})
        _log(f"saved fresh initial champion checkpoint to {champion_path}")

    if not champion_path.is_file():
        if not init_checkpoint:
            raise RuntimeError("no init checkpoint and no champion checkpoint to start from")
        _atomic_copy(init_checkpoint, champion_path)

    replay = ReplayBuffer(
        max_positions=config.max_replay_positions,
        recent_fraction=float(train_cfg.recent_fraction),
        recent_generations=int(train_cfg.recent_generations),
        mmap=True,
    )
    for gen_dir in sorted(p for p in replay_root.iterdir() if p.is_dir()):
        # Ignore incomplete/crashed generation directories so partial shards
        # never enter the replay buffer before self-play finishes cleanly.
        if (gen_dir / _GEN_COMPLETE_MARKER).is_file():
            replay.add_directory(gen_dir)
            for subdir in sorted(p for p in gen_dir.iterdir() if p.is_dir() and p.name.startswith("device")):
                replay.add_directory(subdir)

    generation_featureset, generation_planes = _featureset_name(champion_path)
    champion_mask = mask_for_checkpoint(champion_path)
    training_log = _load_or_init_training_log(
        log_path,
        resume=resuming,
        config=config,
        model_config=model_config,
        train_cfg=train_cfg,
        init_checkpoint=init_checkpoint,
        num_parameters=trainer.num_parameters,
        start_generation=start_generation,
    )
    _save_training_log(log_path, training_log)
    _log(
        f"session '{config.name}' starting: work_dir={work}, log_file={log_path}, "
        f"generations={config.generations} (from {start_generation}), "
        f"model={model_config.channels}ch x {model_config.blocks}b ({trainer.num_parameters:,} params), "
        f"featureset={generation_featureset} ({generation_planes}p, champion_mask={list(champion_mask)}), "
        f"trainer={config.trainer_device} (amp={trainer.use_amp}, fmt={trainer.memory_format}), "
        f"inference={config.inference_device} (amp={config.inference_amp}, max_batch={config.max_forward_batch}, "
        f"coalesce_ms={config.coalesce_ms}, cache={config.eval_cache_size}), "
        f"loaded_replay={replay.total_positions:,} pos"
    )

    devices = config.generation_devices
    servers = [
        InferenceServer(
            host="127.0.0.1",
            port=0,
            device=device,
            amp=bool(config.inference_amp),
            max_forward_batch=int(config.max_forward_batch),
            coalesce_seconds=float(config.coalesce_ms) / 1000.0,
            use_compile=bool(config.use_compile),
            channels_last=bool(config.channels_last),
            eval_cache_size=int(config.eval_cache_size),
        )
        for device in devices
    ]
    server = servers[0]  # primary server (gate / candidate registration)
    reports: list[dict[str, Any]] = []
    started = time.monotonic()
    final_status = "completed"
    try:
        for srv in servers:
            _register(srv, GENERATION_MODEL_ID, champion_path)
            _register(srv, CHAMPION_MODEL_ID, champion_path)
        for srv in servers:
            srv.start()
        selfplay_binary = find_binary(config.selfplay_binary, "chessgo-selfplay")
        match_binary = find_binary(config.match_binary, "chessgo-match")
        _log(
            "inference servers listening on "
            + ", ".join(f"{srv.device}@127.0.0.1:{srv.port}" for srv in servers)
            + f"; binaries: selfplay={selfplay_binary}, match={match_binary}"
        )

        for offset in range(int(config.generations)):
            generation = start_generation + offset
            gen_started = time.monotonic()
            if config.max_minutes is not None:
                elapsed_min = (time.monotonic() - started) / 60.0
                if elapsed_min >= float(config.max_minutes):
                    _log(
                        f"max_minutes ({config.max_minutes}) reached ({elapsed_min:.1f} min elapsed) "
                        f"before generation {generation}; stopping session"
                    )
                    final_status = "stopped_max_minutes"
                    break
            gen_dir = replay_root / f"gen_{generation:06d}"
            stats_before = _combined_stats(servers)
            wall_before = time.monotonic()
            complete_marker = gen_dir / _GEN_COMPLETE_MARKER
            existing_shards = sorted(gen_dir.rglob("*.cgr")) if gen_dir.is_dir() else []
            resumed_generation = complete_marker.is_file() and bool(existing_shards)
            if resumed_generation:
                generation_summary = {"resumed_existing_shards": True, "shards": len(existing_shards)}
                _log(f"gen {generation}: reusing {len(existing_shards)} completed shard(s) from {gen_dir}")
            else:
                if gen_dir.is_dir():
                    _log(f"gen {generation}: clearing incomplete directory {gen_dir}")
                    _clear_directory(gen_dir)
                gen_dir.mkdir(parents=True, exist_ok=True)
                sp = config.selfplay
                _log(
                    f"gen {generation}: self-play starting "
                    f"({sp.workers} workers x {sp.games_per_worker} games = {sp.games} games @ "
                    f"{sp.visits} visits, batch={sp.batch_size}, temp={sp.temperature}, "
                    f"decay={sp.temperature_decay}, dirichlet={sp.dirichlet_alpha}/{sp.dirichlet_epsilon}, "
                    f"max_plies={sp.max_plies})"
                )
                if len(servers) == 1:
                    generation_summary = _run_selfplay_binary(
                        selfplay_binary, config, generation, gen_dir, server.port, generation_featureset
                    )
                else:
                    # One concurrent self-play subprocess per inference device,
                    # each with its own shard subdirectory and seed offset.
                    from concurrent.futures import ThreadPoolExecutor

                    splits = [w for w in _split_workers(sp.workers, len(servers)) if w > 0]
                    tasks: list[tuple[Path, int, int, int]] = []
                    for index, (srv, run_workers) in enumerate(zip(servers, splits)):
                        subdir = gen_dir / f"device{index}"
                        subdir.mkdir(parents=True, exist_ok=True)
                        tasks.append((subdir, srv.port, run_workers, index * 999_983))
                    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                        futures = [
                            pool.submit(
                                _run_selfplay_binary,
                                selfplay_binary,
                                config,
                                generation,
                                subdir,
                                port,
                                generation_featureset,
                                workers=run_workers,
                                seed_offset=seed_offset,
                            )
                            for subdir, port, run_workers, seed_offset in tasks
                        ]
                        generation_summary = _merge_generation_summaries([f.result() for f in futures])
            generation_seconds = max(time.monotonic() - wall_before, 1e-9)
            stats_after = _combined_stats(servers)
            positions_evaluated = int(stats_after["positions"]) - int(stats_before["positions"])
            cache_hits_delta = int(stats_after["cache_hits"]) - int(stats_before["cache_hits"])
            batches_delta = int(stats_after["batches"]) - int(stats_before["batches"])
            server_positions_per_second = positions_evaluated / generation_seconds
            mean_gen_batch = positions_evaluated / batches_delta if batches_delta > 0 else 0.0
            total_lookups = positions_evaluated + cache_hits_delta
            cache_hit_rate = cache_hits_delta / total_lookups if total_lookups > 0 else 0.0

            # Verify newly generated shards (header/record CRCs and legal sets)
            # before marking the generation complete.
            ingest_started = time.monotonic()
            shard_dirs = (
                [gen_dir]
                if len(servers) == 1
                else [gen_dir / f"device{index}" for index in range(len(servers))]
            )
            for shard_dir in shard_dirs:
                if shard_dir.is_dir():
                    replay.add_directory(shard_dir, verify_records=not resumed_generation)
            # Size this generation's training from its own shard headers so
            # resumed generations (already inside the buffer) count correctly.
            gen_shards = sorted(gen_dir.rglob("*.cgr"))
            new_positions = sum(read_replay_header(p).record_count for p in gen_shards)
            if new_positions <= 0:
                raise RuntimeError(f"generation {generation} produced no new positions in {gen_dir}")
            if not resumed_generation:
                _atomic_write_text(
                    complete_marker,
                    json.dumps(
                        {
                            "generation": generation,
                            "shards": len(gen_shards),
                            "positions": int(new_positions),
                            "summary": generation_summary,
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                )
            ingest_seconds = max(time.monotonic() - ingest_started, 0.0)
            replay_stats = replay.stats()
            _log(
                f"gen {generation}: self-play done in {generation_seconds:.1f}s "
                f"(verify/ingest {ingest_seconds:.2f}s) — +{new_positions:,} pos "
                f"(W={generation_summary.get('whiteWins', '?')} "
                f"B={generation_summary.get('blackWins', '?')} "
                f"D={generation_summary.get('draws', '?')} "
                f"adj={generation_summary.get('adjudicated', '?')} "
                f"mate={generation_summary.get('checkmates', '?')}), "
                f"server {positions_evaluated:,} fwd ({server_positions_per_second:.0f} pos/s, "
                f"mean_batch={mean_gen_batch:.1f}, cache_hit={cache_hit_rate * 100:.1f}%), "
                f"replay={replay_stats['positions']:,} pos (root_q={replay_stats['rootQPositions']:,}, "
                f"adj={replay_stats['adjudicatedFraction'] * 100:.1f}%)"
            )

            steps = training_steps_for_generation(new_positions, train_cfg)
            train_started = time.monotonic()
            _log(
                f"gen {generation}: training {steps} step(s) "
                f"(batch={train_cfg.batch_size}x{train_cfg.gradient_accumulation_steps}, "
                f"lr={trainer.current_lr():.3e}, replay_ratio={train_cfg.replay_ratio}, "
                f"q_value_ratio={train_cfg.q_value_ratio})"
            )
            metrics: list[dict[str, float]] = []
            if steps > 25:
                remaining_steps = steps
                while remaining_steps > 0:
                    chunk = min(25, remaining_steps)
                    chunk_metrics = trainer.train_steps(replay, chunk)
                    metrics.extend(chunk_metrics)
                    if len(chunk_metrics) < chunk:
                        _log(
                            f"gen {generation}: train stopped early at {len(metrics)}/{steps} steps "
                            f"(amp_skipped_steps={trainer.amp_skipped_steps})"
                        )
                        break
                    remaining_steps -= len(chunk_metrics)
                    last_m = chunk_metrics[-1]
                    _log(
                        f"gen {generation}: train {len(metrics)}/{steps} "
                        f"(step={trainer.global_step}, lr={last_m['lr']:.3e}, "
                        f"loss={last_m['total_loss']:.4f} [p={last_m['policy_loss']:.4f} v={last_m['value_loss']:.4f}], "
                        f"acc=[p@1={last_m['policy_top1_accuracy']:.3f} v={last_m['value_accuracy']:.3f}], "
                        f"grad={last_m['grad_norm']:.3f})"
                    )
            else:
                metrics = trainer.train_steps(replay, steps)
            train_seconds = max(time.monotonic() - train_started, 1e-9)
            step_summary = _summarize_step_metrics(metrics)
            if metrics:
                last_m = metrics[-1]
                _log(
                    f"gen {generation}: train done in {train_seconds:.1f}s "
                    f"({len(metrics)} steps, {len(metrics) / train_seconds:.2f} steps/s) — "
                    f"global_step={trainer.global_step}, "
                    f"mean_loss={step_summary['total_loss']['mean']:.4f} "
                    f"(p={step_summary['policy_loss']['mean']:.4f}, v={step_summary['value_loss']['mean']:.4f}), "
                    f"last_acc=[p@1={last_m['policy_top1_accuracy']:.3f}, v={last_m['value_accuracy']:.3f}], "
                    f"ent=[p={last_m.get('policy_entropy', 0.0):.3f}, tgt={last_m.get('policy_target_entropy', 0.0):.3f}], "
                    f"hist_nz={last_m.get('history_plane_nonzero_fraction', 0.0):.3f}, "
                    f"amp_skip_gen={step_summary['amp_skipped_in_gen']}"
                )
            else:
                _log(f"gen {generation}: train produced 0 successful steps in {train_seconds:.1f}s")

            candidate_path = work / f"gen_{generation:06d}_step_{trainer.global_step:06d}.pt"
            trainer.save_checkpoint(
                candidate_path,
                generation=generation,
                extra={
                    "kind": "rl",
                    "session": config.name,
                    "generation_summary": generation_summary,
                    "new_positions": int(new_positions),
                    "train_steps": int(len(metrics)),
                },
            )
            _atomic_copy(candidate_path, last_candidate_path)
            _log(f"gen {generation}: saved candidate {candidate_path.name}")

            gate_report: dict[str, Any] | None = None
            promoted = False
            gate_seconds = 0.0
            if config.gate.enabled:
                gate_started = time.monotonic()
                gate = config.gate
                _log(
                    f"gen {generation}: gate starting "
                    f"({gate.games} games @ {gate.visits} visits, method={gate.method}, "
                    f"promote_score={gate.promote_score}, min_games={gate.promote_min_games})"
                )
                _register(server, CANDIDATE_MODEL_ID, candidate_path)
                try:
                    _, candidate_planes = _featureset_name(candidate_path)
                    details_path = reports_dir / f"gen_{generation:06d}_gate_details.jsonl"
                    summary = run_match(
                        match_binary,
                        MatchSide(
                            kind="neural", host="127.0.0.1", port=server.port,
                            model_id=CANDIDATE_MODEL_ID, featureset=candidate_planes,
                        ),
                        MatchSide(
                            kind="neural", host="127.0.0.1", port=server.port,
                            model_id=CHAMPION_MODEL_ID, featureset=generation_planes,
                        ),
                        MatchSettings(
                            games=int(gate.games),
                            visits=int(gate.visits),
                            batch_size=int(gate.batch_size),
                            max_plies=int(gate.max_plies),
                            opening_plies=int(gate.opening_plies),
                            seed=int(config.seed) + generation,
                            details_out=details_path,
                            timeout_seconds=gate.timeout_seconds,
                        ),
                    )
                    decision = promotion_decision(
                        int(summary["wins"]), int(summary["draws"]), int(summary["losses"]),
                        method=gate.method,
                        promote_score=float(gate.promote_score),
                        promote_min_games=int(gate.promote_min_games),
                        promote_alpha=float(gate.promote_alpha),
                        promote_beta=float(gate.promote_beta),
                        paired_scores=paired_candidate_scores(summary.get("details")),
                    )
                    promoted = bool(decision["promoted"])
                    gate_seconds = max(time.monotonic() - gate_started, 0.0)
                    gate_report = {
                        "wins": int(summary["wins"]),
                        "draws": int(summary["draws"]),
                        "losses": int(summary["losses"]),
                        "score": float(summary.get("score", 0.0)),
                        "score_ci95": summary.get("score_ci95"),
                        "elo_diff": summary.get("elo_diff"),
                        "elapsed_seconds": round(gate_seconds, 3),
                        "decision": decision,
                    }
                    extra_stat = (
                        f"llr={decision['llr']:.3f} [{decision['sprtLower']:.2f}, {decision['sprtUpper']:.2f}]"
                        if "llr" in decision
                        else f"ci95={decision.get('ci95Used')}"
                    )
                    _log(
                        f"gen {generation}: gate done in {gate_seconds:.1f}s — "
                        f"W/D/L={gate_report['wins']}/{gate_report['draws']}/{gate_report['losses']} "
                        f"(score={gate_report['score']:.3f}, {extra_stat}), "
                        f"decision={decision['decision']}, promoted={promoted}"
                    )
                    if promoted:
                        _atomic_copy(candidate_path, champion_path)
                        generation_featureset, generation_planes = _featureset_name(candidate_path)
                        for srv in servers:
                            _register(srv, GENERATION_MODEL_ID, candidate_path)
                            _register(srv, CHAMPION_MODEL_ID, candidate_path)
                        _log(f"gen {generation}: PROMOTED {candidate_path.name} -> {champion_path.name}")
                finally:
                    server.remove_model(CANDIDATE_MODEL_ID)
            else:
                _log(f"gen {generation}: gate disabled")

            gen_total_seconds = max(time.monotonic() - gen_started, 0.0)
            session_elapsed_minutes = (time.monotonic() - started) / 60.0
            mean_loss = (
                {"total_loss": sum(m["total_loss"] for m in metrics) / len(metrics)} if metrics else {}
            )
            report = {
                "generation": generation,
                "timestamp": _utc_now_iso(),
                "candidate": str(candidate_path),
                "global_step": int(trainer.global_step),
                "amp_skipped_steps_total": int(trainer.amp_skipped_steps),
                "lr": learning_rate(int(trainer.global_step), train_cfg),
                "new_positions": int(new_positions),
                "train_steps": int(len(metrics)),
                "mean_total_loss": float(mean_loss["total_loss"]) if mean_loss else None,
                "step_summary": step_summary,
                "timings": {
                    "selfplay_seconds": round(generation_seconds, 3),
                    "ingest_seconds": round(ingest_seconds, 3),
                    "train_seconds": round(train_seconds, 3),
                    "gate_seconds": round(gate_seconds, 3),
                    "total_seconds": round(gen_total_seconds, 3),
                    "session_elapsed_minutes": round(session_elapsed_minutes, 3),
                },
                "generation_summary": generation_summary,
                "server_positions": positions_evaluated,
                "server_cache_hits": cache_hits_delta,
                "server_cache_hit_rate": round(cache_hit_rate, 6),
                "server_positions_per_second": float(server_positions_per_second),
                "server_mean_batch_positions": float(mean_gen_batch),
                "server_failures_total": int(stats_after["failures"]),
                "gate": gate_report,
                "promoted": promoted,
                "replay": replay_stats,
            }
            reports.append(report)
            _atomic_write_text(
                reports_dir / f"gen_{generation:06d}.json",
                json.dumps(report, indent=2, sort_keys=True),
            )
            log_entry = dict(report)
            log_entry["steps"] = metrics
            training_log["generations"].append(log_entry)
            _save_training_log(log_path, training_log)
            _atomic_write_text(
                session_path,
                json.dumps(
                    {
                        "next_generation": generation + 1,
                        "global_step": int(trainer.global_step),
                        "champion": str(champion_path),
                        "last_candidate": str(last_candidate_path),
                        "log_file": str(log_path),
                    },
                    indent=2,
                ),
            )
            _log(
                f"gen {generation}: COMPLETE in {gen_total_seconds:.1f}s "
                f"(session {session_elapsed_minutes:.1f} min, "
                f"promoted={promoted}, saved {log_path.name})"
            )
    except BaseException as error:
        final_status = "failed"
        training_log["status"] = final_status
        training_log["last_error"] = f"{type(error).__name__}: {error}"
        training_log["finished_at"] = _utc_now_iso()
        _save_training_log(log_path, training_log)
        _log(f"FAILED: {training_log['last_error']} (log saved to {log_path})")
        raise
    else:
        training_log["status"] = final_status
        training_log["finished_at"] = _utc_now_iso()
        _save_training_log(log_path, training_log)
        _log(
            f"session finished (status={final_status}, "
            f"generations_completed={len(reports)}, "
            f"elapsed={(time.monotonic() - started) / 60.0:.2f} min, log={log_path})"
        )
    finally:
        for srv in servers:
            srv.stop()
    return reports
