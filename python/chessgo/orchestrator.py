"""Stateless session orchestrator: restore -> self-play -> train -> eval -> publish.

One generation is:

1. C++ self-play workers (model ``MODEL_LATEST``) request batched evaluations
   from the Python inference server and write replay shards + sidecars.
2. New shards are verified and added to the in-memory replay window.
3. The trainer runs optimizer steps, saves a checkpoint, and the inference
   server swaps to the new weights.
4. Periodically (within the time budget) a match block evaluates the candidate
   against random and the current champion; a candidate that clearly outscores
   the champion is promoted.
5. The checkpoint, new shards, metrics log and a new manifest are published.
   All state lives in the ``StateStore`` (local directory or private HF repo);
   nothing depends on a Kaggle session surviving.

The time guard stops launching work at ``max_minutes * 60 -
finalize_reserve_seconds`` so the final publish and restore-verification always
complete before the hard session cap.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
import shutil
import subprocess
import tarfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import torch

from .config import SessionConfig, config_hash
from .constants import INPUT_PLANES, START_TYPE_BY_NAME, START_TYPE_NAMES
from .inference_server import InferenceServer
from .match_runner import MatchSettings, MatchSide, paired_candidate_scores, promotion_decision, run_match
from .model import ModelConfig
from .quota_sampler import QuotaReplaySampler
from .replay import ReplayBuffer, load_sidecar_entries, read_replay_header
from .rl_pools import PoolManager
from .selfplay_bridge import SelfPlayWorkerSpec, make_worker_specs, run_selfplay_workers
from .state import (
    CHECKPOINT_PREFIX,
    EVAL_PREFIX,
    REPLAY_PREFIX,
    RUNS_PREFIX,
    STATE_FORMAT,
    StateStore,
    publish_manifest,
    utc_now_iso,
    write_json_atomic,
)
from .trainer import (
    CODE_VERSION,
    Trainer,
    load_model_from_checkpoint,
    make_rng,
    read_checkpoint_metadata,
    resolve_device,
    seed_everything,
    training_steps_for_generation,
)

LOGGER = logging.getLogger("chessgo.orchestrator")

MODEL_LATEST = 0
MODEL_ANCHOR = 1
MODEL_CHAMPION = 2

REPORT_FORMAT = "chessgo-session-report-v1"

# Minimum remaining soft-deadline time before launching a self-play/eval
# phase. Below this, phases are skipped gracefully instead of timing out
# mid-flight and losing the session's final publish.
MIN_PHASE_SECONDS = 5.0


@dataclass
class Binaries:
    selfplay: str
    match: str


def _splitmix_worker_seed(base_seed: int, generation: int, worker_id: int, session_salt: int) -> int:
    """Same mixing as selfplay_bridge.make_worker_specs (kept in sync)."""
    mask = 0xFFFFFFFFFFFFFFFF
    mixed = (
        int(base_seed)
        + int(generation) * 0x9E3779B97F4A7C15
        + int(worker_id) * 0xD1B54A32D192ED03
        + int(session_salt) * 0x94D049BB133111EB
    ) & mask
    mixed = (mixed + 0x9E3779B97F4A7C15) & mask
    z = mixed
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def _make_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def _query_gpu_utilization(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    index = 0 if device.index is None else int(device.index)
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            completed = subprocess.run(
                [
                    executable,
                    "--query-gpu=index,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if completed.returncode == 0:
                for line in completed.stdout.splitlines():
                    parts = [part.strip() for part in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == index:
                        try:
                            return float(parts[1])
                        except ValueError:
                            pass
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        utilization = getattr(torch.cuda, "utilization", None)
        if callable(utilization):
            return float(utilization(device))
    except Exception:  # pragma: no cover - depends on optional pynvml
        pass
    return None


class _GpuSampler:
    def __init__(self, device: torch.device, interval_seconds: float = 5.0) -> None:
        self.device = device
        self.interval = max(0.5, float(interval_seconds))
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.device.type != "cuda":
            return
        self._thread = threading.Thread(target=self._loop, name="chessgo-gpu-sampler", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            value = _query_gpu_utilization(self.device)
            if value is not None:
                self.samples.append(value)
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"samples": 0, "meanPercent": None, "maxPercent": None}
        return {
            "samples": len(self.samples),
            "meanPercent": round(sum(self.samples) / len(self.samples), 2),
            "maxPercent": round(max(self.samples), 2),
        }


def _server_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    delta = {
        key: float(after.get(key, 0)) - float(before.get(key, 0))
        for key in ("requests", "positions", "batches", "inference_seconds", "failures")
    }
    positions = delta["positions"]
    batches = delta["batches"]
    seconds = delta["inference_seconds"]
    return {
        "requests": int(round(delta["requests"])),
        "positions": int(round(positions)),
        "batches": int(round(batches)),
        "inferenceSeconds": round(seconds, 4),
        "failures": int(round(delta["failures"])),
        "positionsPerSecond": round(positions / seconds, 2) if seconds > 0 else 0.0,
        "meanBatchPositions": round(positions / batches, 2) if batches > 0 else 0.0,
        "maxBatchPositions": int(after.get("max_batch_positions", 0)) if batches > 0 else 0,
    }


def _aggregate_train_metrics(
    metrics: list[dict[str, float]],
    elapsed_seconds: float,
    batch_size: int,
    trainer: Trainer,
    new_positions: int = 0,
) -> dict[str, Any]:
    # train_steps returns successful-step metrics only; anything carrying
    # optimizer_stepped=0 (direct train_step callers) is excluded here too.
    successful = [item for item in metrics if float(item.get("optimizer_stepped", 1.0)) > 0]
    steps = len(successful)
    samples = steps * int(batch_size) * max(1, int(getattr(trainer.train_config, "gradient_accumulation_steps", 1)))
    new_positions = max(0, int(new_positions))
    result: dict[str, Any] = {
        "steps": steps,
        "successfulSteps": steps,
        "ampSkippedSteps": int(
            sum(1 for item in metrics if not float(item.get("optimizer_stepped", 1.0)) > 0)
        ),
        "optimizer": str(getattr(trainer.train_config, "optimizer", "sgd")),
        "gradientAccumulationSteps": int(getattr(trainer.train_config, "gradient_accumulation_steps", 1)),
        "samples": samples,
        "newPositions": new_positions,
        "presentationsPerNewPosition": round(samples / new_positions, 4) if new_positions > 0 else 0.0,
        "batchSize": int(batch_size),
        "elapsedSeconds": round(elapsed_seconds, 4),
        "samplesPerSecond": round(samples / elapsed_seconds, 2) if elapsed_seconds > 0 else 0.0,
        "globalStep": int(trainer.global_step),
    }
    if not successful:
        return result
    mean_keys = [
        "total_loss",
        "policy_loss",
        "weighted_policy_loss",
        "value_loss",
        "weighted_value_loss",
        "value_accuracy",
        "policy_top1_accuracy",
        "policy_confidence",
        "policy_entropy",
        "policy_target_entropy",
        "policy_mass_outside_target",
        "grad_norm",
        "adjudicated_fraction",
        "sl_fraction",
        "history_plane_nonzero_fraction",
        "replay_generation_mean",
        "replay_generation_min",
        "replay_generation_max",
    ]
    for key in mean_keys:
        values = [float(item[key]) for item in successful if key in item and math.isfinite(float(item[key]))]
        if values:
            result[key] = round(sum(values) / len(values), 6)
    result["policy_weight"] = float(trainer.train_config.policy_weight)
    result["value_weight"] = float(trainer.train_config.value_weight)
    result["adjudicated_value_weight"] = float(trainer.train_config.adjudicated_value_weight)
    result["lr"] = round(float(successful[-1]["lr"]), 8)
    return result


class SessionRunner:
    def __init__(
        self,
        config: SessionConfig,
        binaries: Binaries,
        store: StateStore,
        work_dir: str | Path,
        *,
        report_path: str | Path | None = None,
        logger: logging.Logger | None = None,
        gpu_sample_interval_seconds: float = 5.0,
    ) -> None:
        self.config = config
        self.binaries = Binaries(selfplay=str(binaries.selfplay), match=str(binaries.match))
        self.store = store
        self.work_dir = Path(work_dir)
        self.report_path = Path(report_path) if report_path is not None else None
        self.logger = logger or LOGGER
        self.gpu_sample_interval_seconds = gpu_sample_interval_seconds
        self.config_hash = config_hash(config)
        self.trainer_device = resolve_device(config.trainer_device)
        self.inference_device = resolve_device(config.inference_device)
        aux_raw = str(getattr(config, "inference_device_aux", "") or "").strip()
        self.inference_device_aux = resolve_device(aux_raw) if aux_raw else None

        for subdir in ("checkpoints", "replay", "replay_bundles", "selfplay", "eval", "runs", "verify"):
            (self.work_dir / subdir).mkdir(parents=True, exist_ok=True)

        self.run_id = _make_run_id()
        self.session_number = 1
        self.generation = 0
        self._restored_generation: int | None = None
        self.trainer: Trainer | None = None
        self.replay: ReplayBuffer | None = None
        self.server: InferenceServer | None = None
        self.server_aux: InferenceServer | None = None
        self.gpu_sampler: _GpuSampler | None = None

        self.latest_checkpoint_local: Path | None = None
        self.latest_checkpoint_remote: str | None = None
        self.latest_checkpoint_generation = 0
        self.latest_checkpoint_global_step = 0
        self.champion: dict[str, Any] | None = None

        self.shard_meta: dict[Path, dict[str, Any]] = {}
        self._uploaded: set[tuple[str, str]] = set()
        self._pending_uploads: list[tuple[Path, str]] = []
        self.run_log_path = self.work_dir / "runs" / f"{self.run_id}.jsonl"

        # RL v3 campaign state (docs/rl-v3-design.md §6/§8). ``sampler`` is
        # only built in campaign mode (pool_epoch >= 1); legacy sessions keep
        # training straight from the ReplayBuffer.
        self.sampler: QuotaReplaySampler | None = None
        self.pool_manager: PoolManager | None = None
        self._campaign = False
        self._sl_seed_id: str | None = None
        self._pending_probe_positions = 0
        self._last_look_step = 0
        self._anchor_local: Path | None = None

        self.generation_history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []
        self.publish_history: list[dict[str, Any]] = []
        self._last_eval_generation: int | None = None
        # Last eval attempt outcome per generation: "completed" | "skipped" |
        # "failed" | "partial". _last_eval_generation is only set on a fully
        # completed attempt so finalize can retry skipped/failed evals.
        self._eval_status: dict[int, str] = {}
        self._last_eval_status: str | None = None
        self.final_evals: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.verified_restore = False
        self.last_publish_time: float | None = None
        self._last_published_generation: int | None = None
        self._soft_deadline = 0.0
        self._start_time = 0.0
        self.started_at = ""

    # ------------------------------------------------------------------ helpers
    def _make_replay_buffer(self) -> ReplayBuffer:
        tr = self.config.train
        return ReplayBuffer(
            max_positions=self.config.state.max_replay_positions,
            recent_fraction=tr.recent_fraction,
            recent_generations=tr.recent_generations,
        )

    def _make_sampler(self) -> QuotaReplaySampler:
        tr = self.config.train
        rl_fractions = {int(k): float(v) for k, v in (getattr(tr, "quota_rl", {}) or {}).items()}
        return QuotaReplaySampler(
            sl_general_fraction=float(getattr(tr, "quota_sl_general", 0.14)),
            sl_targeted_fraction=float(getattr(tr, "quota_sl_targeted", 0.06)),
            rl_fractions=rl_fractions or None,
            recent_fraction=tr.recent_fraction,
            recent_generations=tr.recent_generations,
        )

    def _init_campaign_state(self, remote: dict[str, Any] | None = None) -> None:
        manifest_epoch = int((remote or {}).get("pool_epoch", 0) or 0)
        self._campaign = self.config.state.pool_epoch >= 1 or manifest_epoch >= 1
        if self._campaign:
            self.sampler = self._make_sampler()
        starts_dir = str(self.config.selfplay.starts_dir or "").strip()
        if starts_dir:
            cursors = (remote or {}).get("start_cursors") or {}
            self.pool_manager = PoolManager(starts_dir, cursors=cursors)
        if remote is not None:
            self._sl_seed_id = remote.get("sl_seed_id")
            self._last_look_step = int(remote.get("last_look_step", 0) or 0)

    def _sl_shard_files(self, seed_dir: str) -> list[Path]:
        root = Path(seed_dir)
        train_dir = root / "train"
        if train_dir.is_dir():
            return sorted(train_dir.glob("*.cgr"))
        return sorted(root.glob("*.cgr"))

    def _seed_sl_reservoir(self) -> None:
        """Fresh-init only (§6.1): copy SL reservoir shards into the work dir.

        Copies (never symlinks) whole ``train/`` shards per source in sorted
        order until the per-source position cap, with source-prefixed file
        names so general/targeted shards can never collide in bundles or
        restore. The ``val/`` split is never touched. Seeded positions never
        count toward step accounting (§6.5).
        """
        st = self.config.state
        if self.sampler is None:
            return
        import hashlib

        cap = int(st.sl_seed_max_positions)
        fingerprint: list[list[Any]] = []
        seeded_total = 0
        for source, seed_dir, prefix, subdir in (
            ("sl-general", str(st.sl_seed_dir or ""), "slg_", "sl_general"),
            ("sl-targeted", str(st.sl_targeted_dir or ""), "slt_", "sl_targeted"),
        ):
            if not seed_dir.strip():
                continue
            files = self._sl_shard_files(seed_dir)
            if not files:
                raise FileNotFoundError(f"no .cgr shards found under SL seed dir for {source}: {seed_dir}")
            dest_dir = self.work_dir / "replay" / subdir
            dest_dir.mkdir(parents=True, exist_ok=True)
            positions = 0
            for shard_path in files:
                info = read_replay_header(shard_path)
                fingerprint.append([source, shard_path.name, int(shard_path.stat().st_size), int(info.crc32)])
                if cap > 0 and positions >= cap:
                    continue
                dest = dest_dir / (prefix + shard_path.name)
                if not dest.is_file():
                    shutil.copy2(shard_path, dest)
                sidecar_src = shard_path.with_name(shard_path.name + ".json")
                sidecar_dest = dest.with_name(dest.name + ".json")
                if sidecar_src.is_file() and not sidecar_dest.is_file():
                    shutil.copy2(sidecar_src, sidecar_dest)
                self.sampler.add_shard(dest, source=source, pool_epoch=int(st.pool_epoch))
                self.shard_meta[dest.resolve()] = {
                    "path": f"{REPLAY_PREFIX}/{dest.name}",
                    "local": str(dest),
                    "sidecar": str(sidecar_dest) if sidecar_dest.is_file() else None,
                    "restored": False,
                    "records": int(info.record_count),
                    "crc32": int(info.crc32),
                    "generation": int(info.generation),
                    "worker_id": int(info.worker_id),
                    "game_id": int(info.game_id),
                    "seed": int(info.seed),
                    "result": None,
                    "reason": "sl_seed",
                    "adjudicated": False,
                    "plies": int(info.record_count),
                    "source": source,
                    "pool_epoch": int(st.pool_epoch),
                }
                positions += int(info.record_count)
                seeded_total += int(info.record_count)
            self.logger.info(
                "seeded SL reservoir %s from %s: %d positions (cap %d)%s",
                source,
                seed_dir,
                positions,
                cap,
                " [cap reached]" if cap > 0 and positions >= cap else "",
            )
        if fingerprint:
            canonical = json.dumps(sorted(fingerprint), separators=(",", ":")).encode("utf-8")
            self._sl_seed_id = hashlib.sha256(canonical).hexdigest()
        self.logger.info("SL reservoir seeding complete: %d positions, seed_id=%s", seeded_total, self._sl_seed_id)

    def _seed_probe_shards(self) -> None:
        """Fresh-init only: register probe generation-0 shards (§6.5/§10.1).

        Positions are held in ``_pending_probe_positions`` and added to the
        first training generation's ``new_positions`` exactly once.
        """
        probe_dir = str(self.config.state.probe_seed_dir or "").strip()
        if not probe_dir:
            return
        files = sorted(Path(probe_dir).glob("*.cgr"))
        if not files:
            raise FileNotFoundError(f"no probe seed shards found under {probe_dir}")
        dest_dir = self.work_dir / "replay" / "probe0"
        dest_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for shard_path in files:
            dest = dest_dir / shard_path.name
            if not dest.is_file():
                shutil.copy2(shard_path, dest)
            sidecar_src = shard_path.with_name(shard_path.name + ".json")
            sidecar_dest = dest.with_name(dest.name + ".json")
            if sidecar_src.is_file() and not sidecar_dest.is_file():
                shutil.copy2(sidecar_src, sidecar_dest)
            info = self.replay.add_shard_file(dest, verify_records=True)
            if self.sampler is not None:
                self.sampler.add_shard(dest, source="rl", pool_epoch=int(self.config.state.pool_epoch))
            entry: dict[str, Any] = {}
            if sidecar_dest.is_file():
                try:
                    entry = json.loads(sidecar_dest.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    entry = {}
            self.shard_meta[dest.resolve()] = {
                "path": f"{REPLAY_PREFIX}/{dest.name}",
                "local": str(dest),
                "sidecar": str(sidecar_dest) if sidecar_dest.is_file() else None,
                "restored": False,
                "records": int(info.record_count),
                "crc32": int(info.crc32),
                "generation": int(info.generation),
                "worker_id": int(info.worker_id),
                "game_id": int(info.game_id),
                "seed": int(info.seed),
                "result": entry.get("result"),
                "reason": entry.get("reason"),
                "adjudicated": entry.get("adjudicated"),
                "plies": entry.get("plies", int(info.record_count)),
                "source": "rl",
                "pool_epoch": int(self.config.state.pool_epoch),
                "start_type": entry.get("startType"),
            }
            total += int(info.record_count)
        self._pending_probe_positions = total
        self.logger.info("seeded %d probe generation-0 positions from %s (counted in first generation)", total, probe_dir)

    def _ensure_uploaded(self, local_path: str | Path, remote_path: str) -> None:
        key = (str(local_path), str(remote_path))
        if key in self._uploaded:
            return
        self.store.upload(local_path, remote_path)
        self._uploaded.add(key)

    def _append_run_log(self, entry: dict[str, Any]) -> None:
        record = {"time": utc_now_iso(), **entry}
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.run_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _device_report(self) -> dict[str, Any]:
        cuda_available = torch.cuda.is_available()
        names: list[str] = []
        if cuda_available:
            for index in range(torch.cuda.device_count()):
                try:
                    names.append(torch.cuda.get_device_name(index))
                except Exception:  # pragma: no cover
                    names.append(f"cuda:{index}")
        return {
            "cudaAvailable": cuda_available,
            "cudaDeviceCount": len(names) if cuda_available else 0,
            "cudaDeviceNames": names,
            "trainer": str(self.trainer_device),
            "inference": str(self.inference_device),
            "inferenceAmp": bool(self.config.inference_amp and self.inference_device.type == "cuda"),
        }

    # ------------------------------------------------------------------ restore
    def _restore_or_initialise(self) -> None:
        remote = self.store.load_manifest()
        # Explicit local RNG for replay sampling (not the global NumPy RNG).
        local_rng = seed_everything(self.config.seed)
        if remote is None:
            self.session_number = 1
            self.generation = 0
            self._restored_generation = None
            self.trainer = Trainer(
                self.config.model,
                self.config.train,
                device=self.trainer_device,
                numpy_rng=local_rng,
            )
            init_extra: dict[str, Any] = {"run_id": self.run_id, "kind": "initial", "session": 1}
            init_ckpt = str(getattr(self.config.train, "init_checkpoint", "") or "").strip()
            if init_ckpt:
                # RL v3 (§4.3): history_unmask zeroes the never-trained
                # stem slices for planes 17-19 at warm-start so the RL
                # candidate learns them from real game history. Fresh init
                # only (resume strict-loads the checkpoint instead).
                zero_planes: tuple[int, ...] = ()
                if getattr(self.config.train, "history_unmask", False):
                    if int(self.config.model.input_planes) != 20:
                        raise ValueError(
                            "train.history_unmask requires a 20-plane model "
                            f"(configured input_planes={self.config.model.input_planes})"
                        )
                    zero_planes = (17, 18, 19)
                src_meta = self.trainer.load_weights_only(
                    init_ckpt, strict_model_config=True, zero_input_planes=zero_planes
                )
                init_extra.update(
                    {
                        "init_checkpoint": init_ckpt,
                        "source": init_ckpt,
                        "zeroed_input_planes": src_meta.get("zeroed_input_planes", []),
                        "init_source_global_step": int(src_meta["source_global_step"]),
                        "init_source_generation": int(src_meta["source_generation"]),
                        "init_source_kind": src_meta.get("extra", {}).get("kind"),
                    }
                )
                self.logger.info(
                    "warm-started fresh RL weights from %s (source_step=%d, optimizer/LR/step reset to 0; "
                    "zeroed_input_planes=%s)",
                    init_ckpt,
                    src_meta["source_global_step"],
                    src_meta.get("zeroed_input_planes", []),
                )
            elif getattr(self.config.train, "history_unmask", False):
                self.logger.warning(
                    "train.history_unmask=true but no train.init_checkpoint set: no stem zeroing applied"
                )
            self.replay = self._make_replay_buffer()
            self._init_campaign_state()
            self._seed_sl_reservoir()
            self._seed_probe_shards()
            local = self.work_dir / "checkpoints" / "gen_000000_init.pt"
            self.trainer.save_checkpoint(local, generation=0, extra=init_extra)
            self.latest_checkpoint_local = local
            self.latest_checkpoint_remote = f"{CHECKPOINT_PREFIX}/{local.name}"
            self.latest_checkpoint_generation = 0
            self.latest_checkpoint_global_step = 0
            self.champion = {
                "path": self.latest_checkpoint_remote,
                "local": str(local),
                "generation": 0,
                "global_step": 0,
                # Not uploaded yet when the init publish is deferred; the first
                # publish uploads it if it is still the champion.
                "restored": False,
            }
            self.logger.info(
                "fresh state: run=%s model=%s params=%d trainer_device=%s inference_device=%s",
                self.run_id,
                self.config.name,
                self.trainer.num_parameters,
                self.trainer_device,
                self.inference_device,
            )
            if not self.config.publish_only_at_end:
                self._publish("init")
            else:
                self.logger.info("publish_only_at_end=True: deferring initial upload until session end")
            return

        if remote.get("format") != STATE_FORMAT:
            raise ValueError(f"unsupported state manifest format: {remote.get('format')!r}")
        self.session_number = int(remote.get("session", 0)) + 1
        manifest_generation = int(remote.get("generation", 0))
        checkpoint_entry = remote.get("checkpoint")
        if not isinstance(checkpoint_entry, dict) or not checkpoint_entry.get("path"):
            raise ValueError("remote manifest has no checkpoint entry")
        # A generation that ran zero successful training steps publishes
        # replay/eval state without a new checkpoint, so manifest.generation
        # may legitimately lead checkpoint.generation. The checkpoint entry's
        # own generation is authoritative for the downloaded file.
        checkpoint_generation = int(checkpoint_entry.get("generation", manifest_generation))
        if checkpoint_generation > manifest_generation:
            raise RuntimeError(
                f"manifest generation {manifest_generation} precedes checkpoint generation "
                f"{checkpoint_generation}"
            )
        remote_checkpoint = str(checkpoint_entry["path"])
        local_checkpoint = self.work_dir / "checkpoints" / Path(remote_checkpoint).name
        self.store.download(remote_checkpoint, local_checkpoint)
        metadata = read_checkpoint_metadata(local_checkpoint)
        if ModelConfig.from_dict(metadata["model_config"]).to_dict() != self.config.model.to_dict():
            raise ValueError(
                "checkpoint model_config does not match the configured model: "
                f"saved={metadata['model_config']} configured={self.config.model.to_dict()}"
            )
        if int(metadata["generation"]) != checkpoint_generation:
            raise RuntimeError(
                f"manifest checkpoint generation {checkpoint_generation} != checkpoint generation "
                f"{metadata['generation']}"
            )
        if remote.get("config_hash") and remote.get("config_hash") != self.config_hash:
            # Not fatal: sampling/session fields may be retuned between
            # sessions. Model config and optimizer-relevant train config
            # are strictly checked by the checkpoint load below.
            self.logger.warning(
                "restored manifest config_hash differs from current config (saved code_version=%s); "
                "retuned fields take effect, model/optimizer fields are validated on load",
                remote.get("code_version"),
            )

        self.trainer = Trainer(
            self.config.model, self.config.train, device=self.trainer_device, numpy_rng=make_rng(self.config.seed)
        )
        if str(getattr(self.config.train, "init_checkpoint", "") or "").strip():
            self.logger.info(
                "resuming existing RL state (gen=%d); ignoring train.init_checkpoint=%s",
                manifest_generation,
                self.config.train.init_checkpoint,
            )
        info = self.trainer.load_checkpoint(
            local_checkpoint, load_optimizer=True, restore_rng=True, strict_config=True
        )
        if int(info["generation"]) != checkpoint_generation:
            raise RuntimeError("checkpoint generation mismatch after load")
        self.generation = manifest_generation
        self._restored_generation = manifest_generation
        self.latest_checkpoint_local = local_checkpoint
        self.latest_checkpoint_remote = remote_checkpoint
        self.latest_checkpoint_generation = checkpoint_generation
        self.latest_checkpoint_global_step = int(self.trainer.global_step)
        self._uploaded.add((str(local_checkpoint), remote_checkpoint))

        replay_entries = list(remote.get("replay_shards", []))
        for entry in replay_entries:
            if not isinstance(entry, dict) or not entry.get("path"):
                raise ValueError(f"malformed replay shard entry in manifest: {entry!r}")

        bundle_dir = self.work_dir / "replay" / "_bundles"
        bundle_downloads: dict[str, Path] = {}
        bundle_members: dict[str, set[str]] = {}
        direct_downloads: list[tuple[str, Path]] = []
        for entry in replay_entries:
            remote_path = str(entry["path"])
            member_name = PurePosixPath(remote_path).name
            bundle_remote = entry.get("bundle")
            if bundle_remote:
                bundle_key = str(bundle_remote)
                bundle_downloads.setdefault(bundle_key, bundle_dir / PurePosixPath(bundle_key).name)
                bundle_members.setdefault(bundle_key, set()).add(member_name)
            else:
                direct_downloads.append((remote_path, self.work_dir / "replay" / member_name))

        download_items: list[tuple[str, Path]] = [
            *bundle_downloads.items(),
            *direct_downloads,
        ]
        if download_items:
            self.store.download_many(download_items)

        replay_dir = (self.work_dir / "replay").resolve()
        for bundle_key, bundle_local in bundle_downloads.items():
            wanted = bundle_members[bundle_key]
            with tarfile.open(bundle_local, "r:*") as archive:
                for member in archive.getmembers():
                    if not member.isfile():
                        continue
                    pure = PurePosixPath(member.name)
                    if pure.is_absolute() or ".." in pure.parts or len(pure.parts) != 1:
                        raise RuntimeError(f"unsafe member name {member.name!r} in replay bundle {bundle_key}")
                    if pure.name not in wanted:
                        continue
                    target = (replay_dir / pure.name).resolve()
                    if target.parent != replay_dir:
                        raise RuntimeError(f"unsafe extraction target for {member.name!r} in {bundle_key}")
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    temporary = target.with_name(target.name + ".tmp")
                    with extracted, temporary.open("wb") as out_handle:
                        shutil.copyfileobj(extracted, out_handle)
                    temporary.replace(target)

        replay = self._make_replay_buffer()
        self._init_campaign_state(remote)
        manifest_epoch = int(remote.get("pool_epoch", 0) or 0)
        shard_meta: dict[Path, dict[str, Any]] = {}
        quarantined = 0
        for entry in replay_entries:
            remote_path = str(entry["path"])
            local_shard = self.work_dir / "replay" / PurePosixPath(remote_path).name
            if not local_shard.is_file():
                raise FileNotFoundError(f"restored replay shard missing locally: {local_shard}")
            entry_source = entry.get("source")
            entry_epoch = int(entry.get("pool_epoch", 0) or 0)
            # Campaign classification (§6.4): SL reservoir shards feed only
            # the quota sampler; RL shards without a pool epoch in a campaign
            # manifest are quarantined (skipped from training, left in place,
            # never silently relabelled as type-0). Legacy manifests (no
            # pool_epoch anywhere) restore exactly as before.
            in_sampler_only = self._campaign and entry_source in ("sl-general", "sl-targeted")
            quarantine = (
                self._campaign
                and not in_sampler_only
                and manifest_epoch >= 1
                and (entry_source != "rl" or entry_epoch == 0)
            )
            if in_sampler_only or quarantine:
                shard_info = read_replay_header(local_shard)
            else:
                shard_info = replay.add_shard_file(local_shard, verify_records=False)
                if self.sampler is not None:
                    self.sampler.add_shard(
                        local_shard,
                        source="rl",
                        pool_epoch=entry_epoch or manifest_epoch or int(self.config.state.pool_epoch),
                    )
            if "records" in entry and int(entry["records"]) != shard_info.record_count:
                raise RuntimeError(f"replay shard record count mismatch for {remote_path}")
            if "crc32" in entry and int(entry["crc32"]) != shard_info.crc32:
                raise RuntimeError(f"replay shard crc mismatch for {remote_path}")
            if in_sampler_only and self.sampler is not None:
                self.sampler.add_shard(
                    local_shard,
                    source=str(entry_source),
                    pool_epoch=entry_epoch or manifest_epoch,
                )
            if quarantine:
                quarantined += 1
            shard_meta[local_shard.resolve()] = {
                **entry,
                "path": remote_path,
                "local": str(local_shard),
                "restored": True,
                "uploaded": True,
                "source": entry_source if entry_source is not None else "rl",
                "pool_epoch": entry_epoch,
                "quarantined": bool(quarantine),
            }
        self.replay = replay
        self.shard_meta = shard_meta
        if quarantined:
            self.logger.warning(
                "quarantined %d restored replay shards (RL entries without pool_epoch in a campaign "
                "manifest); they stay in the manifest but are excluded from training pools",
                quarantined,
            )

        champion_entry = remote.get("champion") or checkpoint_entry
        if not isinstance(champion_entry, dict) or not champion_entry.get("path"):
            raise ValueError("remote manifest has invalid champion entry")
        champion_remote = str(champion_entry["path"])
        if champion_remote == remote_checkpoint:
            champion_local = local_checkpoint
        else:
            champion_local = self.work_dir / "checkpoints" / f"champion_{Path(champion_remote).name}"
            self.store.download(champion_remote, champion_local)
            self._uploaded.add((str(champion_local), champion_remote))
            champion_meta = read_checkpoint_metadata(champion_local)
            if ModelConfig.from_dict(champion_meta["model_config"]).to_dict() != self.config.model.to_dict():
                raise ValueError("champion checkpoint model_config does not match configured model")
        self.champion = {
            "path": champion_remote,
            "local": str(champion_local),
            "generation": int(champion_entry.get("generation", 0)),
            "global_step": int(champion_entry.get("global_step", 0)),
            "restored": True,
        }
        self.logger.info(
            "restored state: run=%s session=%d generation=%d global_step=%d replay_positions=%d shards=%d",
            self.run_id,
            self.session_number,
            self.generation,
            self.trainer.global_step,
            self.replay.total_positions,
            len(self.replay.shard_infos),
        )

    # ------------------------------------------------------------------- server
    def _apply_server_mask(self, model_id: int, path: str | Path) -> None:
        """Apply the checkpoint's declared inference plane mask (§4.3).

        Always called (even for an empty mask) so re-registering a model_id
        never inherits a stale mask from its previous occupant.
        """
        from .checkpoint_mask import mask_for_checkpoint

        mask = mask_for_checkpoint(str(path))
        for server in (self.server, self.server_aux):
            if server is None:
                continue
            setter = getattr(server, "set_zero_planes", None)
            if callable(setter):
                setter(int(model_id), mask)

    def _servers_stats_pair(
        self,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        primary = self.server.stats() if self.server is not None else {}
        aux = self.server_aux.stats() if self.server_aux is not None else {}
        return primary, aux

    def _combined_server_delta(
        self,
        before: tuple[dict[str, Any], dict[str, Any]],
        after: tuple[dict[str, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        """Sum per-server deltas (dual-GPU self-play); per-server detail kept."""
        primary = _server_delta(before[0], after[0])
        aux = _server_delta(before[1], after[1]) if before[1] or after[1] else None
        if aux is None:
            return primary
        combined = dict(primary)
        for key in ("requests", "positions", "batches", "failures"):
            combined[key] = int(primary[key]) + int(aux[key])
        combined["inferenceSeconds"] = round(
            float(primary["inferenceSeconds"]) + float(aux["inferenceSeconds"]), 4
        )
        combined["maxBatchPositions"] = max(
            int(primary["maxBatchPositions"]), int(aux["maxBatchPositions"])
        )
        seconds = float(combined["inferenceSeconds"])
        combined["positionsPerSecond"] = (
            round(float(combined["positions"]) / seconds, 2) if seconds > 0 else 0.0
        )
        combined["servers"] = [primary, aux]
        return combined

    def _register_latest_on_aux(self, local: str | Path) -> None:
        """Mirror MODEL_LATEST onto the aux inference server (self-play only)."""
        if self.server_aux is None:
            return
        self.server_aux.register_checkpoint(MODEL_LATEST, str(local))
        self._apply_server_mask(MODEL_LATEST, local)

    def _start_inference_server(self) -> None:
        self.server = InferenceServer(
            host="127.0.0.1",
            port=0,
            device=self.inference_device,
            amp=self.config.inference_amp,
            max_forward_batch=self.config.max_forward_batch,
            # NOTE: coalesce stays config-driven here (unlike the UI/Lichess
            # single-client paths): parallel selfplay workers are truly
            # concurrent, so the timed window merges their requests into
            # larger forward batches.
            coalesce_seconds=self.config.coalesce_ms / 1000.0,
            # ONNX fast path for CPU inference devices only (the server
            # gates it to CPU, so GPU selfplay/eval is unchanged eager
            # PyTorch on CUDA). Same fp32 graph; fallback if unavailable.
            use_onnx_cpu=True,
            use_compile=bool(getattr(self.config, "inference_compile", False)),
            channels_last=bool(getattr(self.config, "inference_channels_last", False)),
        )
        self.server.register_checkpoint(MODEL_LATEST, str(self.latest_checkpoint_local))
        self._apply_server_mask(MODEL_LATEST, self.latest_checkpoint_local)
        assert self.champion is not None
        champion_local = Path(self.champion["local"])
        if champion_local.resolve() == self.latest_checkpoint_local.resolve():
            self.server.register_model(MODEL_CHAMPION, self.server.get_model(MODEL_LATEST))
            self._apply_server_mask(MODEL_CHAMPION, self.latest_checkpoint_local)
        else:
            self.server.register_checkpoint(MODEL_CHAMPION, str(champion_local))
            self._apply_server_mask(MODEL_CHAMPION, champion_local)
        # Frozen anchor (RL v3 §8.2): the dec23 SL checkpoint, registered
        # under its own model id and masked per checkpoint metadata, so gate
        # matches measure the candidate against the exact artifact that was
        # warm-started while the candidate itself plays unmasked.
        anchor_setting = str(self.config.eval.anchor_checkpoint or "").strip()
        if anchor_setting:
            anchor_src = Path(anchor_setting)
            if not anchor_src.is_file():
                raise FileNotFoundError(f"eval.anchor_checkpoint not found: {anchor_src}")
            anchor_local = self.work_dir / "checkpoints" / "anchor_checkpoint.pt"
            if anchor_src.resolve() != anchor_local.resolve():
                if not (anchor_local.is_file() and anchor_local.stat().st_size == anchor_src.stat().st_size):
                    shutil.copy2(anchor_src, anchor_local)
            self._anchor_local = anchor_local
            self.server.register_checkpoint(MODEL_ANCHOR, str(anchor_local))
            self._apply_server_mask(MODEL_ANCHOR, anchor_local)
        self.server.start()
        self.logger.info(
            "inference server listening on 127.0.0.1:%d device=%s amp=%s",
            self.server.port,
            self.server.device,
            self.server.use_amp,
        )
        # Optional aux inference server (dual-GPU self-play): a second
        # InferenceServer on inference_device_aux serving MODEL_LATEST to
        # half the self-play workers, so both GPUs work during the dominant
        # self-play phase (the trainer GPU otherwise idles through it).
        # Matches/eval stay on the primary server; the aux model is resident
        # but idle during training (few MB VRAM alongside the trainer).
        if (
            self.inference_device_aux is not None
            and self.inference_device_aux != self.inference_device
        ):
            self.server_aux = InferenceServer(
                host="127.0.0.1",
                port=0,
                device=self.inference_device_aux,
                amp=self.config.inference_amp,
                max_forward_batch=self.config.max_forward_batch,
                coalesce_seconds=self.config.coalesce_ms / 1000.0,
                use_onnx_cpu=True,
                use_compile=bool(getattr(self.config, "inference_compile", False)),
                channels_last=bool(getattr(self.config, "inference_channels_last", False)),
            )
            self._register_latest_on_aux(self.latest_checkpoint_local)
            self.server_aux.start()
            self.logger.info(
                "aux inference server listening on 127.0.0.1:%d device=%s amp=%s (self-play workers split across both)",
                self.server_aux.port,
                self.server_aux.device,
                self.server_aux.use_amp,
            )

    # ------------------------------------------------------------------ selfplay
    def _remaining_soft_seconds(self) -> float:
        return self._soft_deadline - time.monotonic() if self._soft_deadline else float("inf")

    def _skipped_selfplay_record(self, generation: int, reason: str) -> dict[str, Any]:
        self.logger.warning("skipping self-play at generation %d: %s", generation, reason)
        return {
            "workers": self.config.selfplay.workers,
            "games": 0,
            "positions": 0,
            "whiteWins": 0,
            "blackWins": 0,
            "draws": 0,
            "adjudicated": 0,
            "adjudicatedFraction": 0.0,
            "outcomeMix": {},
            "drawReasonMix": {},
            "byType": {},
            "gameLengthPlies": {"games": 0, "mean": 0.0, "min": 0, "max": 0},
            "elapsedSeconds": 0.0,
            "positionsPerSecond": 0.0,
            "gamesPerHour": 0.0,
            "skipped": True,
            "skipReason": reason,
            "inference": _server_delta(self.server.stats(), self.server.stats()) if self.server else {},
            "workersDetail": [],
        }

    def _ingest_selfplay_shards(
        self, shards_dir: Path, generation: int, entries: list[dict[str, Any]]
    ) -> tuple[int, dict[str, int], dict[str, int], list[int]]:
        """Verify + register one batch of self-play shards (legacy or per-type)."""
        new_positions = 0
        outcome_mix: dict[str, int] = {}
        draw_reason_mix: dict[str, int] = {}
        game_lengths: list[int] = []
        for entry in entries:
            shard_local = (shards_dir / str(entry["file"])).resolve()
            shard_info = self.replay.add_shard_file(shard_local, verify_records=True)
            if int(entry.get("records", -1)) != shard_info.record_count:
                raise RuntimeError(f"sidecar/shard record mismatch for {entry['file']}")
            if int(entry.get("crc32", -1)) != shard_info.crc32:
                raise RuntimeError(f"sidecar/shard crc mismatch for {entry['file']}")
            if int(entry.get("generation", -1)) != generation:
                raise RuntimeError(f"sidecar generation mismatch for {entry['file']}")
            remote_path = f"{REPLAY_PREFIX}/{shard_local.name}"
            sidecar_path = shard_local.with_name(shard_local.name + ".json")
            self.shard_meta[shard_local] = {
                "path": remote_path,
                "local": str(shard_local),
                "sidecar": str(sidecar_path) if sidecar_path.is_file() else None,
                "restored": False,
                "records": shard_info.record_count,
                "crc32": shard_info.crc32,
                "generation": shard_info.generation,
                "worker_id": shard_info.worker_id,
                "game_id": shard_info.game_id,
                "seed": shard_info.seed,
                "result": entry.get("result"),
                "reason": entry.get("reason"),
                "adjudicated": entry.get("adjudicated"),
                "plies": entry.get("plies"),
                "source": "rl",
                "pool_epoch": int(self.config.state.pool_epoch),
                "start_type": entry.get("startType"),
                "start_source": entry.get("startSource"),
                "start_index": entry.get("startIndex"),
                "reset_clock": entry.get("resetClock"),
            }
            if self.sampler is not None:
                self.sampler.add_shard(
                    shard_local, source="rl", pool_epoch=int(self.config.state.pool_epoch)
                )
            new_positions += shard_info.record_count
            reason = str(entry.get("reason") or "unknown")
            outcome_mix[reason] = outcome_mix.get(reason, 0) + 1
            if int(entry.get("result", 0)) == 0:
                draw_reason_mix[reason] = draw_reason_mix.get(reason, 0) + 1
            if entry.get("plies") is not None:
                game_lengths.append(int(entry["plies"]))
            elif entry.get("records") is not None:
                game_lengths.append(int(entry["records"]))
        return new_positions, outcome_mix, draw_reason_mix, game_lengths

    def _trim_sampler_rl(self) -> None:
        if self.sampler is None:
            return
        removed = self.sampler.trim_rl(self.config.state.max_replay_positions)
        for ref in removed:
            self.shard_meta.pop(Path(ref.path), None)
        if removed:
            self.logger.info("quota sampler trimmed %d oldest RL shards at the replay cap", len(removed))

    def _type_selfplay_params(self, start_type: int) -> dict[str, Any]:
        """Per-type exploration parameters (§5.4 table)."""
        sp = self.config.selfplay
        name = START_TYPE_NAMES[start_type]
        visits = int((sp.visits_by_type or {}).get(name, sp.visits))
        if start_type == 0:
            return {
                "visits": visits,
                "temperature_plies": int(sp.temperature_plies),
                "temperature": float(sp.temperature),
                "dirichlet_epsilon": float(sp.dirichlet_epsilon),
                "use_noise": True,
                "noise_plies": None,
            }
        if start_type == 1:
            return {
                "visits": visits,
                "temperature_plies": 0,
                "temperature": 1.0,
                "dirichlet_epsilon": 0.10,
                "use_noise": True,
                "noise_plies": 6,
            }
        return {
            "visits": visits,
            "temperature_plies": 0,
            "temperature": 1.0,
            "dirichlet_epsilon": 0.0,
            "use_noise": False,
            "noise_plies": 0,
        }

    def _run_selfplay_per_type(
        self, generation: int, output_dir: Path, effective_timeout: float
    ) -> dict[str, Any]:
        """RL v3 per-type self-play (§8.1): one worker batch per start type."""
        import numpy as _np

        sp = self.config.selfplay
        games_by_type = sp.games_by_type or {}
        if self.pool_manager is None and any(
            START_TYPE_BY_NAME[name] > 0 and count > 0 for name, count in games_by_type.items()
        ):
            raise RuntimeError(
                "selfplay.games_by_type includes start types > 0 but selfplay.starts_dir is not "
                "configured (or the pool directory is missing)"
            )
        server_before = self._servers_stats_pair()
        started = time.monotonic()
        summaries: list[dict[str, Any]] = []
        by_type: dict[str, Any] = {}
        total_new = 0
        outcome_mix: dict[str, int] = {}
        draw_reason_mix: dict[str, int] = {}
        game_lengths: list[int] = []

        ordered_types = sorted(games_by_type.items(), key=lambda item: START_TYPE_BY_NAME[item[0]])
        for type_name, games_total in ordered_types:
            start_type = START_TYPE_BY_NAME[type_name]
            if int(games_total) <= 0:
                continue
            params = self._type_selfplay_params(start_type)
            type_dir = output_dir / f"type_{start_type}"
            type_dir.mkdir(parents=True, exist_ok=True)
            base_games, remainder = divmod(int(games_total), int(sp.workers))
            specs: list[SelfPlayWorkerSpec] = []
            for worker_id in range(int(sp.workers)):
                worker_games = base_games + (1 if worker_id < remainder else 0)
                if worker_games <= 0:
                    continue
                starts_file = ""
                if start_type > 0:
                    rng = _np.random.default_rng(
                        (int(self.config.seed) ^ (generation * 1_000_003) ^ (start_type * 10_007) ^ worker_id)
                        & 0xFFFFFFFF
                    )
                    materialized = self.pool_manager.materialize(
                        start_type,
                        worker_games,
                        type_dir / f"starts_w{worker_id}.jsonl",
                        rng,
                        explore_fraction=float(sp.explore_fraction),
                    )
                    starts_file = str(materialized)
                # Dual-GPU self-play: odd workers talk to the aux server.
                worker_port = (
                    self.server_aux.port
                    if self.server_aux is not None and worker_id % 2 == 1
                    else self.server.port
                )
                specs.append(
                    SelfPlayWorkerSpec(
                        binary=self.binaries.selfplay,
                        output_dir=type_dir,
                        host="127.0.0.1",
                        port=worker_port,
                        model_id=MODEL_LATEST,
                        worker_id=worker_id,
                        generation=generation,
                        seed=_splitmix_worker_seed(
                            self.config.seed, generation, worker_id, self.session_number
                        ),
                        games=worker_games,
                        visits=int(params["visits"]),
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
                        timeout_seconds=effective_timeout,
                        use_noise=bool(params["use_noise"]),
                        starts_file=starts_file,
                        start_type=start_type,
                        noise_plies=params["noise_plies"],
                        explore_temp_plies=8 if start_type >= 2 else -1,
                        explore_temperature=0.8,
                    )
                )
            type_summaries = run_selfplay_workers(specs)
            summaries.extend(type_summaries)
            expected = sum(int(item["games"]) for item in type_summaries)
            entries = load_sidecar_entries(type_dir)
            if len(entries) != expected:
                raise RuntimeError(
                    f"type {start_type}: expected {expected} replay shards, found {len(entries)} in {type_dir}"
                )
            new_positions, type_outcome, type_draw, type_lengths = self._ingest_selfplay_shards(
                type_dir, generation, entries
            )
            for key, value in type_outcome.items():
                outcome_mix[key] = outcome_mix.get(key, 0) + value
            for key, value in type_draw.items():
                draw_reason_mix[key] = draw_reason_mix.get(key, 0) + value
            game_lengths.extend(type_lengths)
            total_new += new_positions
            mate_games = sum(1 for e in entries if str(e.get("reason")) == "checkmate")
            decided = sum(1 for e in entries if int(e.get("result", 0)) != 0)
            capped = sum(1 for e in entries if bool(e.get("adjudicated")))
            by_type[str(start_type)] = {
                "name": type_name,
                "games": len(entries),
                "positions": new_positions,
                "matePct": round(mate_games / len(entries), 6) if entries else 0.0,
                "decidedPct": round(decided / len(entries), 6) if entries else 0.0,
                "capPct": round(capped / len(entries), 6) if entries else 0.0,
                "avgPlies": round(sum(type_lengths) / len(type_lengths), 2) if type_lengths else 0.0,
            }
            self.logger.info(
                "generation %d self-play type %d (%s): %d games, %d positions, mate %.1f%% cap %.1f%%",
                generation,
                start_type,
                type_name,
                len(entries),
                new_positions,
                100.0 * by_type[str(start_type)]["matePct"],
                100.0 * by_type[str(start_type)]["capPct"],
            )

        self._trim_sampler_rl()
        wall_seconds = time.monotonic() - started
        inference = self._combined_server_delta(server_before, self._servers_stats_pair())
        total_games = sum(int(item["games"]) for item in summaries)
        adjudicated_games = sum(int(item["adjudicated"]) for item in summaries)
        game_length_stats = {
            "games": len(game_lengths),
            "mean": round(sum(game_lengths) / len(game_lengths), 2) if game_lengths else 0.0,
            "min": min(game_lengths) if game_lengths else 0,
            "max": max(game_lengths) if game_lengths else 0,
        }
        self.logger.info(
            "generation %d self-play (per-type): %d games, %d positions in %.2fs (%.1f pos/s, %.1f games/h), "
            "inference %.1f pos/s in %d batches (mean %.1f), mean game %.1f plies, adjudicated %d/%d",
            generation,
            total_games,
            total_new,
            wall_seconds,
            total_new / wall_seconds if wall_seconds > 0 else 0.0,
            total_games * 3600.0 / wall_seconds if wall_seconds > 0 else 0.0,
            inference["positionsPerSecond"],
            inference["batches"],
            inference["meanBatchPositions"],
            game_length_stats["mean"],
            adjudicated_games,
            total_games,
        )
        return {
            "workers": sp.workers,
            "games": total_games,
            "positions": total_new,
            "whiteWins": sum(int(item["whiteWins"]) for item in summaries),
            "blackWins": sum(int(item["blackWins"]) for item in summaries),
            "draws": sum(int(item["draws"]) for item in summaries),
            "adjudicated": adjudicated_games,
            "adjudicatedFraction": round(adjudicated_games / total_games, 6) if total_games else 0.0,
            "outcomeMix": outcome_mix,
            "drawReasonMix": draw_reason_mix,
            "byType": by_type,
            "perType": True,
            "gameLengthPlies": game_length_stats,
            "concurrentGames": int(sp.concurrent_games),
            "effectiveTimeoutSeconds": round(float(effective_timeout), 3),
            "elapsedSeconds": round(wall_seconds, 4),
            "positionsPerSecond": round(total_new / wall_seconds, 2) if wall_seconds > 0 else 0.0,
            "gamesPerHour": round(total_games * 3600.0 / wall_seconds, 2) if wall_seconds > 0 else 0.0,
            "inference": inference,
            "workersDetail": summaries,
        }

    def _run_selfplay(self, generation: int) -> dict[str, Any]:
        sp = self.config.selfplay
        # Cap the worker timeout to the time actually remaining before the
        # soft deadline (which already excludes the finalize reserve), and
        # skip gracefully below a minimum-time guard instead of launching
        # workers that are guaranteed to be killed mid-generation.
        remaining = self._remaining_soft_seconds()
        if remaining <= MIN_PHASE_SECONDS:
            return self._skipped_selfplay_record(
                generation, f"only {max(0.0, remaining):.1f}s before the finalize reserve"
            )
        effective_timeout = min(float(sp.timeout_seconds), float(remaining))
        output_dir = self.work_dir / "selfplay" / f"gen_{generation:06d}"
        if output_dir.exists():
            raise RuntimeError(f"self-play output directory already exists: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        if sp.games_by_type:
            return self._run_selfplay_per_type(generation, output_dir, effective_timeout)
        specs = make_worker_specs(
            binary=self.binaries.selfplay,
            output_dir=output_dir,
            host="127.0.0.1",
            port=self.server.port,
            model_id=MODEL_LATEST,
            generation=generation,
            base_seed=self.config.seed,
            workers=sp.workers,
            games_per_worker=sp.games_per_worker,
            visits=sp.visits,
            batch_size=sp.batch_size,
            temperature_plies=sp.temperature_plies,
            temperature=sp.temperature,
            c_puct=sp.c_puct,
            dirichlet_alpha=sp.dirichlet_alpha,
            dirichlet_epsilon=sp.dirichlet_epsilon,
            max_plies=sp.max_plies,
            timeout_seconds=effective_timeout,
            session_salt=self.session_number,
            fpu_reduction=sp.fpu_reduction,
            fpu_value=sp.fpu_value,
            mate_discount=sp.mate_discount,
            concurrent_games=sp.concurrent_games,
        )
        # Dual-GPU self-play: odd workers talk to the aux server.
        if self.server_aux is not None:
            for index, spec in enumerate(specs):
                if index % 2 == 1:
                    spec.port = self.server_aux.port
        server_before = self._servers_stats_pair()
        started = time.monotonic()
        summaries = run_selfplay_workers(specs)
        wall_seconds = time.monotonic() - started
        inference = self._combined_server_delta(server_before, self._servers_stats_pair())

        total_games = sum(int(item["games"]) for item in summaries)
        total_positions = sum(int(item["positions"]) for item in summaries)
        expected_shards = total_games
        entries = load_sidecar_entries(output_dir)
        if len(entries) != expected_shards:
            raise RuntimeError(
                f"expected {expected_shards} replay shards from self-play, found {len(entries)} in {output_dir}"
            )
        new_positions, outcome_mix, draw_reason_mix, game_lengths = self._ingest_selfplay_shards(
            output_dir, generation, entries
        )
        self._trim_sampler_rl()

        adjudicated_games = sum(int(item["adjudicated"]) for item in summaries)
        game_length_stats = {
            "games": len(game_lengths),
            "mean": round(sum(game_lengths) / len(game_lengths), 2) if game_lengths else 0.0,
            "min": min(game_lengths) if game_lengths else 0,
            "max": max(game_lengths) if game_lengths else 0,
        }
        self.logger.info(
            "generation %d self-play: %d games, %d positions in %.2fs (%.1f pos/s, %.1f games/h), "
            "inference %.1f pos/s in %d batches (mean %.1f), mean game %.1f plies, adjudicated %d/%d",
            generation,
            total_games,
            new_positions,
            wall_seconds,
            new_positions / wall_seconds if wall_seconds > 0 else 0.0,
            total_games * 3600.0 / wall_seconds if wall_seconds > 0 else 0.0,
            inference["positionsPerSecond"],
            inference["batches"],
            inference["meanBatchPositions"],
            game_length_stats["mean"],
            adjudicated_games,
            total_games,
        )
        return {
            "workers": sp.workers,
            "games": total_games,
            "positions": new_positions,
            "whiteWins": sum(int(item["whiteWins"]) for item in summaries),
            "blackWins": sum(int(item["blackWins"]) for item in summaries),
            "draws": sum(int(item["draws"]) for item in summaries),
            "adjudicated": adjudicated_games,
            "adjudicatedFraction": round(adjudicated_games / total_games, 6) if total_games else 0.0,
            "outcomeMix": outcome_mix,
            "drawReasonMix": draw_reason_mix,
            "gameLengthPlies": game_length_stats,
            "concurrentGames": int(sp.concurrent_games),
            "effectiveTimeoutSeconds": round(float(effective_timeout), 3),
            "elapsedSeconds": round(wall_seconds, 4),
            "positionsPerSecond": round(new_positions / wall_seconds, 2) if wall_seconds > 0 else 0.0,
            "gamesPerHour": round(total_games * 3600.0 / wall_seconds, 2) if wall_seconds > 0 else 0.0,
            "inference": inference,
            "workersDetail": summaries,
        }

    # ------------------------------------------------------------------- training
    def _run_training(self, generation: int, new_positions: int) -> dict[str, Any]:
        tr = self.config.train
        steps = training_steps_for_generation(new_positions, tr)
        target_steps = int(getattr(self.config, "target_global_steps", 0) or 0)
        if target_steps > 0:
            remaining_steps = target_steps - int(self.trainer.global_step)
            steps = max(0, min(steps, remaining_steps))
        skipped_before = int(self.trainer.amp_skipped_steps)
        started = time.monotonic()
        # Campaign mode trains from the quota sampler (same sample_batch
        # signature); the ReplayBuffer remains the RL storage/stats window.
        replay_source = self.sampler if self.sampler is not None else self.replay
        metrics = self.trainer.train_steps(
            replay_source,
            steps,
            batch_size=tr.batch_size,
            should_stop=lambda: time.monotonic() >= self._soft_deadline,
        )
        elapsed = time.monotonic() - started
        aggregate = _aggregate_train_metrics(
            metrics, elapsed, tr.batch_size, self.trainer, new_positions=new_positions
        )
        aggregate["ampSkippedSteps"] = int(self.trainer.amp_skipped_steps) - skipped_before
        aggregate["ampSkippedStepsTotal"] = int(self.trainer.amp_skipped_steps)
        if self.sampler is not None and self.sampler.last_batch_stats:
            aggregate["quotaBatchStats"] = self.sampler.last_batch_stats
        if target_steps > 0:
            aggregate["targetGlobalSteps"] = target_steps
        if int(aggregate["steps"]) == 0:
            # Zero successful steps (deadline reached before the first step,
            # no new positions, or every attempt overflowed): do not save or
            # register a "latest" checkpoint -- the previous checkpoint and
            # server model remain authoritative for this generation.
            aggregate["checkpoint"] = None
            aggregate["checkpointRegistered"] = False
            self.logger.warning(
                "generation %d train: zero successful steps (requested %d, new positions %d); "
                "keeping previous checkpoint %s",
                generation,
                steps,
                new_positions,
                self.latest_checkpoint_remote,
            )
            return aggregate

        local = self.work_dir / "checkpoints" / f"gen_{generation:06d}_step_{self.trainer.global_step:06d}.pt"
        self.trainer.save_checkpoint(
            local,
            generation=generation,
            extra={"run_id": self.run_id, "session": self.session_number, "kind": "latest"},
        )
        remote = f"{CHECKPOINT_PREFIX}/{local.name}"
        self.latest_checkpoint_local = local
        self.latest_checkpoint_remote = remote
        self.latest_checkpoint_generation = generation
        self.latest_checkpoint_global_step = int(self.trainer.global_step)
        self.server.register_checkpoint(MODEL_LATEST, str(local))
        self._apply_server_mask(MODEL_LATEST, local)
        self._register_latest_on_aux(local)
        aggregate["checkpoint"] = remote
        aggregate["checkpointRegistered"] = True
        aggregate["policyLoss"] = aggregate.get("policy_loss")
        aggregate["valueLoss"] = aggregate.get("value_loss")
        aggregate["totalLoss"] = aggregate.get("total_loss")
        self.logger.info(
            "generation %d train: %d steps (%d samples, %d new positions) in %.2fs; "
            "loss total=%.4f policy=%.4f value=%.4f value_acc=%.3f top1=%.3f conf=%.3f lr=%.5f",
            generation,
            aggregate["steps"],
            aggregate["samples"],
            aggregate["newPositions"],
            elapsed,
            aggregate.get("total_loss", float("nan")),
            aggregate.get("policy_loss", float("nan")),
            aggregate.get("value_loss", float("nan")),
            aggregate.get("value_accuracy", float("nan")),
            aggregate.get("policy_top1_accuracy", float("nan")),
            aggregate.get("policy_confidence", float("nan")),
            aggregate.get("lr", 0.0),
        )
        return aggregate

    # ------------------------------------------------------------------- eval
    def _record_eval_status(self, generation: int, status: str) -> None:
        self._eval_status[generation] = status
        self._last_eval_status = status

    def _run_gates(self, generation: int) -> list[dict[str, Any]]:
        """RL v3 gate looks (§10.2): fire (and persist) crossed looks.

        Pass 1 records crossed looks only — the match/suite/ECE/Stockfish
        harnesses land with the gates pass before the full campaign, and a
        crossed look must never be silently skipped or re-fired on resume
        (``_last_look_step`` persists in the manifest)."""
        global_step = int(self.trainer.global_step) if self.trainer is not None else 0
        crossed = [
            int(step)
            for step in (self.config.eval.look_steps or [])
            if self._last_look_step < int(step) <= global_step
        ]
        if not crossed:
            self._record_eval_status(generation, "completed")
            return []
        self._last_look_step = max(crossed)
        self.logger.warning(
            "rl_v3 gate look(s) crossed at generation %d (steps %s, global_step=%d): gate harnesses "
            "deferred to the gates pass; look recorded, legacy SPRT blocks skipped in rl_v3 mode",
            generation,
            crossed,
            global_step,
        )
        self._record_eval_status(generation, "completed")
        return [
            {
                "kind": "gates_look_deferred",
                "generation": int(generation),
                "globalStep": global_step,
                "lookSteps": crossed,
                "deferred": True,
                "gatesMode": "rl_v3",
            }
        ]

    def _run_eval(self, generation: int) -> list[dict[str, Any]]:
        ev = self.config.eval
        if not ev.enabled:
            return []
        if str(getattr(ev, "gates_mode", "legacy")) == "rl_v3":
            return self._run_gates(generation)
        # NOTE: _last_eval_generation is deliberately NOT set here. It is
        # set only after every requested block completes, so a skipped
        # (time budget) or failed (match error) eval is retried by
        # _finalize() instead of being marked done. Track the attempt
        # outcome in _eval_status either way.
        if self.server is None or self.trainer is None:
            self._record_eval_status(generation, "failed")
            return []
        results: list[dict[str, Any]] = []
        completed_blocks = 0
        requested_blocks = 0

        def execute(
            kind: str, opponent: MatchSide, seed: int, visits: int
        ) -> tuple[dict[str, Any] | None, str | None]:
            """Run one eval block; on no result returns the failure status."""
            remaining = self._soft_deadline - time.monotonic()
            if remaining <= MIN_PHASE_SECONDS:
                self.logger.warning(
                    "skipping eval vs %s at generation %d: %.1fs left before the finalize reserve",
                    kind,
                    generation,
                    max(0.0, remaining),
                )
                return None, "skipped"
            local_path = self.work_dir / "eval" / f"{self.run_id}_gen{generation:06d}_vs_{kind}.json"
            settings = MatchSettings(
                games=ev.games_vs_random if kind == "random" else ev.games_vs_champion,
                visits=int(visits),
                batch_size=ev.batch_size,
                c_puct=ev.c_puct,
                fpu_reduction=ev.fpu_reduction,
                fpu_value=ev.fpu_value,
                mate_discount=ev.mate_discount,
                max_plies=ev.max_plies,
                opening_plies=ev.opening_plies,
                seed=seed,
                swap_colors=True,
                details_out=local_path.with_suffix(".jsonl"),
                timeout_seconds=min(ev.timeout_seconds, max(MIN_PHASE_SECONDS, remaining)),
            )
            def _server_featureset(mid: int) -> int | None:
                probe = getattr(self.server, "model_input_planes", None)
                return int(probe(mid)) if callable(probe) else None

            candidate = MatchSide(
                kind="neural",
                host="127.0.0.1",
                port=self.server.port,
                model_id=MODEL_LATEST,
                visits=int(visits),
                timeout_ms=60000,
                featureset=_server_featureset(MODEL_LATEST),
            )
            if opponent.kind == "neural":
                # Champion may carry the legacy featureset if it predates the
                # current training featureset; encode each side its own way.
                opponent.featureset = _server_featureset(opponent.model_id)
            try:
                result = run_match(self.binaries.match, candidate, opponent, settings)
            except RuntimeError as error:
                # Evaluation never gates training data or publishing; a timed-out
                # or failed match is logged and skipped so the session can finish.
                self.logger.warning("eval vs %s failed at generation %d: %s", kind, generation, error)
                return None, "failed"
            write_json_atomic(local_path, result)
            remote_path = f"{EVAL_PREFIX}/{local_path.name}"
            self._pending_uploads.append((local_path, remote_path))
            compact = {key: value for key, value in result.items() if key != "details"}
            pair_scores = paired_candidate_scores(result.get("details"))
            if pair_scores is not None:
                compact["pairedCandidateScores"] = pair_scores
            compact["reportPath"] = remote_path
            compact["opponentLabel"] = kind
            compact["candidateModel"] = "latest"
            return compact, None

        screening_visits = int(ev.screening_visits) if int(ev.screening_visits) > 0 else int(ev.visits)
        if ev.games_vs_random > 0:
            requested_blocks += 1
            opponent = MatchSide(kind="random", visits=None)
            compact, failure = execute("random", opponent, ev.seed + generation * 2, screening_visits)
            if failure is not None:
                self._record_eval_status(generation, "partial" if completed_blocks else failure)
                return results
            compact["generation"] = generation
            compact["screening"] = True
            compact["visitsUsed"] = screening_visits
            completed_blocks += 1
            results.append(compact)
            self.eval_history.append(compact)
            self.logger.info(
                "generation %d eval vs random (screening, %d visits): score %.3f (%dW/%dD/%dL) CI [%.3f, %.3f]",
                generation,
                screening_visits,
                compact["score"],
                compact["wins"],
                compact["draws"],
                compact["losses"],
                compact["score_ci95"][0],
                compact["score_ci95"][1],
            )

        champion_path = self.champion["path"] if self.champion else None
        champion_requested = bool(
            ev.games_vs_champion > 0 and champion_path and champion_path != self.latest_checkpoint_remote
        )
        if champion_requested:
            requested_blocks += 1
            opponent = MatchSide(
                kind="neural",
                host="127.0.0.1",
                port=self.server.port,
                model_id=MODEL_CHAMPION,
                visits=int(ev.visits),
                timeout_ms=60000,
            )
            compact, failure = execute("champion", opponent, ev.seed + generation * 2 + 1, int(ev.visits))
            if failure is not None:
                self._record_eval_status(generation, "partial" if completed_blocks else failure)
                return results
            compact["generation"] = generation
            compact["screening"] = False
            compact["visitsUsed"] = int(ev.visits)
            champion_generation = self.champion.get("generation")
            compact["opponentChampionGeneration"] = champion_generation
            decision = promotion_decision(
                int(compact["wins"]),
                int(compact["draws"]),
                int(compact["losses"]),
                method=ev.promote_method,
                promote_score=float(ev.promote_score),
                promote_min_games=int(ev.promote_min_games),
                promote_alpha=float(ev.promote_alpha),
                promote_beta=float(ev.promote_beta),
                paired_scores=compact.get("pairedCandidateScores"),
            )
            compact["promotion"] = decision
            promoted = bool(decision["promoted"])
            compact["promoted"] = promoted
            completed_blocks += 1
            if promoted:
                current_model = self.server.get_model(MODEL_LATEST)
                assert current_model is not None
                self.server.register_model(MODEL_CHAMPION, current_model)
                # The promoted champion is the latest object: carry its mask.
                self._apply_server_mask(MODEL_CHAMPION, self.latest_checkpoint_local)
                self.champion = {
                    "path": self.latest_checkpoint_remote,
                    "local": str(self.latest_checkpoint_local),
                    "generation": generation,
                    "global_step": int(self.trainer.global_step),
                    "restored": False,
                }
                compact["newChampionGeneration"] = generation
            results.append(compact)
            self.eval_history.append(compact)
            self.logger.info(
                "generation %d eval vs champion(gen %s): score %.3f (%dW/%dD/%dL) CI [%.3f, %.3f] "
                "promotion=%s decision=%s promoted=%s",
                generation,
                champion_generation,
                compact["score"],
                compact["wins"],
                compact["draws"],
                compact["losses"],
                compact["score_ci95"][0],
                compact["score_ci95"][1],
                ev.promote_method,
                decision["decision"],
                promoted,
            )
        if completed_blocks >= requested_blocks:
            # Only a fully completed eval counts for finalization; skipped
            # or failed attempts above return early without setting this,
            # so _finalize() retries them (subject to the time guard).
            self._last_eval_generation = generation
            self._record_eval_status(generation, "completed")
        return results

    # ------------------------------------------------------------------ publish
    def _create_replay_bundle(self, metas: list[dict[str, Any]]) -> tuple[Path, str]:
        bundle_name = (
            f"{self.run_id}_gen{self.generation:06d}"
            f"_step{self.trainer.global_step:06d}_{len(self.publish_history)}.tar.gz"
        )
        bundle_local = self.work_dir / "replay_bundles" / bundle_name
        bundle_local.parent.mkdir(parents=True, exist_ok=True)
        temporary = bundle_local.with_name(bundle_local.name + ".tmp")
        try:
            with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
                for meta in metas:
                    shard_local = Path(meta["local"])
                    member_name = PurePosixPath(meta["path"]).name
                    archive.add(shard_local, arcname=member_name, recursive=False)
                    sidecar = meta.get("sidecar")
                    if sidecar and Path(sidecar).is_file():
                        archive.add(sidecar, arcname=member_name + ".json", recursive=False)
            temporary.replace(bundle_local)
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return bundle_local, f"{REPLAY_PREFIX}/bundles/{bundle_name}"

    def _build_manifest_and_uploads(
        self, reason: str
    ) -> tuple[
        dict[str, Any],
        list[tuple[Path, str]],
        list[tuple[str, str]],
        list[tuple[dict[str, Any], str | None]],
    ]:
        extra_uploads: list[tuple[Path, str]] = []
        staged_uploaded: list[tuple[str, str]] = []
        staged_shards: list[tuple[dict[str, Any], str | None]] = []

        ordered_metas: list[dict[str, Any]] = []
        buffer_keys: set[Path] = set()
        for shard_path in self.replay.shard_paths:
            key = shard_path.resolve()
            buffer_keys.add(key)
            meta = self.shard_meta.get(key)
            if meta is None:
                raise RuntimeError(f"missing manifest metadata for replay shard {shard_path}")
            ordered_metas.append(meta)
        # Campaign extras (§6.4): SL reservoir shards live only in the quota
        # sampler and quarantined shards stay in place — both persist in the
        # manifest after the RL window. RL metas missing from the buffer
        # were trimmed by the replay cap and stay excluded.
        for key, meta in self.shard_meta.items():
            if key in buffer_keys:
                continue
            if meta.get("source") in ("sl-general", "sl-targeted") or meta.get("quarantined"):
                ordered_metas.append(meta)
        new_metas = [meta for meta in ordered_metas if not meta.get("restored") and not meta.get("uploaded")]

        bundle_remote: str | None = None
        if new_metas and getattr(self.store, "bundle_replay", False):
            bundle_local, bundle_remote = self._create_replay_bundle(new_metas)
            extra_uploads.append((bundle_local, bundle_remote))
            staged_uploaded.append((str(bundle_local), bundle_remote))
            for meta in new_metas:
                staged_shards.append((meta, bundle_remote))
        else:
            for meta in new_metas:
                local_path = Path(meta["local"])
                remote_path = str(meta["path"])
                upload_key = (str(local_path), remote_path)
                if upload_key not in self._uploaded:
                    extra_uploads.append((local_path, remote_path))
                    staged_uploaded.append(upload_key)
                sidecar = meta.get("sidecar")
                if sidecar and Path(sidecar).is_file():
                    sidecar_remote = remote_path + ".json"
                    sidecar_key = (str(sidecar), sidecar_remote)
                    if sidecar_key not in self._uploaded:
                        extra_uploads.append((Path(sidecar), sidecar_remote))
                        staged_uploaded.append(sidecar_key)
                staged_shards.append((meta, None))

        new_ids = {id(meta) for meta in new_metas}
        replay_entries: list[dict[str, Any]] = []
        for meta in ordered_metas:
            entry = {
                key_name: meta[key_name]
                for key_name in (
                    "path",
                    "bundle",
                    "records",
                    "crc32",
                    "generation",
                    "worker_id",
                    "game_id",
                    "seed",
                    "result",
                    "reason",
                    "adjudicated",
                    "plies",
                    "source",
                    "pool_epoch",
                )
                if key_name in meta
            }
            if id(meta) in new_ids and bundle_remote is not None:
                entry["bundle"] = bundle_remote
            replay_entries.append(entry)

        ckpt_key = (str(self.latest_checkpoint_local), str(self.latest_checkpoint_remote))
        if ckpt_key not in self._uploaded:
            extra_uploads.append((Path(self.latest_checkpoint_local), str(self.latest_checkpoint_remote)))
            staged_uploaded.append(ckpt_key)
        champion = self.champion or {
            "path": self.latest_checkpoint_remote,
            "generation": self.latest_checkpoint_generation,
            "global_step": self.latest_checkpoint_global_step,
        }
        # If the champion differs from the latest checkpoint it must exist
        # remotely too. Do not trust the ``restored`` flag here: a fresh
        # session's initial champion was never uploaded when the init publish
        # was deferred (publish_only_at_end=True).
        if champion.get("path") != self.latest_checkpoint_remote:
            local_champion = champion.get("local")
            if local_champion and Path(local_champion).is_file():
                champ_key = (str(local_champion), str(champion["path"]))
                if champ_key not in self._uploaded:
                    extra_uploads.append((Path(local_champion), str(champion["path"])))
                    staged_uploaded.append(champ_key)
        for local_pending, remote_pending in self._pending_uploads:
            pending_key = (str(local_pending), str(remote_pending))
            if pending_key not in self._uploaded:
                extra_uploads.append((Path(local_pending), str(remote_pending)))
                staged_uploaded.append(pending_key)
        # Always include the latest run log so newly appended generations are uploaded.
        if self.run_log_path.is_file():
            extra_uploads.append((self.run_log_path, f"{RUNS_PREFIX}/{self.run_id}.jsonl"))

        last_generation = self.generation_history[-1] if self.generation_history else None
        manifest = {
            "format": STATE_FORMAT,
            "code_version": CODE_VERSION,
            "generation": int(self.generation),
            "global_step": int(self.trainer.global_step),
            "session": int(self.session_number),
            "run_id": self.run_id,
            "config_name": self.config.name,
            "config_hash": self.config_hash,
            "created_at": utc_now_iso(),
            "publish_reason": reason,
            "checkpoint": {
                "path": self.latest_checkpoint_remote,
                "file": Path(self.latest_checkpoint_remote).name,
                "generation": int(self.latest_checkpoint_generation),
                "global_step": int(self.latest_checkpoint_global_step),
            },
            "champion": {
                "path": champion["path"],
                "generation": int(champion.get("generation", 0)),
                "global_step": int(champion.get("global_step", 0)),
            },
            "replay_shards": replay_entries,
            "replay_positions": int(self.replay.total_positions),
            "pool_epoch": int(self.config.state.pool_epoch),
            "rl_design": "v3" if int(self.config.state.pool_epoch) >= 1 else "legacy",
            "sl_positions": int(self.sampler.sl_positions) if self.sampler is not None else 0,
            "sl_seed_id": self._sl_seed_id,
            "start_cursors": self.pool_manager.to_state() if self.pool_manager is not None else {},
            "last_look_step": int(self._last_look_step),
            "quarantined_shards": sum(1 for meta in ordered_metas if meta.get("quarantined")),
            "model_config": self.config.model.to_dict(),
            "train_config": self.trainer.train_config.to_dict(),
            "latest_train_metrics": last_generation.get("train") if last_generation else None,
            "latest_eval": self.eval_history[-1] if self.eval_history else None,
        }
        return manifest, extra_uploads, staged_uploaded, staged_shards

    def _publish(self, reason: str) -> dict[str, Any]:
        manifest, extra_uploads, staged_uploaded, staged_shards = self._build_manifest_and_uploads(reason)
        publish_manifest(
            self.store,
            manifest,
            local_path=self.work_dir / "manifest.json",
            extra_uploads=extra_uploads,
        )
        self._uploaded.update(staged_uploaded)
        for meta, bundle_remote in staged_shards:
            meta["uploaded"] = True
            if bundle_remote is not None:
                meta["bundle"] = bundle_remote
        self._pending_uploads.clear()
        now = time.monotonic()
        entry = {
            "reason": reason,
            "generation": int(self.generation),
            "global_step": int(self.trainer.global_step),
            "replayPositions": int(self.replay.total_positions),
            "replayShards": len(manifest["replay_shards"]),
            "uploadedFiles": len(extra_uploads) + 1,
            "checkpoint": manifest["checkpoint"]["path"],
            "champion": manifest["champion"]["path"],
            "elapsedSeconds": round(now - self._start_time, 3) if self._start_time else 0.0,
        }
        self.publish_history.append(entry)
        self.last_publish_time = now
        self._last_published_generation = int(self.generation)
        self.logger.info(
            "published manifest (%s): generation=%d global_step=%d replay=%d files=%d",
            reason,
            self.generation,
            self.trainer.global_step,
            self.replay.total_positions,
            len(extra_uploads) + 1,
        )
        return manifest

    def _should_publish(self, generation: int) -> bool:
        if generation % int(self.config.publish_every_generations) == 0:
            return True
        if self.last_publish_time is None:
            return True
        return (time.monotonic() - self.last_publish_time) >= self.config.publish_every_minutes * 60.0

    def _verify_restore(self, expected_run_id: str | None) -> bool:
        remote = self.store.load_manifest()
        if remote is None:
            raise RuntimeError("restore verification failed: no published manifest")
        if int(remote.get("generation", -1)) != int(self.generation):
            raise RuntimeError("restore verification failed: manifest generation mismatch")
        if expected_run_id is not None and remote.get("run_id") != expected_run_id:
            raise RuntimeError("restore verification failed: manifest run_id mismatch")
        checkpoint_entry = remote.get("checkpoint") or {}
        checkpoint_path = checkpoint_entry.get("path")
        if checkpoint_path != self.latest_checkpoint_remote:
            raise RuntimeError("restore verification failed: checkpoint path mismatch")
        local = self.work_dir / "verify" / Path(checkpoint_path).name
        self.store.download(checkpoint_path, local)
        model = load_model_from_checkpoint(local, "cpu")
        with torch.no_grad():
            output = model(torch.zeros((1, INPUT_PLANES, 8, 8), dtype=torch.float32))
        if not bool(torch.isfinite(output.base_logits).all()):
            raise RuntimeError("restore verification failed: non-finite policy logits")
        if not bool(torch.isfinite(output.wdl_logits).all()):
            raise RuntimeError("restore verification failed: non-finite value logits")
        if remote.get("champion") and not self.store.exists(str(remote["champion"]["path"])):
            raise RuntimeError("restore verification failed: champion checkpoint missing from store")
        shards = remote.get("replay_shards") or []
        if shards:
            latest_target = shards[-1].get("bundle") or shards[-1]["path"]
            if not self.store.exists(str(latest_target)):
                raise RuntimeError("restore verification failed: latest replay shard missing from store")
        return True

    # -------------------------------------------------------------------- loop
    def _run_generation(self, generation: int) -> None:
        generation_started = time.monotonic()
        record: dict[str, Any] = {"generation": generation, "selfplay": None, "train": None, "eval": []}
        # Self-play uses the current (pre-training) model before it is swapped.
        record["selfplay"] = self._run_selfplay(generation)
        self.generation = generation
        new_positions = int(record["selfplay"]["positions"])
        if self._pending_probe_positions:
            # Probe gen-0 positions count exactly once, in the first
            # training generation after seeding (§6.5).
            record["probeSeedPositions"] = self._pending_probe_positions
            new_positions += self._pending_probe_positions
            self._pending_probe_positions = 0
        record["train"] = self._run_training(generation, new_positions)
        if self.config.eval.enabled and generation % int(self.config.eval.every_generations) == 0:
            record["eval"] = self._run_eval(generation)
        else:
            record["eval"] = []
        record["elapsedSeconds"] = round(time.monotonic() - generation_started, 3)
        self.generation_history.append(record)
        self._append_run_log({"type": "generation", **record})
        if not self.config.publish_only_at_end and self._should_publish(generation):
            self._publish("periodic")

    def _session_loop(self) -> None:
        target_steps = int(getattr(self.config, "target_global_steps", 0) or 0)
        done = 0
        while done < int(self.config.max_generations):
            if target_steps > 0 and int(self.trainer.global_step) >= target_steps:
                self.stop_reason = "target_steps"
                break
            if self._remaining_soft_seconds() <= MIN_PHASE_SECONDS:
                self.stop_reason = "time_budget"
                self.logger.info("time budget reached; stopping before generation %d", self.generation + 1)
                break
            self._run_generation(self.generation + 1)
            done += 1
            if target_steps > 0 and int(self.trainer.global_step) >= target_steps:
                self.stop_reason = "target_steps"
                break
        if self.stop_reason is None:
            self.stop_reason = "max_generations"

    def _finalize(self) -> dict[str, Any]:
        if self.config.eval.enabled and self._last_eval_generation != self.generation and self.generation > 0:
            self.final_evals = self._run_eval(self.generation)
            if self.final_evals:
                self._append_run_log({"type": "final_eval", "generation": self.generation, "eval": self.final_evals})
        fresh_unpublished = self._restored_generation is None and self._last_published_generation is None
        session_advanced = self._restored_generation is None or self.generation > self._restored_generation
        should_publish = (
            fresh_unpublished
            or (
                session_advanced
                and (self._last_published_generation != self.generation or bool(self.final_evals))
            )
            or bool(self._pending_uploads)
        )
        if should_publish:
            self._publish("final")
        if self.config.state.verify_restore:
            expected_run_id = None if self._last_published_generation is None else self.run_id
            self.verified_restore = self._verify_restore(expected_run_id)
            self.logger.info("restore verification passed (generation=%d)", self.generation)

        wall_seconds = time.monotonic() - self._start_time
        selfplay_entries = [entry["selfplay"] for entry in self.generation_history]
        train_entries = [entry["train"] for entry in self.generation_history]
        total_selfplay_positions = sum(int(item["positions"]) for item in selfplay_entries)
        total_selfplay_games = sum(int(item["games"]) for item in selfplay_entries)
        total_selfplay_seconds = sum(float(item["elapsedSeconds"]) for item in selfplay_entries)
        eval_positions = sum(int(item["inference"]["positions"]) for item in selfplay_entries)
        eval_seconds = sum(float(item["inference"]["inferenceSeconds"]) for item in selfplay_entries)
        eval_batches = sum(int(item["inference"]["batches"]) for item in selfplay_entries)
        total_train_steps = sum(int(item["steps"]) for item in train_entries)
        total_train_samples = sum(int(item["samples"]) for item in train_entries)
        total_train_seconds = sum(float(item["elapsedSeconds"]) for item in train_entries)
        train_non_empty = [item for item in train_entries if int(item["steps"]) > 0]
        server_stats = self.server.stats() if self.server is not None else {}
        if self.server_aux is not None:
            server_stats = {**server_stats, "aux": self.server_aux.stats()}

        report: dict[str, Any] = {
            "format": REPORT_FORMAT,
            "codeVersion": CODE_VERSION,
            "runId": self.run_id,
            "configName": self.config.name,
            "configHash": self.config_hash,
            "ampSkippedSteps": int(self.trainer.amp_skipped_steps),
            "lastEvalGeneration": self._last_eval_generation,
            "lastEvalStatus": self._last_eval_status,
            "evalStatusByGeneration": {str(k): v for k, v in sorted(self._eval_status.items())},
            "replay": self.replay.stats(),
            "session": self.session_number,
            "startedAt": self.started_at,
            "finishedAt": utc_now_iso(),
            "stopReason": self.stop_reason,
            "generation": self.generation,
            "globalStep": int(self.trainer.global_step),
            "generationsRun": len(self.generation_history),
            "replayPositions": int(self.replay.total_positions),
            "replayShards": len(self.replay.shard_infos),
            "modelParameters": int(self.trainer.num_parameters),
            "devices": self._device_report(),
            "wallSeconds": round(wall_seconds, 3),
            "throughput": {
                "selfplay": {
                    "games": total_selfplay_games,
                    "positions": total_selfplay_positions,
                    "seconds": round(total_selfplay_seconds, 3),
                    "positionsPerSecond": round(total_selfplay_positions / total_selfplay_seconds, 2)
                    if total_selfplay_seconds > 0
                    else 0.0,
                    "gamesPerHour": round(total_selfplay_games * 3600.0 / total_selfplay_seconds, 2)
                    if total_selfplay_seconds > 0
                    else 0.0,
                },
                "inference": {
                    "positions": eval_positions,
                    "batches": eval_batches,
                    "inferenceSeconds": round(eval_seconds, 4),
                    "positionsPerSecond": round(eval_positions / eval_seconds, 2) if eval_seconds > 0 else 0.0,
                    "meanBatchPositions": round(eval_positions / eval_batches, 2) if eval_batches > 0 else 0.0,
                    "serverCumulative": server_stats,
                },
                "training": {
                    "steps": total_train_steps,
                    "successfulSteps": total_train_steps,
                    "ampSkippedSteps": sum(int(item.get("ampSkippedSteps", 0)) for item in train_entries),
                    "samples": total_train_samples,
                    "newPositions": total_selfplay_positions,
                    "presentationsPerNewPosition": round(
                        total_train_samples / total_selfplay_positions, 4
                    )
                    if total_selfplay_positions > 0
                    else 0.0,
                    "seconds": round(total_train_seconds, 3),
                    "samplesPerSecond": round(total_train_samples / total_train_seconds, 2)
                    if total_train_seconds > 0
                    else 0.0,
                },
                "loss": {
                    "first": {
                        key: train_non_empty[0].get(key)
                        for key in (
                            "total_loss",
                            "policy_loss",
                            "value_loss",
                            "value_accuracy",
                            "policy_top1_accuracy",
                            "policy_confidence",
                            "policy_entropy",
                            "adjudicated_fraction",
                        )
                    }
                    if train_non_empty
                    else None,
                    "last": {
                        key: train_non_empty[-1].get(key)
                        for key in (
                            "total_loss",
                            "policy_loss",
                            "value_loss",
                            "value_accuracy",
                            "policy_top1_accuracy",
                            "policy_confidence",
                            "policy_entropy",
                            "adjudicated_fraction",
                        )
                    }
                    if train_non_empty
                    else None,
                },
            },
            "generations": self.generation_history,
            "finalEval": self.final_evals,
            "evalHistory": self.eval_history,
            "publishHistory": self.publish_history,
            "published": {
                "session": self.session_number,
                "generation": self.generation,
                "globalStep": int(self.trainer.global_step),
                "checkpoint": self.latest_checkpoint_remote,
                "champion": self.champion["path"] if self.champion else None,
                "runId": self.run_id,
                "publishedThisSession": bool(self.publish_history),
            },
            "verifiedRestore": bool(self.verified_restore),
            "gpuUtilization": self.gpu_sampler.summary() if self.gpu_sampler is not None else None,
        }
        if self.report_path is not None:
            write_json_atomic(self.report_path, report)
        report_remote = f"{RUNS_PREFIX}/{self.run_id}_report.json"
        if self.report_path is not None:
            try:
                self._ensure_uploaded(self.report_path, report_remote)
                report["reportPath"] = report_remote
            except Exception as error:  # pragma: no cover - network failure after verified state
                self.logger.warning("could not upload session report: %s", error)
                report["reportUploadError"] = str(error)
                write_json_atomic(self.report_path, report)
        self.logger.info(
            "session finished: run=%s generations=%d positions=%d replay=%d wall=%.1fs verified=%s",
            self.run_id,
            len(self.generation_history),
            total_selfplay_positions,
            self.replay.total_positions,
            wall_seconds,
            self.verified_restore,
        )
        return report

    # --------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        self._start_time = time.monotonic()
        self.started_at = utc_now_iso()
        self._soft_deadline = (
            self._start_time + self.config.max_minutes * 60.0 - self.config.finalize_reserve_seconds
        )
        self.logger.info(
            "session start: run=%s config=%s max_generations=%d max_minutes=%.2f reserve=%.1fs",
            self.run_id,
            self.config.name,
            self.config.max_generations,
            self.config.max_minutes,
            self.config.finalize_reserve_seconds,
        )
        try:
            self._restore_or_initialise()
            self._start_inference_server()
            self.gpu_sampler = _GpuSampler(self.inference_device, self.gpu_sample_interval_seconds)
            self.gpu_sampler.start()
            self._session_loop()
            return self._finalize()
        finally:
            if self.gpu_sampler is not None:
                self.gpu_sampler.stop()
            if self.server_aux is not None:
                self.server_aux.stop()
            if self.server is not None:
                self.server.stop()
