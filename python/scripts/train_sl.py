#!/usr/bin/env python3
"""Epoch-oriented supervised-learning (SL) trainer optimised for CPU speed.

Reuses Chessgo's existing ``ChessNet``, ``Trainer``, checkpoint format
(``chessgo-checkpoint-v1``), ``SLDataset`` (replay-v3 shards), and ``StateStore``.
Every saved checkpoint (``best.pt`` / ``last.pt``) can be used directly for:
  * Neural UCI play (``python python/scripts/play_uci.py --checkpoint best.pt``)
  * Match evaluation (``chessgo-match`` + ``serve_model.py``)
  * RL warm-start (``run_session.py --set train.init_checkpoint=best.pt``)

Example:
    python python/scripts/train_sl.py --config configs/sl_mini_cpu.yaml \
        --data-dir data/sl_v1 --work-dir runs/sl_mini_cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from chessgo.model import ModelConfig  # noqa: E402
from chessgo.replay import SLDataset, load_dataset_manifest  # noqa: E402
from chessgo.state import (  # noqa: E402
    CHECKPOINT_PREFIX,
    RUNS_PREFIX,
    create_store,
    utc_now_iso,
    write_json_atomic,
)
from chessgo.trainer import (  # noqa: E402
    CODE_VERSION,
    TrainConfig,
    Trainer,
    read_checkpoint_metadata,
    resolve_device,
    seed_everything,
)

LOGGER = logging.getLogger("chessgo.sl")

SL_REPORT_FORMAT = "chessgo-sl-report-v1"


def _parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"--set expects dotted.path=value, got {raw!r}")
        key, text = raw.split("=", 1)
        key = key.strip()
        try:
            overrides[key] = json.loads(text)
        except json.JSONDecodeError:
            overrides[key] = text
    return overrides


def _apply_nested_override(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    target = cfg
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            target[part] = {}
        target = target[part]
    target[parts[-1]] = value


def _load_yaml_config(path: Path | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "name": "sl_run",
        "seed": 20261219,
        "device": "cpu",
        "threads": 0,
        "interop_threads": 0,
        "memory_format": "channels_last",
        "cpu_bf16": False,
        "compile": False,
        "mmap": True,
        "preload": False,
        "prefetch": 1,
        "verify_records": False,
        "drop_last": False,
        "epochs": 1,
        "val_every_steps": 500,
        "log_every_steps": 50,
        "save_every_minutes": 10.0,
        "max_minutes": 0.0,
        "publish_state": False,
        "state": {
            "backend": "local",
            "local_dir": "state/sl",
            "hf_repo": "",
            "hf_repo_type": "dataset",
        },
        "model": ModelConfig().to_dict(),
        "train": {
            "optimizer": "adamw",
            "batch_size": 128,
            "gradient_accumulation_steps": 1,
            "lr_max": 1e-3,
            "lr_min": 1e-4,
            "warmup_steps": 200,
            "decay_steps": 0,
            "weight_decay": 1e-4,
            "momentum": 0.9,
            "nesterov": True,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_eps": 1e-8,
            "policy_weight": 1.0,
            "value_weight": 1.0,
            "adjudicated_value_weight": 0.0,
            "grad_clip": 1.0,
            "amp": False,
        },
    }
    if path is None or not path.is_file():
        return defaults
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"SL config must be a YAML mapping: {path}")
    for key, val in loaded.items():
        if isinstance(val, dict) and isinstance(defaults.get(key), dict):
            defaults[key] = {**defaults[key], **val}
        else:
            defaults[key] = val
    return defaults


def _manifest_digest(manifest: dict[str, Any] | None) -> str | None:
    if manifest is None:
        return None
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _resolve_split_dir(data_dir: Path, split: str) -> Path | None:
    candidate = data_dir / split
    if candidate.is_dir() and any(candidate.glob("*.cgr")):
        return candidate
    return None


def _evaluate_validation(
    trainer: Trainer,
    val_ds: SLDataset | None,
    batch_size: int,
    *,
    prefetch: int = 0,
) -> dict[str, float] | None:
    if val_ds is None or val_ds.total_positions == 0:
        return None
    totals: dict[str, float] = {}
    weight_sum = 0.0
    started = time.monotonic()
    for _cursor, batch in val_ds.iter_batches(
        batch_size, shuffle=False, drop_last=False, perm_seed=0, prefetch=prefetch
    ):
        n = float(batch["value"].shape[0])
        metrics = trainer.evaluate_step(batch, compute_diagnostics=True)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value * n
        weight_sum += n
    elapsed = time.monotonic() - started
    if weight_sum <= 0.0:
        return None
    out = {key: round(value / weight_sum, 6) for key, value in totals.items()}
    out["positions"] = int(weight_sum)
    out["elapsed_seconds"] = round(elapsed, 4)
    out["samples_per_second"] = round(weight_sum / elapsed, 2) if elapsed > 0 else 0.0
    return out


def _resolve_hf_token(explicit: str | None) -> str | None:
    # Token sources only: explicit --hf-token argument or environment variables.
    # (No Kaggle Secrets lookup: paste the token into the environment / pass
    # --hf-token in the private run environment; never commit a real token.)
    if explicit:
        return explicit
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CHESSGO_HF_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "sl_mini_cpu.yaml")
    parser.add_argument("--data-dir", type=Path, required=True, help="dataset dir containing train/ (and optional val/)")
    parser.add_argument("--work-dir", type=Path, default=None, help="output directory for checkpoints & reports")
    parser.add_argument("--resume", type=Path, default=None, help="resume from a saved SL checkpoint (last.pt)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr-max", type=float, default=None)
    parser.add_argument("--lr-min", type=float, default=None)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--interop-threads", type=int, default=None)
    parser.add_argument("--memory-format", choices=("contiguous", "channels_last"), default=None)
    parser.add_argument("--cpu-bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mmap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--preload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefetch", type=int, default=None)
    parser.add_argument("--verify-records", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--val-every-steps", type=int, default=None)
    parser.add_argument("--log-every-steps", type=int, default=None)
    parser.add_argument("--save-every-minutes", type=float, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="run only N optimizer steps and print detailed timing breakdown (no state publish)",
    )
    parser.add_argument("--publish-state", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = _load_yaml_config(args.config)
    for key, val in _parse_overrides(args.overrides).items():
        _apply_nested_override(cfg, key, val)

    direct_top = {
        "device": args.device,
        "epochs": args.epochs,
        "threads": args.threads,
        "interop_threads": args.interop_threads,
        "memory_format": args.memory_format,
        "cpu_bf16": args.cpu_bf16,
        "compile": args.compile,
        "mmap": args.mmap,
        "preload": args.preload,
        "prefetch": args.prefetch,
        "verify_records": args.verify_records,
        "val_every_steps": args.val_every_steps,
        "log_every_steps": args.log_every_steps,
        "save_every_minutes": args.save_every_minutes,
        "max_minutes": args.max_minutes,
        "publish_state": args.publish_state,
    }
    for key, val in direct_top.items():
        if val is not None:
            cfg[key] = val

    for key, val in (
        ("batch_size", args.batch_size),
        ("lr_max", args.lr_max),
        ("lr_min", args.lr_min),
        ("optimizer", args.optimizer),
    ):
        if val is not None:
            cfg["train"][key] = val

    if args.state_dir is not None:
        cfg["state"]["local_dir"] = str(args.state_dir)
    if args.hf_repo is not None:
        cfg["state"]["hf_repo"] = args.hf_repo
        cfg["state"]["backend"] = "hf"

    device = resolve_device(cfg["device"])
    if device.type == "cpu":
        threads = int(cfg.get("threads", 0) or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        interop = int(cfg.get("interop_threads", 0) or 0)
        if interop > 0:
            try:
                torch.set_num_interop_threads(interop)
            except RuntimeError:
                LOGGER.warning("could not set interop threads to %d (already initialised)", interop)

    seed = int(cfg["seed"])
    local_rng = seed_everything(seed)

    data_dir: Path = args.data_dir
    train_dir = _resolve_split_dir(data_dir, "train")
    if train_dir is None:
        # Fallback: allow pointing directly at a directory containing .cgr files.
        if data_dir.is_dir() and any(data_dir.glob("*.cgr")):
            train_dir = data_dir
        else:
            raise SystemExit(f"no .cgr shards found in {data_dir / 'train'} or {data_dir}")
    val_dir = _resolve_split_dir(data_dir, "val")
    dataset_manifest = load_dataset_manifest(data_dir)
    manifest_sha = _manifest_digest(dataset_manifest)

    work_dir = args.work_dir if args.work_dir is not None else _REPO_ROOT / "runs" / str(cfg["name"])
    work_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = work_dir / "last.pt"
    best_ckpt = work_dir / "best.pt"
    report_path = work_dir / "sl_report.json"

    train_cfg = TrainConfig.from_dict(cfg["train"])
    model_cfg = ModelConfig.from_dict(cfg["model"])
    epochs = max(1, int(cfg["epochs"]))
    batch_size = max(1, int(train_cfg.batch_size))
    accum = max(1, int(train_cfg.gradient_accumulation_steps))
    drop_last = bool(cfg.get("drop_last", False))
    prefetch = max(0, int(cfg.get("prefetch", 0)))
    use_mmap = bool(cfg.get("mmap", True))
    use_preload = bool(cfg.get("preload", False))
    verify_records = bool(cfg.get("verify_records", False))

    with SLDataset(
        train_dir, mmap=use_mmap, preload=use_preload, verify_records=verify_records
    ) as train_ds, (
        SLDataset(val_dir, mmap=use_mmap, preload=use_preload, verify_records=verify_records)
        if val_dir is not None
        else SLDataset([])
    ) as val_ds:
        if train_ds.total_positions == 0:
            raise SystemExit(f"train dataset is empty: {train_dir}")

        batches_per_epoch = (
            train_ds.total_positions // batch_size
            if drop_last
            else math.ceil(train_ds.total_positions / batch_size)
        )
        steps_per_epoch = max(1, math.ceil(batches_per_epoch / accum))
        auto_decay_steps = max(1, epochs * steps_per_epoch)

        if args.resume is not None:
            meta = read_checkpoint_metadata(args.resume)
            saved_train = meta.get("train_config", {}) or {}
            if train_cfg.decay_steps <= 0:
                train_cfg.decay_steps = int(saved_train.get("decay_steps", auto_decay_steps))
        elif train_cfg.decay_steps <= 0:
            train_cfg.decay_steps = auto_decay_steps

        trainer = Trainer(
            model_cfg,
            train_cfg,
            device=device,
            numpy_rng=local_rng,
            memory_format=str(cfg.get("memory_format", "channels_last")),
            cpu_bf16=bool(cfg.get("cpu_bf16", False)),
        )

        start_epoch = 0
        start_cursor = 0
        best_val_loss = float("inf")
        val_history: list[dict[str, Any]] = []
        epoch_history: list[dict[str, Any]] = []
        init_info: dict[str, Any] | None = None

        if args.resume is not None:
            if str(train_cfg.init_checkpoint or "").strip():
                LOGGER.warning("both --resume and train.init_checkpoint set; ignoring init_checkpoint")
            loaded = trainer.load_checkpoint(
                args.resume, load_optimizer=True, restore_rng=True, strict_config=True
            )
            sl_state = (loaded.get("extra") or {}).get("sl_state") or {}
            start_epoch = int(sl_state.get("epoch", 0))
            start_cursor = int(sl_state.get("cursor", 0))
            raw_best = sl_state.get("best_val_loss")
            best_val_loss = float("inf") if raw_best is None else float(raw_best)
            saved_sha = sl_state.get("dataset_manifest_sha256")
            if manifest_sha and saved_sha and saved_sha != manifest_sha:
                LOGGER.warning("dataset_manifest SHA differs from resumed checkpoint")
            LOGGER.info(
                "resumed SL run from %s: epoch=%d cursor=%d global_step=%d best_val_loss=%.6f",
                args.resume,
                start_epoch,
                start_cursor,
                trainer.global_step,
                best_val_loss,
            )
        elif str(train_cfg.init_checkpoint or "").strip():
            # Weights-only warm start (e.g. Stockfish SL -> human-game fine-tune):
            # fresh optimizer/LR/step, exact model weights, shape-strict.
            init_info = trainer.load_weights_only(
                train_cfg.init_checkpoint, strict_model_config=True
            )
            LOGGER.info(
                "warm-started SL weights from %s (source_step=%d, optimizer/LR/step reset to 0)",
                train_cfg.init_checkpoint,
                int(init_info["source_global_step"]),
            )

        if bool(cfg.get("compile", False)) and hasattr(torch, "compile"):
            LOGGER.info("compiling model with torch.compile")
            trainer.model = torch.compile(trainer.model)  # type: ignore[assignment]

        LOGGER.info(
            "SL training: device=%s threads=%d memory_format=%s cpu_bf16=%s "
            "preload=%s mmap=%s prefetch=%d optimizer=%s batch=%dx%d "
            "train_pos=%d val_pos=%d epochs=%d auto_decay_steps=%d params=%d",
            device,
            torch.get_num_threads() if device.type == "cpu" else 0,
            trainer.memory_format,
            trainer.use_cpu_bf16,
            use_preload,
            use_mmap,
            prefetch,
            train_cfg.optimizer,
            batch_size,
            accum,
            train_ds.total_positions,
            val_ds.total_positions,
            epochs,
            train_cfg.decay_steps,
            trainer.num_parameters,
        )

        val_every = max(0, int(cfg.get("val_every_steps", 500)))
        log_every = max(1, int(cfg.get("log_every_steps", 50)))
        save_every_s = max(0.0, float(cfg.get("save_every_minutes", 10.0)) * 60.0)
        max_minutes = float(cfg.get("max_minutes", 0.0) or 0.0)
        deadline = time.monotonic() + max_minutes * 60.0 if max_minutes > 0 else float("inf")
        benchmark_steps = max(0, int(args.benchmark_steps))

        run_started = time.monotonic()
        last_save_time = run_started
        total_data_s = 0.0
        total_compute_s = 0.0
        total_samples = 0
        steps_done = 0
        stop_reason = "completed_epochs" if benchmark_steps == 0 else "benchmark_done"

        def save_state(epoch_idx: int, cursor_idx: int, *, is_best: bool = False) -> None:
            sl_extra = {
                "kind": "sl",
                "sl_state": {
                    "epoch": int(epoch_idx),
                    "cursor": int(cursor_idx),
                    "best_val_loss": None if not math.isfinite(best_val_loss) else best_val_loss,
                    "dataset_manifest_sha256": manifest_sha,
                    "seed": seed,
                },
                "source": (dataset_manifest or {}).get("source"),
                "license": (dataset_manifest or {}).get("license"),
            }
            if init_info is not None:
                sl_extra["init_checkpoint"] = str(train_cfg.init_checkpoint)
                sl_extra["init_source_global_step"] = int(init_info["source_global_step"])
                sl_extra["init_source_generation"] = int(init_info["source_generation"])
            trainer.save_checkpoint(last_ckpt, generation=epoch_idx, extra=sl_extra)
            if is_best:
                trainer.save_checkpoint(best_ckpt, generation=epoch_idx, extra={**sl_extra, "best": True})

        for epoch in range(start_epoch, epochs):
            if time.monotonic() >= deadline:
                stop_reason = "time_budget"
                break
            perm_seed = seed + epoch * 10007
            cursor_in = start_cursor if epoch == start_epoch else 0
            epoch_started = time.monotonic()
            epoch_samples = 0
            epoch_loss_sum = 0.0
            epoch_policy_sum = 0.0
            epoch_value_sum = 0.0
            epoch_top1_sum = 0.0
            epoch_steps = 0

            trainer.model.train()
            batch_iter = train_ds.iter_batches(
                batch_size,
                shuffle=True,
                drop_last=drop_last,
                perm_seed=perm_seed,
                start_cursor=cursor_in,
                prefetch=prefetch,
            )

            accum_count = 0
            accum_samples = 0
            last_cursor = cursor_in
            t_fetch_start = time.monotonic()
            for next_cursor, batch in batch_iter:
                data_dt = time.monotonic() - t_fetch_start
                total_data_s += data_dt
                t_comp_start = time.monotonic()
                n_rows = int(batch["value"].shape[0])
                is_log = ((trainer.global_step + 1) % log_every == 0) or (steps_done == 0)

                if accum == 1:
                    metrics = trainer.train_step(batch, compute_diagnostics=is_log)
                    comp_dt = time.monotonic() - t_comp_start
                    total_compute_s += comp_dt
                    last_cursor = next_cursor
                    if metrics.get("optimizer_stepped"):
                        total_samples += n_rows
                        epoch_samples += n_rows
                        epoch_steps += 1
                        steps_done += 1
                        epoch_loss_sum += metrics["total_loss"]
                        epoch_policy_sum += metrics["policy_loss"]
                        epoch_value_sum += metrics["value_loss"]
                        epoch_top1_sum += metrics["policy_top1_accuracy"]
                        if is_log:
                            elapsed = time.monotonic() - run_started
                            sps = total_samples / elapsed if elapsed > 0 else 0.0
                            LOGGER.info(
                                "ep=%d step=%d/%d loss=%.4f pol=%.4f val=%.4f top1=%.3f val_acc=%.3f "
                                "lr=%.2e sps=%.1f data_ms=%.1f comp_ms=%.1f",
                                epoch + 1,
                                trainer.global_step,
                                train_cfg.decay_steps,
                                metrics["total_loss"],
                                metrics["policy_loss"],
                                metrics["value_loss"],
                                metrics["policy_top1_accuracy"],
                                metrics["value_accuracy"],
                                metrics["lr"],
                                sps,
                                data_dt * 1000.0,
                                comp_dt * 1000.0,
                            )
                else:
                    if accum_count == 0:
                        lr_used = trainer._apply_lr()
                        trainer.model.train()
                        trainer.optimizer.zero_grad(set_to_none=True)
                        micro_losses: list[dict[str, float]] = []
                    tensors = trainer._batch_tensors(batch)
                    losses = trainer._forward_losses(tensors, compute_diagnostics=is_log)
                    loss_val = float(losses["total_loss"].detach().cpu())
                    if not math.isfinite(loss_val):
                        trainer.optimizer.zero_grad(set_to_none=True)
                        trainer._register_skipped_step(lr_used, losses)
                        accum_count = 0
                        accum_samples = 0
                        total_compute_s += time.monotonic() - t_comp_start
                        t_fetch_start = time.monotonic()
                        continue
                    trainer.scaler.scale(losses["total_loss"] / float(accum)).backward()
                    micro_losses.append(trainer._finite_metrics(losses))
                    accum_count += 1
                    accum_samples += n_rows
                    last_cursor = next_cursor
                    if accum_count == accum:
                        stepped, grad_norm = trainer._clip_and_step()
                        accum_count = 0
                        if stepped:
                            merged = {
                                k: float(sum(m[k] for m in micro_losses) / len(micro_losses))
                                for k in micro_losses[0]
                            }
                            metrics = trainer._finish_successful_step(lr_used, grad_norm, merged, {})
                            total_samples += accum_samples
                            epoch_samples += accum_samples
                            epoch_steps += 1
                            steps_done += 1
                            epoch_loss_sum += metrics["total_loss"]
                            epoch_policy_sum += metrics["policy_loss"]
                            epoch_value_sum += metrics["value_loss"]
                            epoch_top1_sum += metrics["policy_top1_accuracy"]
                            if is_log:
                                elapsed = time.monotonic() - run_started
                                sps = total_samples / elapsed if elapsed > 0 else 0.0
                                LOGGER.info(
                                    "ep=%d step=%d/%d loss=%.4f pol=%.4f val=%.4f top1=%.3f lr=%.2e sps=%.1f",
                                    epoch + 1,
                                    trainer.global_step,
                                    train_cfg.decay_steps,
                                    metrics["total_loss"],
                                    metrics["policy_loss"],
                                    metrics["value_loss"],
                                    metrics["policy_top1_accuracy"],
                                    metrics["lr"],
                                    sps,
                                )
                        accum_samples = 0
                    total_compute_s += time.monotonic() - t_comp_start

                if benchmark_steps > 0 and steps_done >= benchmark_steps:
                    stop_reason = "benchmark_done"
                    break

                if benchmark_steps == 0:
                    if val_every > 0 and accum_count == 0 and steps_done > 0 and trainer.global_step % val_every == 0:
                        val_metrics = _evaluate_validation(
                            trainer, val_ds if val_dir else None, batch_size, prefetch=prefetch
                        )
                        if val_metrics is not None:
                            val_metrics["epoch"] = epoch + 1
                            val_metrics["global_step"] = trainer.global_step
                            val_history.append(val_metrics)
                            is_best = val_metrics["total_loss"] < best_val_loss
                            if is_best:
                                best_val_loss = val_metrics["total_loss"]
                            LOGGER.info(
                                "VAL ep=%d step=%d loss=%.4f pol=%.4f val=%.4f top1=%.3f val_acc=%.3f best=%s",
                                epoch + 1,
                                trainer.global_step,
                                val_metrics["total_loss"],
                                val_metrics["policy_loss"],
                                val_metrics["value_loss"],
                                val_metrics["policy_top1_accuracy"],
                                val_metrics["value_accuracy"],
                                is_best,
                            )
                            save_state(epoch, last_cursor, is_best=is_best)
                            last_save_time = time.monotonic()

                    if save_every_s > 0 and accum_count == 0 and (time.monotonic() - last_save_time) >= save_every_s:
                        save_state(epoch, last_cursor, is_best=False)
                        last_save_time = time.monotonic()

                    if time.monotonic() >= deadline:
                        stop_reason = "time_budget"
                        save_state(epoch, last_cursor, is_best=False)
                        break

                t_fetch_start = time.monotonic()

            if stop_reason in ("benchmark_done", "time_budget"):
                break

            epoch_elapsed = time.monotonic() - epoch_started
            val_metrics = _evaluate_validation(
                trainer, val_ds if val_dir else None, batch_size, prefetch=prefetch
            )
            train_loss_mean = epoch_loss_sum / epoch_steps if epoch_steps else 0.0
            score_for_best = val_metrics["total_loss"] if val_metrics is not None else train_loss_mean
            is_best = score_for_best < best_val_loss
            if is_best:
                best_val_loss = score_for_best
            if val_metrics is not None:
                val_metrics["epoch"] = epoch + 1
                val_metrics["global_step"] = trainer.global_step
                val_history.append(val_metrics)
            ep_entry = {
                "epoch": epoch + 1,
                "steps": epoch_steps,
                "samples": epoch_samples,
                "elapsedSeconds": round(epoch_elapsed, 4),
                "samplesPerSecond": round(epoch_samples / epoch_elapsed, 2) if epoch_elapsed > 0 else 0.0,
                "trainLoss": round(train_loss_mean, 6),
                "trainPolicyLoss": round(epoch_policy_sum / epoch_steps, 6) if epoch_steps else 0.0,
                "trainValueLoss": round(epoch_value_sum / epoch_steps, 6) if epoch_steps else 0.0,
                "trainPolicyTop1": round(epoch_top1_sum / epoch_steps, 6) if epoch_steps else 0.0,
                "val": val_metrics,
                "best": is_best,
            }
            epoch_history.append(ep_entry)
            save_state(epoch + 1, 0, is_best=is_best)
            last_save_time = time.monotonic()
            LOGGER.info(
                "EPOCH %d/%d done: train_loss=%.4f sps=%.1f elapsed=%.2fs best=%s",
                epoch + 1,
                epochs,
                train_loss_mean,
                ep_entry["samplesPerSecond"],
                epoch_elapsed,
                is_best,
            )

        wall_seconds = time.monotonic() - run_started
        report: dict[str, Any] = {
            "format": SL_REPORT_FORMAT,
            "codeVersion": CODE_VERSION,
            "createdAt": utc_now_iso(),
            "name": cfg["name"],
            "stopReason": stop_reason,
            "device": str(device),
            "threads": torch.get_num_threads() if device.type == "cpu" else None,
            "memoryFormat": trainer.memory_format,
            "cpuBf16": trainer.use_cpu_bf16,
            "compiled": bool(cfg.get("compile", False)),
            "mmap": use_mmap,
            "preload": use_preload,
            "prefetch": prefetch,
            "modelConfig": model_cfg.to_dict(),
            "trainConfig": train_cfg.to_dict(),
            "numParameters": trainer.num_parameters,
            "dataset": {
                "dataDir": str(data_dir),
                "trainPositions": train_ds.total_positions,
                "valPositions": val_ds.total_positions,
                "manifestSha256": manifest_sha,
                "source": (dataset_manifest or {}).get("source"),
                "license": (dataset_manifest or {}).get("license"),
            },
            "globalStep": trainer.global_step,
            "stepsRun": steps_done,
            "totalSamples": total_samples,
            "wallSeconds": round(wall_seconds, 4),
            "dataSeconds": round(total_data_s, 4),
            "computeSeconds": round(total_compute_s, 4),
            "samplesPerSecond": round(total_samples / wall_seconds, 2) if wall_seconds > 0 else 0.0,
            "bestValLoss": None if not math.isfinite(best_val_loss) else round(best_val_loss, 6),
            "bestCheckpoint": str(best_ckpt) if best_ckpt.is_file() else None,
            "lastCheckpoint": str(last_ckpt) if last_ckpt.is_file() else None,
            "epochs": epoch_history,
            "validation": val_history,
        }
        write_json_atomic(report_path, report)

        if bool(cfg.get("publish_state", False)) and benchmark_steps == 0:
            st = cfg["state"]
            hf_token = _resolve_hf_token(args.hf_token) if st["backend"] == "hf" else None
            store = create_store(
                st["backend"],
                state_dir=st["local_dir"],
                hf_repo=st.get("hf_repo") or None,
                hf_token=hf_token,
                hf_repo_type=st.get("hf_repo_type", "dataset"),
            )
            uploads: list[tuple[Path, str]] = [(report_path, f"{RUNS_PREFIX}/{cfg['name']}_sl_report.json")]
            if last_ckpt.is_file():
                uploads.append((last_ckpt, f"{CHECKPOINT_PREFIX}/{cfg['name']}_last.pt"))
            if best_ckpt.is_file():
                uploads.append((best_ckpt, f"{CHECKPOINT_PREFIX}/{cfg['name']}_best.pt"))
            store.upload_many(uploads, commit_message=f"chessgo: publish SL {cfg['name']} step {trainer.global_step}")
            report["published"] = [remote for _, remote in uploads]

    print(
        json.dumps(
            {
                "name": report["name"],
                "stopReason": report["stopReason"],
                "globalStep": report["globalStep"],
                "stepsRun": report["stepsRun"],
                "totalSamples": report["totalSamples"],
                "wallSeconds": report["wallSeconds"],
                "dataSeconds": report["dataSeconds"],
                "computeSeconds": report["computeSeconds"],
                "samplesPerSecond": report["samplesPerSecond"],
                "bestValLoss": report["bestValLoss"],
                "bestCheckpoint": report["bestCheckpoint"],
                "lastCheckpoint": report["lastCheckpoint"],
                "reportPath": str(report_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
