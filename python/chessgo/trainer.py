"""Trainer for the Mini network.

* Optimizer: SGD with Nesterov momentum and decoupled param-group weight decay.
* Schedule: linear warmup + cosine decay to ``lr_min`` as a pure function of the
  global optimizer step, so stateless sessions resume deterministically.
* Policy loss: cross-entropy against the sparse top-32 replay target over the
  target's support (see docs/replay.md and ADR-004).
* Value loss: 3-way cross-entropy against the game outcome (WDL).
* Checkpoint: model, optimizer, AMP scaler, global step, RNG states and configs
  in a single atomically written ``.pt`` file.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .constants import INVALID_POLICY_INDEX
from .model import ChessNet, ModelConfig, build_model, gather_action_logits

CHECKPOINT_FORMAT = "chessgo-checkpoint-v1"


@dataclass
class TrainConfig:
    batch_size: int = 256
    lr_max: float = 0.05
    lr_min: float = 0.005
    warmup_steps: int = 100
    decay_steps: int = 100_000
    momentum: float = 0.9
    weight_decay: float = 1e-4
    value_weight: float = 1.0
    policy_weight: float = 1.0
    grad_clip: float = 1.0
    amp: bool = True
    train_steps_per_generation: int = 50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**known)


def learning_rate(step: int, config: TrainConfig) -> float:
    """Learning rate for 0-based optimizer step ``step``."""
    step = max(0, int(step))
    lr_max = float(config.lr_max)
    lr_min = float(config.lr_min)
    warmup = max(0, int(config.warmup_steps))
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    decay_steps = max(1, int(config.decay_steps))
    if decay_steps <= warmup:
        return lr_min
    progress = min(1.0, max(0.0, float(step - warmup) / float(decay_steps - warmup)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def resolve_device(name: str | torch.device | None) -> torch.device:
    if isinstance(name, torch.device):
        device = name
    elif name in (None, "", "auto"):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {device} requested but CUDA is not available")
    return device


def seed_everything(seed: int) -> None:
    seed = int(seed)
    torch_seed = seed & 0x7FFFFFFFFFFFFFFF
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)


class Trainer:
    def __init__(
        self,
        model_config: ModelConfig | None = None,
        train_config: TrainConfig | None = None,
        *,
        device: str | torch.device = "auto",
        seed: int | None = None,
        model: ChessNet | None = None,
        numpy_rng: np.random.Generator | None = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.train_config = train_config or TrainConfig()
        self.device = resolve_device(device)
        if model is not None:
            self.model = model
        else:
            self.model = build_model(self.model_config)
        self.model.to(self.device)
        self.numpy_rng = numpy_rng if numpy_rng is not None else np.random.default_rng(0 if seed is None else int(seed))

        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        for parameter in self.model.parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim >= 2:
                decay_params.append(parameter)
            else:
                no_decay_params.append(parameter)
        param_groups: list[dict[str, Any]] = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": self.train_config.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
        self.optimizer = torch.optim.SGD(
            param_groups,
            lr=self.train_config.lr_max,
            momentum=self.train_config.momentum,
            nesterov=True,
        )

        self.use_amp = bool(self.train_config.amp and self.device.type == "cuda")
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        else:  # pragma: no cover - older PyTorch fallback
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.global_step = 0
        self.history: list[dict[str, float]] = []
        self._apply_lr()

    # ------------------------------------------------------------------ schedule
    def current_lr(self) -> float:
        return learning_rate(self.global_step, self.train_config)

    def _apply_lr(self) -> float:
        lr = self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    # -------------------------------------------------------------------- losses
    @staticmethod
    def compute_losses(
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        policy_index: torch.Tensor,
        policy_probability: torch.Tensor,
        value: torch.Tensor,
        *,
        policy_weight: float = 1.0,
        value_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        base_logits, promo_bias, wdl_logits = output
        base_logits = base_logits.float()
        promo_bias = promo_bias.float()
        wdl_logits = wdl_logits.float()

        idx = policy_index.long()
        valid = idx != INVALID_POLICY_INDEX
        safe_idx = torch.where(valid, idx, torch.zeros_like(idx))
        action_logits = gather_action_logits(base_logits, promo_bias, safe_idx)
        action_logits = action_logits.masked_fill(~valid, float("-inf"))
        log_probs = F.log_softmax(action_logits, dim=-1)
        log_probs = torch.nan_to_num(log_probs, nan=0.0, neginf=0.0, posinf=0.0)
        log_probs = log_probs.masked_fill(~valid, 0.0)

        targets = policy_probability.float().masked_fill(~valid, 0.0).clamp_min(0.0)
        target_sum = targets.sum(dim=-1, keepdim=True)
        targets = targets / target_sum.clamp_min(1e-12)
        policy_loss = -(targets * log_probs).sum(dim=-1).mean()
        target_entropy = -(targets * torch.log(targets.clamp_min(1e-12))).sum(dim=-1).mean()

        with torch.no_grad():
            policy_top1 = (log_probs.argmax(dim=-1) == targets.argmax(dim=-1)).float().mean()
            # Confidence/entropy of the network's own policy over the same
            # top-32 support used for the loss (invalid padding gets p=0).
            predicted = torch.softmax(action_logits, dim=-1)
            predicted = torch.nan_to_num(predicted, nan=0.0)
            policy_confidence = predicted.max(dim=-1).values.mean()
            policy_entropy = -(predicted * torch.log(predicted.clamp_min(1e-12))).sum(dim=-1).mean()

        target_class = (value.long() + 1).clamp(0, 2)
        value_loss = F.cross_entropy(wdl_logits, target_class)
        with torch.no_grad():
            value_accuracy = (wdl_logits.argmax(dim=-1) == target_class).float().mean()

        total_loss = policy_weight * policy_loss + value_weight * value_loss
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "value_accuracy": value_accuracy,
            "policy_top1_accuracy": policy_top1,
            "policy_confidence": policy_confidence,
            "policy_entropy": policy_entropy,
            "policy_target_entropy": target_entropy,
        }

    # ------------------------------------------------------------------- training
    def train_step(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        cfg = self.train_config
        planes = torch.from_numpy(np.ascontiguousarray(batch["planes"], dtype=np.float32)).to(self.device)
        policy_index = torch.from_numpy(np.ascontiguousarray(batch["policy_index"], dtype=np.int64)).to(self.device)
        policy_probability = torch.from_numpy(
            np.ascontiguousarray(batch["policy_probability"], dtype=np.float32)
        ).to(self.device)
        value = torch.from_numpy(np.ascontiguousarray(batch["value"], dtype=np.int64)).to(self.device)

        lr_used = self._apply_lr()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            output = self.model(planes)
            losses = self.compute_losses(
                output,
                policy_index,
                policy_probability,
                value,
                policy_weight=cfg.policy_weight,
                value_weight=cfg.value_weight,
            )

        self.scaler.scale(losses["total_loss"]).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.global_step += 1
        metrics: dict[str, float] = {
            "step": float(self.global_step),
            "lr": float(lr_used),
            "grad_norm": float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
        }
        for name, value_tensor in losses.items():
            metrics[name] = float(value_tensor.detach().cpu())
        self._apply_lr()
        self.history.append(metrics)
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
        return metrics

    def train_steps(
        self, replay, steps: int, *, batch_size: int | None = None, should_stop=None
    ) -> list[dict[str, float]]:
        """Run up to ``steps`` optimizer updates sampling from ``replay``."""
        size = int(batch_size or self.train_config.batch_size)
        results: list[dict[str, float]] = []
        for _ in range(int(steps)):
            if should_stop is not None and should_stop():
                break
            batch = replay.sample_batch(size, rng=self.numpy_rng)
            metrics = self.train_step(batch)
            results.append(metrics)
        return results

    # ---------------------------------------------------------------- checkpoint
    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def save_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        generation: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "amp_enabled": self.use_amp,
            "global_step": int(self.global_step),
            "generation": int(generation),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "numpy_rng_state": self.numpy_rng.bit_generator.state,
            "python_rng_state": random.getstate(),
            "metrics_history": self.history[-50:],
            "extra": dict(extra or {}),
        }
        temporary = target.with_name(target.name + ".tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, target)
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return {
            "format": CHECKPOINT_FORMAT,
            "path": str(target),
            "generation": int(generation),
            "global_step": int(self.global_step),
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "num_parameters": self.num_parameters,
            "extra": dict(extra or {}),
        }

    def load_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        load_optimizer: bool = True,
        restore_rng: bool = True,
        strict_config: bool = True,
    ) -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
        saved_model_config = payload.get("model_config", {})
        if strict_config and saved_model_config != self.model_config.to_dict():
            raise ValueError(
                "checkpoint model_config does not match current config: "
                f"saved={saved_model_config} current={self.model_config.to_dict()}"
            )
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.to(self.device)
        if load_optimizer and payload.get("optimizer_state") is not None:
            self.optimizer.load_state_dict(payload["optimizer_state"])
            for state in self.optimizer.state.values():
                for key, value in list(state.items()):
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(self.device)
        if payload.get("scaler_state"):
            try:
                self.scaler.load_state_dict(payload["scaler_state"])
            except (RuntimeError, ValueError):
                pass
        self.global_step = int(payload.get("global_step", 0))
        self._apply_lr()
        if restore_rng:
            if payload.get("torch_rng_state") is not None:
                state = payload["torch_rng_state"]
                if not isinstance(state, torch.ByteTensor):
                    state = state.to(dtype=torch.uint8, device="cpu")
                torch.set_rng_state(state.cpu())
            cuda_state = payload.get("cuda_rng_state")
            if self.device.type == "cuda" and cuda_state is not None:
                try:
                    torch.cuda.set_rng_state(cuda_state.to(dtype=torch.uint8, device="cpu"), self.device)
                except (RuntimeError, TypeError, ValueError):
                    pass
            if payload.get("numpy_rng_state") is not None:
                try:
                    self.numpy_rng.bit_generator.state = payload["numpy_rng_state"]
                except (ValueError, TypeError):
                    pass
            if payload.get("python_rng_state") is not None:
                try:
                    random.setstate(payload["python_rng_state"])
                except (ValueError, TypeError):
                    pass
        self.history = list(payload.get("metrics_history", []))
        return {
            "format": payload["format"],
            "generation": int(payload.get("generation", 0)),
            "global_step": self.global_step,
            "model_config": saved_model_config,
            "train_config": payload.get("train_config", {}),
            "extra": payload.get("extra", {}),
        }


def load_model_from_checkpoint(path: str | os.PathLike[str], device: str | torch.device = "cpu") -> ChessNet:
    """Build a fresh eval-mode network from a checkpoint (for the inference server)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
    model = build_model(ModelConfig.from_dict(payload["model_config"]))
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(resolve_device(device))
    model.eval()
    return model


def read_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
    return {
        "format": payload["format"],
        "generation": int(payload.get("generation", 0)),
        "global_step": int(payload.get("global_step", 0)),
        "model_config": payload.get("model_config", {}),
        "train_config": payload.get("train_config", {}),
        "extra": payload.get("extra", {}),
    }
