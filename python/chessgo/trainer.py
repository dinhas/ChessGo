"""Trainer for the Mini network.

* Optimizer: SGD with Nesterov momentum (default, AlphaZero-style) or AdamW
  (``optimizer="adamw"`` A/B option; use a much lower ``lr_max`` for AdamW).
  Note SGD weight decay in PyTorch is *coupled* L2 added to the gradient
  (it is not decoupled AdamW-style decay); decay is applied only to params
  with ``ndim >= 2`` via a separate param group.
* AMP overflow: a ``GradScaler`` skip (inf/nan gradients/loss) does not count
  as an optimizer step -- ``global_step`` and the LR schedule only advance
  on successful steps, and skipped steps are tracked separately.
* Checkpoint resume validates/reapplies the full optimizer-relevant train
  config (LR schedule, momentum/nesterov, weight decay, optimizer type)
  and records a code/version identifier (``CODE_VERSION``).
* Schedule: linear warmup + cosine decay to ``lr_min`` as a pure function of the
  global optimizer step, so stateless sessions resume deterministically.
* Policy loss: cross-entropy over the full legal-move set stored in replay v3;
  legal moves outside the sparse top-32 target receive target probability 0
  (see docs/replay.md and ADR-004). Targets may be one-hot (PGN imports) or a
  soft top-k distribution (FEN/Stockfish imports, ``fillMultiPolicy``).
* Value loss: 3-way cross-entropy against the stored WDL target (game outcome
  for PGN imports; engine cp-threshold WDL for FEN imports) for regular
  positions; adjudicated ``max_plies`` records are excluded/downweighted by
  ``adjudicated_value_weight``. When the batch carries ``root_q`` (search
  root mean values) and ``train.q_value_ratio > 0``, the hard outcome target
  is blended toward the soft WDL distribution implied by ``root_q``
  (CrazyAra's 0.85*outcome + 0.15*Q target, expressed for the WDL head);
  see ``TrainConfig.q_value_ratio`` and ``Trainer.blended_wdl_targets``.
* Training steps per generation are dynamic: ``replay_ratio`` presentations of
  each newly generated position (using the effective batch size
  ``batch_size * gradient_accumulation_steps``, clamped to at least
  ``min_train_steps_per_generation``).
* Checkpoint: model, optimizer, AMP scaler, global step, RNG states and configs
  in a single atomically written ``.pt`` file.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dataclasses import replace as _dataclass_replace

from .constants import INPUT_PLANES, MAX_POLICY_INDEX, featureset_for_planes
from .model import ChessNet, ModelConfig, build_model, gather_action_logits

CHECKPOINT_FORMAT = "chessgo-checkpoint-v1"
# Bump when training/checkpoint semantics change incompatibly so restored
# checkpoints/manifests/reports can tell which code produced them. Older
# checkpoints without this field load with ``code_version=None``.
# v2: 20-plane no-history featureset (ADR-011) — 56-plane checkpoints/shards
# are incompatible and resume is rejected by shape/config validation.
# (The string is unchanged by the dual-featureset inference support: legacy
# 56-plane checkpoints still load for *inference/matching* via
# load_model_from_checkpoint, they just cannot resume 20-plane training.)
CODE_VERSION = "chessgo-council-3456-v2"

# Train-config fields that define optimizer dynamics. On strict checkpoint
# resume these must match the saved values (sampling/session fields such as
# batch_size/replay_ratio may be retuned between sessions).
OPTIMIZER_CONFIG_FIELDS = (
    "optimizer",
    "lr_max",
    "lr_min",
    "warmup_steps",
    "decay_steps",
    "momentum",
    "nesterov",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_eps",
    "grad_clip",
    "gradient_accumulation_steps",
)


@dataclass
class TrainConfig:
    batch_size: int = 256
    lr_max: float = 0.05
    lr_min: float = 0.005
    warmup_steps: int = 100
    # Expressed in *successful optimizer steps*. Align with the expected
    # campaign step count (generations x steps/generation), not wall clock.
    decay_steps: int = 100_000
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 1e-4
    # "sgd" (default, coupled-L2 weight decay) or "adamw" (decoupled decay).
    optimizer: str = "sgd"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    gradient_accumulation_steps: int = 1
    value_weight: float = 1.0
    policy_weight: float = 1.0
    grad_clip: float = 1.0
    amp: bool = True
    replay_ratio: float = 3.0
    min_train_steps_per_generation: int = 1
    recent_fraction: float = 0.6
    recent_generations: int = 4
    adjudicated_value_weight: float = 0.0
    # Optional checkpoint path to warm-start a fresh RL session (weights only;
    # resets optimizer, AMP scaler, LR schedule and global step). Deliberately
    # excluded from OPTIMIZER_CONFIG_FIELDS so strict RL resume is unaffected.
    init_checkpoint: str = ""
    # RL v3 reward/data path (docs/rl-v3-design.md §4.3/§6.3). All default to
    # legacy behaviour: SL batches keep full value weight, checkpoints carry
    # no inference-time plane mask, warm-starts keep their stem untouched.
    # ``sl_value_weight`` multiplies the value loss of SL-source rows
    # (source 1/2) so reservoir rows train policy only when set to 0.
    sl_value_weight: float = 1.0
    # CrazyAra-style Q-blended value target: when a batch carries ``root_q``
    # (search root mean value per row, side-to-move perspective in [-1, 1]),
    # the value target is (1-q_value_ratio)*onehot(outcome) +
    # q_value_ratio*WDL(root_q) instead of the hard outcome one-hot. The
    # thesis RL run used 0.15 (85% Monte-Carlo outcome + 15% bootstrap).
    # Default 0.0 — and batches without ``root_q`` (all current SL shards) —
    # keeps the legacy hard-outcome WDL loss exactly. Deliberately outside
    # OPTIMIZER_CONFIG_FIELDS (a target-weighting choice, not dynamics).
    q_value_ratio: float = 0.0
    # Planes zeroed at inference for checkpoints trained under this config
    # (recorded in checkpoint ``extra`` by save_checkpoint; metadata takes
    # precedence over the legacy filename/source mask rule).
    inference_zero_planes: tuple[int, ...] = ()
    # When true, a weights-only warm-start additionally zeroes the stem
    # slices for planes 17-19 (halfmove/twofold/threefold) so RL fine-tuning
    # starts history-blind-equivalent and learns them from real game history
    # instead of feeding never-trained inputs (applied in
    # Trainer.load_weights_only(zero_input_planes=...) by the orchestrator).
    history_unmask: bool = False
    # Batch quotas for the RL v3 quota sampler (docs/rl-v3-design.md §6.2).
    # Fractions of every training batch; validated to sum to 1. Only used
    # when the orchestrator runs in campaign mode (state.pool_epoch >= 1);
    # legacy sessions and train_sl.py never consult them.
    # Optional torch.compile of the training model (CUDA only; verified with
    # a warmup forward/backward at construction and silently falls back to
    # eager on any failure). Sampling/compile fields deliberately stay out
    # of OPTIMIZER_CONFIG_FIELDS so strict resume is unaffected.
    compile_model: bool = False
    # Input tensor memory format for training ("contiguous" or
    # "channels_last"); channels_last can help NHWC tensor-core convs.
    memory_format: str = "contiguous"
    quota_sl_general: float = 0.14
    quota_sl_targeted: float = 0.06
    quota_rl: dict[str, float] = field(
        default_factory=lambda: {
            "0": 0.24, "1": 0.16, "2": 0.12, "3": 0.08,
            "4": 0.08, "5": 0.08, "6": 0.04, "7": 0.0,
        }
    )

    def __post_init__(self) -> None:
        # Configs/checkpoints may carry a JSON list; normalise to a tuple so
        # config-hash and strict-resume comparisons are representation-stable.
        # Strictly typed (audit bug B1): a string like "17" or a bool must be
        # rejected here rather than silently coerced to planes (1, 7)/(1,).
        planes = self.inference_zero_planes or ()
        if isinstance(planes, (str, bytes)) or not isinstance(planes, (list, tuple)):
            raise ValueError("inference_zero_planes must be a list/tuple of ints")
        normalized: list[int] = []
        for plane in planes:
            if isinstance(plane, bool) or not isinstance(plane, int):
                raise ValueError("inference_zero_planes entries must be ints")
            normalized.append(plane)
        self.inference_zero_planes = tuple(normalized)
        if self.quota_rl is None:
            self.quota_rl = {}
        self.quota_rl = {str(key): float(value) for key, value in dict(self.quota_rl).items()}
        if isinstance(self.q_value_ratio, bool) or not math.isfinite(float(self.q_value_ratio)):
            raise ValueError("q_value_ratio must be a finite number in [0, 1]")
        self.q_value_ratio = float(self.q_value_ratio)
        if not 0.0 <= self.q_value_ratio <= 1.0:
            raise ValueError("q_value_ratio must be a finite number in [0, 1]")
        if self.memory_format not in ("contiguous", "channels_last"):
            raise ValueError(
                f"memory_format must be 'contiguous' or 'channels_last', got {self.memory_format!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**known)


def training_steps_for_generation(new_positions: int, config: TrainConfig) -> int:
    """Number of optimizer steps targeting ``replay_ratio`` presentations/new position.

    One optimizer step consumes ``batch_size * gradient_accumulation_steps``
    micro-batch samples, so the effective batch is used in the ratio.
    """
    new_positions = max(0, int(new_positions))
    if new_positions == 0:
        return 0
    batch_size = max(1, int(config.batch_size))
    accumulation = max(1, int(getattr(config, "gradient_accumulation_steps", 1)))
    effective_batch = batch_size * accumulation
    raw = float(config.replay_ratio) * float(new_positions) / float(effective_batch)
    steps = int(math.floor(raw + 0.5))
    return max(int(config.min_train_steps_per_generation), steps)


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


def make_rng(seed: int) -> np.random.Generator:
    """Return an explicit local NumPy Generator for a seed.

    This is the supported sampling RNG (replay sampling in ``Trainer``):
    callers pass the returned generator around explicitly instead of relying
    on the legacy global ``np.random`` stream seeded by ``seed_everything``.
    Keeping the two apart avoids the easy misuse of seeding one and then
    sampling from the other.
    """
    return np.random.default_rng(int(seed))


def seed_everything(seed: int) -> np.random.Generator:
    """Seed torch/python (and legacy global numpy) and return a local RNG.

    The returned generator is independent of the global NumPy RNG; pass it
    to ``Trainer(numpy_rng=...)`` for replay sampling.
    """
    seed = int(seed)
    torch_seed = seed & 0x7FFFFFFFFFFFFFFF
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)
    return make_rng(seed)


def _adapt_state_dict_for_model(model: torch.nn.Module, state_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a clean (unprefixed) state dict for ``model``, re-prefixed when
    the model is a ``torch.compile`` OptimizedModule (whose parameters live
    under ``_orig_mod``). Checkpoints always store clean keys."""
    cleaned = _strip_orig_mod_prefix(state_dict)
    if hasattr(model, "_orig_mod"):
        return {f"_orig_mod.{key}": value for key, value in cleaned.items()}
    return cleaned


def _strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove the ``_orig_mod.`` prefix ``torch.compile`` adds to state-dict keys.

    Checkpoints must always store clean keys so a checkpoint saved from a
    compiled model still loads into a plain ``ChessNet`` (and vice versa the
    next run compiles *after* loading). Non-compiled dicts pass through.
    """
    if state_dict and all(key.startswith("_orig_mod.") for key in state_dict):
        return {key[len("_orig_mod.") :]: value for key, value in state_dict.items()}
    return state_dict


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
        memory_format: str | None = None,
        cpu_bf16: bool = False,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.train_config = train_config or TrainConfig()
        self.device = resolve_device(device)
        if self.device.type == "cuda":
            # TF32 tensor cores + cuDNN autotuning for the fixed-shape 8x8
            # convolutions. This process may also host the inference server
            # (orchestrator), which benefits equally. CPU path is untouched.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        # Explicit constructor argument wins; otherwise the train config's
        # memory_format (validated in TrainConfig) applies.
        effective_memory_format = memory_format or str(
            getattr(self.train_config, "memory_format", "contiguous") or "contiguous"
        )
        if effective_memory_format not in ("contiguous", "channels_last"):
            raise ValueError(
                f"memory_format must be 'contiguous' or 'channels_last', got {effective_memory_format!r}"
            )
        self.memory_format = effective_memory_format
        self.use_channels_last = effective_memory_format == "channels_last"
        if model is not None:
            self.model = model
        else:
            self.model = build_model(self.model_config)
        self.model.to(self.device)
        if self.use_channels_last:
            self.model.to(memory_format=torch.channels_last)
        self.compiled_model = False
        if bool(getattr(self.train_config, "compile_model", False)) and self.device.type == "cuda":
            # Verify compilation with a real-shape warmup forward/backward
            # now (construction time), not mid-training: Inductor/Triton
            # failures, when they happen, must fall back to eager before the
            # first optimizer step. Checkpoints keep clean keys via
            # _strip/_adapt helpers around _orig_mod.
            try:
                compiled = torch.compile(self.model, mode="default")
                planes = int(getattr(self.model, "input_planes", INPUT_PLANES))
                warmup_batch = max(1, int(self.train_config.batch_size))
                dummy = torch.zeros(
                    warmup_batch, planes, 8, 8, device=self.device, dtype=torch.float32
                )
                if self.use_channels_last:
                    dummy = dummy.contiguous(memory_format=torch.channels_last)
                output = compiled(dummy)
                warmup_loss = output.base_logits.float().mean() + output.wdl_logits.float().mean()
                warmup_loss.backward()
                self.model.zero_grad(set_to_none=True)
                del dummy, output, warmup_loss
                self.model = compiled  # type: ignore[assignment]
                self.compiled_model = True
            except Exception as error:  # noqa: BLE001 - eager fallback is always available
                self.model.zero_grad(set_to_none=True)
                print(f"torch.compile unavailable ({type(error).__name__}: {error}); using eager training")
        self.numpy_rng = (
            numpy_rng if numpy_rng is not None else make_rng(0 if seed is None else int(seed))
        )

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
        optimizer_name = str(self.train_config.optimizer).lower()
        if optimizer_name == "sgd":
            # torch.optim.SGD weight_decay is coupled L2 (added to the grad),
            # not decoupled decay -- see AdamW below for the decoupled kind.
            try:
                self.optimizer: torch.optim.Optimizer = torch.optim.SGD(
                    param_groups,
                    lr=self.train_config.lr_max,
                    momentum=self.train_config.momentum,
                    nesterov=bool(self.train_config.nesterov),
                    foreach=True,
                )
            except TypeError:  # pragma: no cover - older PyTorch fallback
                self.optimizer = torch.optim.SGD(
                    param_groups,
                    lr=self.train_config.lr_max,
                    momentum=self.train_config.momentum,
                    nesterov=bool(self.train_config.nesterov),
                )
        elif optimizer_name == "adamw":
            try:
                self.optimizer = torch.optim.AdamW(
                    param_groups,
                    lr=self.train_config.lr_max,
                    betas=(float(self.train_config.adam_beta1), float(self.train_config.adam_beta2)),
                    eps=float(self.train_config.adam_eps),
                    foreach=True,
                )
            except TypeError:  # pragma: no cover - older PyTorch fallback
                self.optimizer = torch.optim.AdamW(
                    param_groups,
                    lr=self.train_config.lr_max,
                    betas=(float(self.train_config.adam_beta1), float(self.train_config.adam_beta2)),
                    eps=float(self.train_config.adam_eps),
                )
        else:
            raise ValueError(f"unknown optimizer {self.train_config.optimizer!r}; expected 'sgd' or 'adamw'")

        self.use_amp = bool(self.train_config.amp and self.device.type == "cuda")
        self.use_cpu_bf16 = bool(cpu_bf16 and self.device.type == "cpu")
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        else:  # pragma: no cover - older PyTorch fallback
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.global_step = 0
        # Attempts skipped by AMP overflow (inf/nan). These never advance
        # global_step or the LR schedule; persisted in checkpoints.
        self.amp_skipped_steps = 0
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

    def _reapply_optimizer_config(self) -> None:
        """Re-impose the current train config on optimizer param groups.

        ``optimizer.load_state_dict`` restores hyperparameters saved in the
        checkpoint; without this, a changed momentum/weight-decay/nesterov
        in the session config would be silently ignored (only LR was
        reapplied). Weight decay stays on the ``ndim >= 2`` group only.
        """
        cfg = self.train_config
        for index, group in enumerate(self.optimizer.param_groups):
            group["weight_decay"] = float(cfg.weight_decay) if index == 0 else 0.0
            if "momentum" in group:
                group["momentum"] = float(cfg.momentum)
            if "nesterov" in group:
                group["nesterov"] = bool(cfg.nesterov)
            if "betas" in group:
                group["betas"] = (float(cfg.adam_beta1), float(cfg.adam_beta2))
            if "eps" in group:
                group["eps"] = float(cfg.adam_eps)
        self._apply_lr()

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        if self.use_cpu_bf16:
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # -------------------------------------------------------------------- losses
    @staticmethod
    def blended_wdl_targets(
        value: torch.Tensor,
        root_q: torch.Tensor,
        q_value_ratio: float,
    ) -> torch.Tensor:
        """Soft WDL targets blending outcome with the search root value.

        ``value`` is the stored outcome per row in {-1, 0, +1} (side-to-move
        perspective); ``root_q`` is the search root mean value for the same
        position, also side-to-move perspective, in [-1, 1] (NaN = missing,
        that row falls back to the outcome one-hot). Returns (B, 3) targets
        in the model's [loss, draw, win] logit order:

            t = (1 - r) * onehot(outcome) + r * WDL(root_q),
            WDL(q) = (max(-q, 0), 1 - |q|, max(q, 0))

        with r = ``q_value_ratio`` (CrazyAra's RL runs used r = 0.15: mostly
        the Monte-Carlo game outcome, a little bootstrapped search value).
        r = 0 returns the plain outcome one-hot, i.e. the legacy hard
        cross-entropy loss below is recovered exactly.
        """
        ratio = float(q_value_ratio)
        if not (math.isfinite(ratio) and 0.0 <= ratio <= 1.0):
            raise ValueError("q_value_ratio must be finite and in [0, 1]")
        target_class = (value.long() + 1).clamp(0, 2)
        outcome = F.one_hot(target_class, num_classes=3).float()
        if ratio == 0.0:
            return outcome
        q = root_q.float().to(outcome.device)
        if q.shape != value.shape:
            raise ValueError(
                f"root_q shape {tuple(q.shape)} must match value shape {tuple(value.shape)}"
            )
        finite = torch.isfinite(q)
        q = torch.nan_to_num(q, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        q_wdl = torch.stack(
            [(-q).clamp_min(0.0), 1.0 - q.abs(), q.clamp_min(0.0)], dim=-1
        )
        row_ratio = ratio * finite.float().unsqueeze(-1)
        return (1.0 - row_ratio) * outcome + row_ratio * q_wdl

    @staticmethod
    def compute_losses(
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        policy_index: torch.Tensor,
        policy_probability: torch.Tensor,
        value: torch.Tensor,
        *,
        legal_move_index: torch.Tensor,
        legal_move_count: torch.Tensor,
        flags: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
        policy_weight: float = 1.0,
        value_weight: float = 1.0,
        adjudicated_value_weight: float = 0.0,
        sl_value_weight: float = 1.0,
        root_q: torch.Tensor | None = None,
        q_value_ratio: float = 0.0,
        compute_diagnostics: bool = True,
    ) -> dict[str, torch.Tensor]:
        base_logits, promo_bias, wdl_logits = output
        base_logits = base_logits.float()
        promo_bias = promo_bias.float()
        wdl_logits = wdl_logits.float()

        legal_idx_full = legal_move_index.long()
        legal_count = legal_move_count.long()
        if legal_idx_full.ndim != 2 or legal_count.ndim != 1 or legal_idx_full.shape[0] != legal_count.shape[0]:
            raise ValueError("legal_move_index must be (B, max_legal) and legal_move_count (B,)")

        # Dynamically trim the legal dimension to the batch's actual max legal
        # count (real chess averages ~33 vs 256 padded slots) -- exact math.
        max_legal = int(legal_count.max().item()) if legal_count.numel() else 1
        max_legal = max(1, min(max_legal, int(legal_idx_full.shape[1])))
        legal_idx = legal_idx_full[:, :max_legal]

        slot_positions = torch.arange(max_legal, device=legal_idx.device).unsqueeze(0)
        legal_valid = (
            (slot_positions < legal_count.unsqueeze(1))
            & (legal_idx >= 0)
            & (legal_idx <= MAX_POLICY_INDEX)
        )
        safe_legal_idx = torch.where(legal_valid, legal_idx, torch.zeros_like(legal_idx))

        target_idx_full = policy_index.long()
        target_valid_full = (target_idx_full >= 0) & (target_idx_full <= MAX_POLICY_INDEX)
        # Dynamically trim sparse target width k (one-hot SL -> max_k == 1).
        if target_valid_full.any():
            any_per_col = target_valid_full.any(dim=0)
            max_k = int(torch.nonzero(any_per_col, as_tuple=False)[-1].item()) + 1
        else:
            max_k = 1
        target_idx = target_idx_full[:, :max_k]
        target_valid = target_valid_full[:, :max_k]
        safe_target_idx = torch.where(target_valid, target_idx, torch.zeros_like(target_idx))

        action_logits = gather_action_logits(base_logits, promo_bias, safe_legal_idx)
        action_logits = action_logits.masked_fill(~legal_valid, float("-inf"))
        log_probs = F.log_softmax(action_logits, dim=-1)
        log_probs = torch.nan_to_num(log_probs, nan=0.0, neginf=0.0, posinf=0.0)
        log_probs = log_probs.masked_fill(~legal_valid, 0.0)

        if max_k == 1:
            # One-hot fast path (standard PGN / top-1 engine SL): avoids the
            # (B, 32, 256) broadcast and bmm completely.
            match_2d = (
                (safe_target_idx == legal_idx)
                & target_valid
                & legal_valid
            )
            matched_any = match_2d.any(dim=-1)
            raw_p0 = policy_probability[:, :1].float().masked_fill(~target_valid, 0.0).clamp_min(0.0)
            has_pos_p0 = raw_p0.squeeze(-1) > 0.0
            has_target = (matched_any & has_pos_p0).unsqueeze(-1)
            targets = torch.where(
                has_target,
                match_2d.to(log_probs.dtype),
                torch.zeros_like(log_probs),
            )
            policy_loss = -(targets * log_probs).sum(dim=-1).mean()
        else:
            raw_targets = policy_probability[:, :max_k].float().masked_fill(~target_valid, 0.0).clamp_min(0.0)
            target_sum = raw_targets.sum(dim=-1, keepdim=True)
            normalized_targets = raw_targets / target_sum.clamp_min(1e-12)
            match = (
                (safe_target_idx[:, :, None] == legal_idx[:, None, :])
                & target_valid[:, :, None]
                & legal_valid[:, None, :]
            ).to(normalized_targets.dtype)
            targets = torch.bmm(normalized_targets.unsqueeze(1), match).squeeze(1)
            matched_sum = targets.sum(dim=-1, keepdim=True)
            has_target = matched_sum > 0.0
            targets = torch.where(
                has_target,
                targets / matched_sum.clamp_min(1e-12),
                torch.zeros_like(targets),
            )
            policy_loss = -(targets * log_probs).sum(dim=-1).mean()

        with torch.no_grad():
            top1_matches = action_logits.argmax(dim=-1) == targets.argmax(dim=-1)
            top1_valid = has_target.squeeze(-1) & legal_valid.any(dim=-1)
            policy_top1 = (top1_matches & top1_valid).float().mean()
            if compute_diagnostics:
                if max_k == 1:
                    target_entropy = log_probs.new_zeros(())
                else:
                    target_entropy = -(
                        targets * torch.log(targets.clamp_min(1e-12))
                    ).sum(dim=-1).mean()
                # Reuse log_probs.exp() instead of running a second softmax.
                predicted = log_probs.exp().masked_fill(~legal_valid, 0.0)
                policy_confidence = predicted.max(dim=-1).values.mean()
                predicted_entropy = -(predicted * log_probs).sum(dim=-1)
                policy_entropy = predicted_entropy.clamp_min(0.0).mean()
                outside_target = predicted * (targets <= 0.0).to(predicted.dtype)
                policy_mass_outside_target = outside_target.sum(dim=-1).mean()

        target_class = (value.long() + 1).clamp(0, 2)
        if not (math.isfinite(float(q_value_ratio)) and 0.0 <= float(q_value_ratio) <= 1.0):
            raise ValueError("q_value_ratio must be finite and in [0, 1]")
        if root_q is not None and float(q_value_ratio) > 0.0:
            # Soft-target CE against the Q-blended WDL target (see
            # blended_wdl_targets); row weighting/normalisation below is
            # unchanged, and value_accuracy still scores the hard outcome.
            value_target = Trainer.blended_wdl_targets(value, root_q, q_value_ratio)
            per_row_value = -(
                value_target * F.log_softmax(wdl_logits, dim=-1)
            ).sum(dim=-1)
        else:
            per_row_value = F.cross_entropy(wdl_logits, target_class, reduction="none")
        if flags is not None:
            adjudicated = (flags.long() & 2) != 0
            adjudicated_weight = torch.full_like(per_row_value, float(adjudicated_value_weight))
            value_row_weights = torch.where(adjudicated, adjudicated_weight, torch.ones_like(per_row_value))
        else:
            value_row_weights = torch.ones_like(per_row_value)
        if source is not None:
            # RL v3 (§6.3): SL-reservoir rows (source 1=sl-general,
            # 2=sl-targeted) train policy only when sl_value_weight=0 — the
            # value head learns exclusively from terminal ±1/0 RL outcomes.
            # The existing value_weight_sum normalisation (clamped >= 1e-12)
            # keeps an all-SL batch at a finite 0.0 value loss, never NaN.
            if not (math.isfinite(float(sl_value_weight)) and 0.0 <= float(sl_value_weight) <= 1.0):
                raise ValueError("sl_value_weight must be in [0, 1]")
            source_long = source.long()
            if source_long.shape != per_row_value.shape:
                raise ValueError("source must be (B,) matching value")
            if bool(((source_long < 0) | (source_long > 2)).any()):
                raise ValueError("source values must be in {0=rl, 1=sl-general, 2=sl-targeted}")
            is_sl = source_long >= 1
            value_row_weights = value_row_weights * torch.where(
                is_sl,
                torch.full_like(value_row_weights, float(sl_value_weight)),
                torch.ones_like(value_row_weights),
            )
        value_weight_sum = value_row_weights.sum()
        value_loss = (per_row_value * value_row_weights).sum() / value_weight_sum.clamp_min(1e-12)
        with torch.no_grad():
            value_correct = (wdl_logits.argmax(dim=-1) == target_class).float()
            value_accuracy = (value_correct * value_row_weights).sum() / value_weight_sum.clamp_min(1e-12)

        total_loss = policy_weight * policy_loss + value_weight * value_loss
        out: dict[str, torch.Tensor] = {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "weighted_policy_loss": policy_weight * policy_loss,
            "value_loss": value_loss,
            "weighted_value_loss": value_weight * value_loss,
            "value_accuracy": value_accuracy,
            "policy_top1_accuracy": policy_top1,
        }
        if compute_diagnostics:
            out["policy_confidence"] = policy_confidence
            out["policy_entropy"] = policy_entropy
            out["policy_target_entropy"] = target_entropy
            out["policy_mass_outside_target"] = policy_mass_outside_target
        return out

    # ------------------------------------------------------------------- training
    def _batch_tensors(self, batch: dict[str, np.ndarray]) -> dict[str, Any]:
        flags_arr = batch.get("flags")
        planes = torch.from_numpy(np.ascontiguousarray(batch["planes"], dtype=np.float32)).to(self.device)
        if self.use_channels_last:
            planes = planes.contiguous(memory_format=torch.channels_last)
        return {
            "planes": planes,
            "policy_index": torch.from_numpy(np.ascontiguousarray(batch["policy_index"], dtype=np.int64)).to(self.device),
            "policy_probability": torch.from_numpy(
                np.ascontiguousarray(batch["policy_probability"], dtype=np.float32)
            ).to(self.device),
            "legal_move_count": torch.from_numpy(
                np.ascontiguousarray(batch["legal_move_count"], dtype=np.int64)
            ).to(self.device),
            "legal_move_index": torch.from_numpy(
                np.ascontiguousarray(batch["legal_move_index"], dtype=np.int64)
            ).to(self.device),
            "flags": (
                torch.from_numpy(np.ascontiguousarray(flags_arr, dtype=np.int64)).to(self.device)
                if flags_arr is not None
                else None
            ),
            "source": (
                torch.from_numpy(np.ascontiguousarray(batch["source"], dtype=np.int64)).to(self.device)
                if batch.get("source") is not None
                else None
            ),
            "value": torch.from_numpy(np.ascontiguousarray(batch["value"], dtype=np.int64)).to(self.device),
            "root_q": (
                torch.from_numpy(np.ascontiguousarray(batch["root_q"], dtype=np.float32)).to(self.device)
                if batch.get("root_q") is not None
                else None
            ),
        }

    def _forward_losses(
        self, tensors: dict[str, Any], *, compute_diagnostics: bool = True
    ) -> dict[str, torch.Tensor]:
        cfg = self.train_config
        with self._autocast():
            output = self.model(tensors["planes"])
            return self.compute_losses(
                output,
                tensors["policy_index"],
                tensors["policy_probability"],
                tensors["value"],
                legal_move_index=tensors["legal_move_index"],
                legal_move_count=tensors["legal_move_count"],
                flags=tensors["flags"],
                source=tensors.get("source"),
                policy_weight=cfg.policy_weight,
                value_weight=cfg.value_weight,
                adjudicated_value_weight=cfg.adjudicated_value_weight,
                sl_value_weight=float(getattr(cfg, "sl_value_weight", 1.0)),
                root_q=tensors.get("root_q"),
                q_value_ratio=float(getattr(cfg, "q_value_ratio", 0.0)),
                compute_diagnostics=compute_diagnostics,
            )

    @staticmethod
    def _aux_metrics(batch: dict[str, np.ndarray]) -> dict[str, float]:
        aux: dict[str, float] = {}
        flags_arr = batch.get("flags")
        if flags_arr is not None:
            flags_np = np.asarray(flags_arr, dtype=np.int64)
            aux["adjudicated_fraction"] = float(np.mean((flags_np & 2) != 0)) if flags_np.size else 0.0
        if "generation" in batch:
            generations = np.asarray(batch["generation"], dtype=np.float64)
            if generations.size:
                aux["replay_generation_mean"] = float(generations.mean())
                aux["replay_generation_min"] = float(generations.min())
                aux["replay_generation_max"] = float(generations.max())
        if batch.get("source") is not None:
            sources = np.asarray(batch["source"], dtype=np.int64)
            if sources.size:
                aux["sl_fraction"] = float(np.mean(sources >= 1))
        planes_arr = batch.get("planes")
        if planes_arr is not None:
            planes_np = np.asarray(planes_arr)
            # Guard for the plane-17/18/19 unmasking (§4.3): the share of
            # rows whose history planes are actually active in this batch.
            # Only meaningful for the 20-plane featureset.
            if planes_np.ndim == 4 and planes_np.shape[1] == 20 and planes_np.shape[0] > 0:
                history_planes = planes_np[:, 17:20]
                aux["history_plane_nonzero_fraction"] = float(
                    np.mean(np.any(history_planes != 0, axis=(1, 2, 3)))
                )
        return aux

    def _stacked_loss_values(
        self, losses: dict[str, torch.Tensor]
    ) -> tuple[list[str], list[float]]:
        """All loss scalars in ONE stacked host transfer (raw, unclamped).

        Per-tensor ``float(t.detach().cpu())`` calls (~10 per step) each
        forced a full device synchronization and stalled the GPU pipeline.
        """
        keys = list(losses.keys())
        if not keys:
            return keys, []
        stacked = torch.stack([losses[key].detach().float().reshape(()) for key in keys])
        return keys, [float(v) for v in stacked.cpu().tolist()]

    def _finite_metrics(self, losses: dict[str, torch.Tensor]) -> dict[str, float]:
        keys, values = self._stacked_loss_values(losses)
        return {
            key: (float(value) if math.isfinite(value) else 0.0)
            for key, value in zip(keys, values)
        }

    def _register_skipped_step(
        self,
        lr_used: float,
        losses: dict[str, torch.Tensor],
        reason_metrics: dict[str, float] | None = None,
        loss_metrics: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Record an AMP-overflow skip: no global_step/history advance."""
        self.amp_skipped_steps += 1
        metrics: dict[str, float] = {
            "step": float(self.global_step),
            "lr": float(lr_used),
            "grad_norm": 0.0,
            "optimizer_stepped": 0.0,
            "amp_skipped": 1.0,
            "policy_weight_used": float(self.train_config.policy_weight),
            "value_weight_used": float(self.train_config.value_weight),
        }
        metrics.update(loss_metrics if loss_metrics is not None else self._finite_metrics(losses))
        if reason_metrics:
            metrics.update(reason_metrics)
        metrics.update({k: v for k, v in (reason_metrics or {}).items() if math.isfinite(v)})
        if "grad_norm" in metrics and not math.isfinite(metrics["grad_norm"]):
            metrics["grad_norm"] = 0.0
        return metrics

    def _clip_and_step(self) -> tuple[bool, float]:
        """Unscale, clip, and step; ``False`` iff the optimizer step was skipped.

        With AMP, ``GradScaler.unscale_`` may flag inf/nan and ``scaler.step``
        skips the update; ``scaler.update`` must still run so the scale backs
        off (otherwise every following attempt keeps overflowing at the same
        scale). Non-AMP non-finite gradients are skipped directly.
        """
        cfg = self.train_config
        self.scaler.unscale_(self.optimizer)
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        grad_norm = (
            float(grad_norm_tensor.detach().cpu())
            if isinstance(grad_norm_tensor, torch.Tensor)
            else float(grad_norm_tensor)
        )
        scale_before = float(self.scaler.get_scale()) if self.use_amp else 1.0
        if not self.use_amp and not math.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return False, grad_norm
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.use_amp:
            scale_after = float(self.scaler.get_scale())
            if scale_after < scale_before or not math.isfinite(grad_norm):
                # GradScaler skipped the update (inf/nan) and backed off its
                # scale; leave the optimizer unchanged for the retry.
                self.optimizer.zero_grad(set_to_none=True)
                return False, grad_norm
        return True, grad_norm

    def _finish_successful_step(
        self, lr_used: float, grad_norm: float, loss_metrics: dict[str, float], aux: dict[str, float]
    ) -> dict[str, float]:
        self.global_step += 1
        metrics: dict[str, float] = {
            "step": float(self.global_step),
            "lr": float(lr_used),
            "grad_norm": float(grad_norm) if math.isfinite(float(grad_norm)) else 0.0,
            "optimizer_stepped": 1.0,
            "amp_skipped": 0.0,
            "policy_weight_used": float(self.train_config.policy_weight),
            "value_weight_used": float(self.train_config.value_weight),
        }
        metrics.update(loss_metrics)
        metrics.update(aux)
        self._apply_lr()
        self.history.append(metrics)
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
        return metrics

    def train_step(
        self, batch: dict[str, np.ndarray], *, compute_diagnostics: bool = True
    ) -> dict[str, float]:
        """Run one micro-batch as a single optimizer step.

        Gradient accumulation (``gradient_accumulation_steps > 1``) is
        handled by :meth:`train_steps`, which calls the internal helpers
        per micro-batch; a direct ``train_step`` call always steps once.
        AMP-overflow attempts return ``optimizer_stepped=0`` metrics without
        advancing ``global_step`` and are not added to ``history``.
        """
        tensors = self._batch_tensors(batch)
        lr_used = self._apply_lr()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = self._forward_losses(tensors, compute_diagnostics=compute_diagnostics)
        # One stacked transfer serves both the finite check (raw values) and
        # the recorded metrics (non-finite clamped to 0), replacing the
        # former ~11 synchronizing copies per step.
        keys, raw_values = self._stacked_loss_values(losses)
        raw_by_key = dict(zip(keys, raw_values))
        loss_metrics = {
            key: (value if math.isfinite(value) else 0.0) for key, value in raw_by_key.items()
        }
        if not math.isfinite(raw_by_key.get("total_loss", float("nan"))):
            self.optimizer.zero_grad(set_to_none=True)
            return self._register_skipped_step(
                lr_used, losses, self._aux_metrics(batch), loss_metrics=loss_metrics
            )
        self.scaler.scale(losses["total_loss"]).backward()
        stepped, grad_norm = self._clip_and_step()
        if not stepped:
            return self._register_skipped_step(
                lr_used, losses, self._aux_metrics(batch), loss_metrics=loss_metrics
            )
        return self._finish_successful_step(
            lr_used, grad_norm, loss_metrics, self._aux_metrics(batch)
        )

    @torch.no_grad()
    def evaluate_step(
        self, batch: dict[str, np.ndarray], *, compute_diagnostics: bool = True
    ) -> dict[str, float]:
        """Evaluate one batch in eval mode without touching optimizer or step."""
        self.model.eval()
        tensors = self._batch_tensors(batch)
        losses = self._forward_losses(tensors, compute_diagnostics=compute_diagnostics)
        return self._finite_metrics(losses)

    def train_steps(
        self, replay, steps: int, *, batch_size: int | None = None, should_stop=None
    ) -> list[dict[str, float]]:
        """Run up to ``steps`` *successful* optimizer updates from ``replay``.

        Returns metrics for successful steps only. AMP-overflow attempts
        increment ``amp_skipped_steps`` (see that counter / the checkpoint)
        and are retried with a fresh batch, bounded by a generous attempt
        cap so a permanently-inf loss cannot loop forever. With
        ``gradient_accumulation_steps = k > 1`` each optimizer step
        consumes ``k`` micro-batches (loss scaled by ``1/k``).
        """
        size = int(batch_size or self.train_config.batch_size)
        accum = max(1, int(self.train_config.gradient_accumulation_steps))
        target = max(0, int(steps))
        results: list[dict[str, float]] = []
        if target == 0:
            return results
        max_micro_attempts = target * accum * 3 + accum
        micro_attempts = 0
        while len(results) < target and micro_attempts < max_micro_attempts:
            if should_stop is not None and should_stop():
                break
            if accum == 1:
                batch = replay.sample_batch(size, rng=self.numpy_rng)
                micro_attempts += 1
                metrics = self.train_step(batch)
                if metrics.get("optimizer_stepped"):
                    results.append(metrics)
                continue

            # Gradient accumulation path.
            lr_used = self._apply_lr()
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses: list[dict[str, float]] = []
            micro_aux: list[dict[str, float]] = []
            aborted = False
            for _ in range(accum):
                if should_stop is not None and should_stop():
                    aborted = True
                    break
                batch = replay.sample_batch(size, rng=self.numpy_rng)
                micro_attempts += 1
                tensors = self._batch_tensors(batch)
                losses = self._forward_losses(tensors)
                if not math.isfinite(float(losses["total_loss"].detach().cpu())):
                    self.optimizer.zero_grad(set_to_none=True)
                    self._register_skipped_step(lr_used, losses, self._aux_metrics(batch))
                    aborted = True
                    break
                self.scaler.scale(losses["total_loss"] / float(accum)).backward()
                micro_losses.append(self._finite_metrics(losses))
                micro_aux.append(self._aux_metrics(batch))
            if aborted or not micro_losses:
                self.optimizer.zero_grad(set_to_none=True)
                continue
            stepped, grad_norm = self._clip_and_step()
            if not stepped:
                merged_losses = {
                    key: float(sum(item[key] for item in micro_losses) / len(micro_losses))
                    for key in micro_losses[0]
                }
                self.amp_skipped_steps += 1
                continue
            merged_losses = {
                key: float(sum(item[key] for item in micro_losses) / len(micro_losses))
                for key in micro_losses[0]
            }
            merged_aux: dict[str, float] = {}
            for key in micro_aux[0]:
                values = [item[key] for item in micro_aux if key in item]
                if values:
                    merged_aux[key] = float(sum(values) / len(values))
                    if key == "replay_generation_min":
                        merged_aux[key] = float(min(values))
                    elif key == "replay_generation_max":
                        merged_aux[key] = float(max(values))
            metrics = self._finish_successful_step(lr_used, grad_norm, merged_losses, merged_aux)
            metrics["accumulation_steps"] = float(accum)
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
        merged_extra = dict(extra or {})
        # Metadata contract (§4.3): checkpoints record their inference-time
        # plane mask so serving can prefer it over the legacy filename rule.
        # Caller-supplied values win; legacy callers get the config default.
        merged_extra.setdefault(
            "inference_zero_planes",
            [int(p) for p in getattr(self.train_config, "inference_zero_planes", ()) or ()],
        )
        payload: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "code_version": CODE_VERSION,
            "torch_version": torch.__version__,
            "amp_skipped_steps": int(self.amp_skipped_steps),
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "model_state": _strip_orig_mod_prefix(self.model.state_dict()),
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
            "extra": merged_extra,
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
            "code_version": CODE_VERSION,
            "path": str(target),
            "generation": int(generation),
            "global_step": int(self.global_step),
            "amp_skipped_steps": int(self.amp_skipped_steps),
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "num_parameters": self.num_parameters,
            "extra": merged_extra,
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
        saved_model_config_raw = payload.get("model_config", {})
        # Normalise through ModelConfig so checkpoints written before a
        # field was added (e.g. use_se) compare equal to current defaults.
        try:
            saved_model_config = ModelConfig.from_dict(saved_model_config_raw).to_dict()
        except Exception:
            saved_model_config = saved_model_config_raw  # type: ignore[assignment]
        if strict_config and saved_model_config != self.model_config.to_dict():
            raise ValueError(
                "checkpoint model_config does not match current config: "
                f"saved={saved_model_config} current={self.model_config.to_dict()}"
            )
        # Validate the optimizer-relevant train config, not just the model
        # config: silently inheriting saved momentum/weight-decay/etc. (or
        # a saved optimizer type) from optimizer_state would defeat config
        # changes. Sampling/session fields may differ and are retuned live.
        saved_train_config = payload.get("train_config", {}) or {}
        if strict_config and saved_train_config:
            normalized_saved_train = TrainConfig.from_dict(saved_train_config).to_dict()
            mismatches = {
                field_name: (normalized_saved_train.get(field_name), self.train_config.to_dict().get(field_name))
                for field_name in OPTIMIZER_CONFIG_FIELDS
                if normalized_saved_train.get(field_name) != self.train_config.to_dict().get(field_name)
            }
            if mismatches:
                raise ValueError(
                    "checkpoint train_config optimizer fields do not match current config: "
                    f"{mismatches} (saved, current); retune sampling fields only, or start a fresh run"
                )
        self.model.load_state_dict(_adapt_state_dict_for_model(self.model, payload["model_state"]), strict=True)
        self.model.to(self.device)
        if self.use_channels_last:
            self.model.to(memory_format=torch.channels_last)
        if load_optimizer and payload.get("optimizer_state") is not None:
            try:
                self.optimizer.load_state_dict(payload["optimizer_state"])
            except (ValueError, RuntimeError):
                if strict_config:
                    raise
                # Non-strict load (e.g. switching sgd<->adamw for an A/B):
                # keep the freshly constructed optimizer for the new config.
                self._reapply_optimizer_config()
            for state in self.optimizer.state.values():
                for key, value in list(state.items()):
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(self.device)
            # Reapply current hyperparameters over whatever load_state_dict
            # restored, so the session config is authoritative.
            self._reapply_optimizer_config()
        if payload.get("scaler_state"):
            try:
                self.scaler.load_state_dict(payload["scaler_state"])
            except (RuntimeError, ValueError):
                pass
        self.global_step = int(payload.get("global_step", 0))
        self.amp_skipped_steps = int(payload.get("amp_skipped_steps", 0))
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
            "code_version": payload.get("code_version"),
            "torch_version": payload.get("torch_version"),
            "generation": int(payload.get("generation", 0)),
            "global_step": self.global_step,
            "amp_skipped_steps": int(self.amp_skipped_steps),
            "model_config": saved_model_config,
            "train_config": payload.get("train_config", {}),
            "extra": payload.get("extra", {}),
        }

    def load_weights_only(
        self,
        path: str | os.PathLike[str],
        *,
        strict_model_config: bool = True,
        zero_input_planes: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Load only model weights from a checkpoint (e.g. SL -> RL warm-start).

        Keeps the freshly constructed optimizer, AMP scaler, RNG states,
        ``global_step = 0``, ``amp_skipped_steps = 0``, and LR schedule intact.

        ``zero_input_planes`` (RL v3 §4.3) zeroes the stem-weight slices for
        the given input planes after loading — for planes 17-19 this makes a
        warm-started SL checkpoint start exactly as if those planes were
        masked, then learn them from history-varying RL data. The default
        ``()`` preserves previous behaviour everywhere else.
        """
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
        saved_model_config_raw = payload.get("model_config", {})
        try:
            saved_model_config = ModelConfig.from_dict(saved_model_config_raw).to_dict()
        except Exception:
            saved_model_config = saved_model_config_raw  # type: ignore[assignment]
        if strict_model_config and saved_model_config != self.model_config.to_dict():
            raise ValueError(
                "init checkpoint model_config does not match current config: "
                f"saved={saved_model_config} current={self.model_config.to_dict()}"
            )
        self.model.load_state_dict(_adapt_state_dict_for_model(self.model, payload["model_state"]), strict=True)
        self.model.to(self.device)
        if self.use_channels_last:
            self.model.to(memory_format=torch.channels_last)
        if isinstance(zero_input_planes, (str, bytes)) or any(
            isinstance(p, bool) or not isinstance(p, int) for p in (zero_input_planes or ())
        ):
            raise ValueError("zero_input_planes entries must be ints")
        zeroed_planes = tuple(zero_input_planes or ())
        if zeroed_planes:
            stem_weight = self.model.stem.weight
            if stem_weight.ndim != 4:
                raise ValueError("model stem weight must be (out_ch, in_planes, kh, kw)")
            in_planes = int(stem_weight.shape[1])
            for plane in zeroed_planes:
                if not 0 <= plane < in_planes:
                    raise ValueError(f"zero_input_planes entry {plane} outside [0, {in_planes})")
            with torch.no_grad():
                for plane in zeroed_planes:
                    stem_weight[:, plane].zero_()
        self.global_step = 0
        self.amp_skipped_steps = 0
        self.history = []
        self._apply_lr()
        return {
            "format": payload["format"],
            "code_version": payload.get("code_version"),
            "torch_version": payload.get("torch_version"),
            "source_generation": int(payload.get("generation", 0)),
            "source_global_step": int(payload.get("global_step", 0)),
            "model_config": saved_model_config,
            "extra": payload.get("extra", {}),
            "zeroed_input_planes": [int(p) for p in zeroed_planes],
        }


def infer_input_planes(payload: dict[str, Any]) -> int:
    """Featureset width of a checkpoint payload.

    The stem weight shape is authoritative: checkpoints saved before
    ``ModelConfig.input_planes`` existed (e.g. legacy 56-plane SL models) do
    not record the field, but their first convolution still has
    ``in_channels`` planes.
    """
    state = payload.get("model_state") or {}
    stem = state.get("stem.weight") if isinstance(state, dict) else None
    if stem is not None and len(getattr(stem, "shape", ())) == 4:
        return int(stem.shape[1])
    return int((payload.get("model_config") or {}).get("input_planes", INPUT_PLANES))


def load_model_from_checkpoint(path: str | os.PathLike[str], device: str | torch.device = "cpu") -> ChessNet:
    """Build a fresh eval-mode network from a checkpoint (for the inference server).

    Works for both featuresets: a legacy 56-plane checkpoint builds a
    56-plane network, a current checkpoint builds a 20-plane network, so one
    inference server can hold an old and a new model at once.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
    config = ModelConfig.from_dict(payload["model_config"])
    inferred = infer_input_planes(payload)
    if config.input_planes != inferred:
        config = _dataclass_replace(config, input_planes=inferred)
    model = build_model(config)
    model.load_state_dict(_adapt_state_dict_for_model(model, payload["model_state"]), strict=True)
    resolved = resolve_device(device)
    model.to(resolved)
    if resolved.type == "cuda":
        # cuDNN prefers NHWC for these convolutions; CPU inference keeps the
        # default contiguous layout (measured equivalent there).
        model.to(memory_format=torch.channels_last)
    model.eval()
    return model


def read_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a {CHECKPOINT_FORMAT} checkpoint: {path}")
    input_planes = infer_input_planes(payload)
    try:
        featureset: str | None = featureset_for_planes(input_planes)
    except ValueError:
        featureset = None
    extra = payload.get("extra", {}) or {}
    # Convenience top-level mask (§4.3): present-but-empty means "explicitly
    # unmasked"; absent (legacy checkpoints) is None so callers can fall back
    # to the legacy filename/source rule.
    mask_value = extra.get("inference_zero_planes") if isinstance(extra, dict) else None
    return {
        "format": payload["format"],
        "code_version": payload.get("code_version"),
        "torch_version": payload.get("torch_version"),
        "generation": int(payload.get("generation", 0)),
        "global_step": int(payload.get("global_step", 0)),
        "amp_skipped_steps": int(payload.get("amp_skipped_steps", 0)),
        "model_config": payload.get("model_config", {}),
        "train_config": payload.get("train_config", {}),
        "extra": extra,
        "input_planes": input_planes,
        "featureset": featureset,
        "inference_zero_planes": (
            [int(p) for p in mask_value] if isinstance(mask_value, (list, tuple)) else None
        ),
    }
