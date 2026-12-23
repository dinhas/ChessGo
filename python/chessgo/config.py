"""Session configuration dataclasses, YAML loading and canonical config hashing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from .model import ModelConfig
from .trainer import TrainConfig


@dataclass
class SelfPlaySettings:
    workers: int = 1
    games_per_worker: int = 1
    # Games interleaved inside each C++ worker process via a coalescing
    # evaluator wrapper (1 = classic sequential one-game-at-a-time).
    concurrent_games: int = 1
    visits: int = 64
    # Intra-game leaves per MCTS batch; keep low (2-4 early) and let
    # concurrent games/workers fill GPU batches instead.
    batch_size: int = 4
    temperature_plies: int = 12
    temperature: float = 1.0
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    # First-play urgency: unvisited-child Q = parent_Q - fpu_reduction when
    # fpu_reduction > 0; otherwise fpu_value is the absolute unvisited Q
    # (0.0 preserves the historical neutral-Q behaviour).
    fpu_reduction: float = 0.15
    fpu_value: float = 0.0
    # Terminal mate values backed up in MCTS are scaled by
    # mate_discount**plies_from_root (1.0 = off; see MctsConfig).
    mate_discount: float = 0.99
    max_plies: int = 512
    timeout_seconds: float = 900.0


@dataclass
class EvalSettings:
    enabled: bool = True
    every_generations: int = 1
    # Promotion matches vs the champion use this visit budget; align it with
    # selfplay.visits in configs. screening_visits (0 = use visits) is a
    # cheaper budget used only for the vs-random sanity/screening block,
    # whose result never promotes anyone.
    visits: int = 32
    screening_visits: int = 0
    batch_size: int = 4
    c_puct: float = 1.5
    max_plies: int = 256
    opening_plies: int = 4
    seed: int = 9001
    games_vs_random: int = 20
    games_vs_champion: int = 20
    promote_method: str = "sprt"
    promote_score: float = 0.55
    promote_min_games: int = 16
    promote_alpha: float = 0.05
    promote_beta: float = 0.05
    fpu_reduction: float = 0.15
    fpu_value: float = 0.0
    mate_discount: float = 0.99
    timeout_seconds: float = 900.0


@dataclass
class StateSettings:
    backend: str = "local"
    local_dir: str = "state"
    hf_repo: str = ""
    hf_repo_type: str = "dataset"
    max_replay_positions: int = 2_000_000
    verify_restore: bool = True


@dataclass
class SessionConfig:
    name: str = "mini_smoke"
    seed: int = 1234
    max_generations: int = 2
    max_minutes: float = 2.0
    finalize_reserve_seconds: float = 20.0
    publish_every_generations: int = 1
    publish_every_minutes: float = 15.0
    publish_only_at_end: bool = False
    trainer_device: str = "auto"
    inference_device: str = "auto"
    inference_amp: bool = True
    max_forward_batch: int = 512
    coalesce_ms: float = 0.5
    state: StateSettings = field(default_factory=StateSettings)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    selfplay: SelfPlaySettings = field(default_factory=SelfPlaySettings)
    eval: EvalSettings = field(default_factory=EvalSettings)


_NESTED_TYPES: dict[str, type] = {
    "state": StateSettings,
    "model": ModelConfig,
    "train": TrainConfig,
    "selfplay": SelfPlaySettings,
    "eval": EvalSettings,
}


def _build_dataclass(cls: type, data: dict[str, Any], path: str) -> Any:
    fields = {item.name: item for item in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ValueError(f"unknown config key(s) at {path}: {unknown}")
    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, raw in data.items():
        key_path = f"{path}.{name}" if path else name
        expected = type_hints.get(name)
        if name in _NESTED_TYPES and expected is _NESTED_TYPES[name]:
            if not isinstance(raw, dict):
                raise ValueError(f"{key_path} must be a mapping")
            kwargs[name] = _build_dataclass(_NESTED_TYPES[name], raw, key_path)
            continue
        if expected is bool:
            if not isinstance(raw, bool):
                raise ValueError(f"{key_path} must be a boolean")
            kwargs[name] = raw
        elif expected is int:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"{key_path} must be an integer")
            kwargs[name] = raw
        elif expected is float:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"{key_path} must be a number")
            kwargs[name] = float(raw)
        elif expected is str:
            if not isinstance(raw, str):
                raise ValueError(f"{key_path} must be a string")
            kwargs[name] = raw
        else:
            kwargs[name] = raw
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any] | None) -> SessionConfig:
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    data = dict(data)
    eval_data = data.get("eval")
    if isinstance(eval_data, dict):
        eval_data = dict(eval_data)
        # Accept SPRT-style aliases for the promotion SPRT error bounds while
        # keeping one canonical field pair in serialized configs.
        for alias, canonical in (("sprt_alpha", "promote_alpha"), ("sprt_beta", "promote_beta")):
            if alias in eval_data:
                if canonical in eval_data and eval_data[canonical] != eval_data[alias]:
                    raise ValueError(f"conflicting eval.{canonical} and eval.{alias}")
                eval_data[canonical] = eval_data.pop(alias)
        data["eval"] = eval_data
    config = _build_dataclass(SessionConfig, data, "")
    validate_config(config)
    return config


def config_to_dict(config: SessionConfig) -> dict[str, Any]:
    return dataclasses.asdict(config)


def config_hash(config: SessionConfig) -> str:
    canonical = json.dumps(config_to_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def apply_overrides(config: SessionConfig, overrides: dict[str, Any]) -> SessionConfig:
    """Apply dotted-path overrides (e.g. ``{"selfplay.visits": 16}``) and revalidate."""
    data = config_to_dict(config)
    for dotted, value in overrides.items():
        if value is None:
            continue
        parts = dotted.split(".")
        target: dict[str, Any] = data
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"unknown config path: {dotted}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"unknown config path: {dotted}")
        target[parts[-1]] = value
    return config_from_dict(data)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SessionConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
        loaded = yaml.safe_load(text)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config file {path} must contain a YAML mapping")
        raw = loaded
    config = config_from_dict(raw)
    if overrides:
        config = apply_overrides(config, overrides)
    return config


def validate_config(config: SessionConfig) -> None:
    sp = config.selfplay
    ev = config.eval
    tr = config.train
    md = config.model
    st = config.state

    if not config.name:
        raise ValueError("name must be non-empty")
    if config.max_generations < 1:
        raise ValueError("max_generations must be >= 1")
    if config.max_minutes <= 0:
        raise ValueError("max_minutes must be > 0")
    if config.finalize_reserve_seconds < 0:
        raise ValueError("finalize_reserve_seconds must be >= 0")
    if config.finalize_reserve_seconds >= config.max_minutes * 60.0:
        raise ValueError("finalize_reserve_seconds must be smaller than max_minutes * 60")
    if config.publish_every_generations < 1:
        raise ValueError("publish_every_generations must be >= 1")
    if config.publish_every_minutes <= 0:
        raise ValueError("publish_every_minutes must be > 0")
    if config.max_forward_batch <= 0:
        raise ValueError("max_forward_batch must be > 0")
    if config.coalesce_ms < 0:
        raise ValueError("coalesce_ms must be >= 0")

    if sp.workers < 1 or sp.games_per_worker < 1:
        raise ValueError("selfplay workers and games_per_worker must be >= 1")
    if not 1 <= sp.concurrent_games <= 64:
        raise ValueError("selfplay.concurrent_games must be in [1, 64]")
    if sp.visits < 1 or sp.batch_size < 1 or sp.max_plies < 1:
        raise ValueError("selfplay visits, batch_size and max_plies must be >= 1")
    if sp.temperature_plies < 0:
        raise ValueError("selfplay temperature_plies must be >= 0")
    if sp.temperature <= 0 or sp.c_puct <= 0:
        raise ValueError("selfplay temperature and c_puct must be > 0")
    if sp.dirichlet_alpha <= 0 or not 0 <= sp.dirichlet_epsilon <= 1:
        raise ValueError("invalid selfplay Dirichlet settings")
    if not math.isfinite(sp.fpu_reduction) or sp.fpu_reduction < 0 or not math.isfinite(sp.fpu_value):
        raise ValueError("invalid selfplay FPU settings")
    if not math.isfinite(sp.mate_discount) or not 0 < sp.mate_discount <= 1:
        raise ValueError("selfplay.mate_discount must be in (0, 1]")
    if sp.timeout_seconds <= 0:
        raise ValueError("selfplay timeout_seconds must be > 0")

    if ev.every_generations < 1:
        raise ValueError("eval.every_generations must be >= 1")
    if ev.visits < 1 or ev.batch_size < 1 or ev.max_plies < 1:
        raise ValueError("eval visits, batch_size and max_plies must be >= 1")
    if ev.screening_visits < 0:
        raise ValueError("eval.screening_visits must be >= 0 (0 means use eval.visits)")
    if ev.opening_plies < 0:
        raise ValueError("eval.opening_plies must be >= 0")
    if ev.games_vs_random < 0 or ev.games_vs_champion < 0:
        raise ValueError("eval game counts must be >= 0")
    if ev.promote_method not in ("sprt", "ci"):
        raise ValueError("eval.promote_method must be 'sprt' or 'ci'")
    if not 0 <= ev.promote_score <= 1 or ev.promote_min_games < 0:
        raise ValueError("invalid eval promotion settings")
    if ev.promote_method == "sprt" and not 0.5 < ev.promote_score < 1.0:
        raise ValueError("eval.promote_score must be in (0.5, 1) for SPRT promotion")
    if ev.games_vs_champion > 0 and ev.games_vs_champion < ev.promote_min_games:
        raise ValueError("eval.games_vs_champion must be >= eval.promote_min_games")
    if not (0 < ev.promote_alpha < 1 and 0 < ev.promote_beta < 1):
        raise ValueError("eval.promote_alpha and eval.promote_beta must be in (0, 1)")
    if ev.promote_alpha + ev.promote_beta >= 1:
        raise ValueError("eval.promote_alpha + eval.promote_beta must be < 1 for SPRT")
    if not math.isfinite(ev.fpu_reduction) or ev.fpu_reduction < 0 or not math.isfinite(ev.fpu_value):
        raise ValueError("invalid eval FPU settings")
    if not math.isfinite(ev.mate_discount) or not 0 < ev.mate_discount <= 1:
        raise ValueError("eval.mate_discount must be in (0, 1]")
    if ev.timeout_seconds <= 0:
        raise ValueError("eval.timeout_seconds must be > 0")

    if tr.batch_size < 1 or tr.min_train_steps_per_generation < 1:
        raise ValueError("train.batch_size and train.min_train_steps_per_generation must be >= 1")
    if not (math.isfinite(tr.replay_ratio) and tr.replay_ratio > 0):
        raise ValueError("train.replay_ratio must be > 0")
    if not (math.isfinite(tr.recent_fraction) and 0 <= tr.recent_fraction <= 1):
        raise ValueError("train.recent_fraction must be in [0, 1]")
    if tr.recent_generations < 1:
        raise ValueError("train.recent_generations must be >= 1")
    if not (math.isfinite(tr.adjudicated_value_weight) and 0 <= tr.adjudicated_value_weight <= 1):
        raise ValueError("train.adjudicated_value_weight must be in [0, 1]")
    if tr.lr_max <= 0 or tr.lr_min <= 0 or tr.lr_min > tr.lr_max:
        raise ValueError("train requires 0 < lr_min <= lr_max")
    if tr.warmup_steps < 0 or tr.decay_steps < 1:
        raise ValueError("invalid train warmup/decay steps")
    if tr.weight_decay < 0 or tr.grad_clip <= 0:
        raise ValueError("train weight_decay must be >= 0 and grad_clip > 0")
    if tr.policy_weight < 0 or tr.value_weight < 0 or (tr.policy_weight == 0 and tr.value_weight == 0):
        raise ValueError("train loss weights must be non-negative and not both zero")
    if str(tr.optimizer).lower() not in ("sgd", "adamw"):
        raise ValueError("train.optimizer must be 'sgd' or 'adamw'")
    if not math.isfinite(tr.momentum) or not (0 <= tr.momentum < 1):
        raise ValueError("train.momentum must be in [0, 1)")
    if not (math.isfinite(tr.adam_beta1) and math.isfinite(tr.adam_beta2) and 0 <= tr.adam_beta1 < 1 and 0 <= tr.adam_beta2 < 1):
        raise ValueError("train adam betas must be in [0, 1)")
    if not (math.isfinite(tr.adam_eps) and tr.adam_eps > 0):
        raise ValueError("train.adam_eps must be > 0")
    if tr.gradient_accumulation_steps < 1:
        raise ValueError("train.gradient_accumulation_steps must be >= 1")

    if md.channels < 1 or md.blocks < 0 or md.embedding < 1:
        raise ValueError("invalid model channels/blocks/embedding")
    if md.value_channels < 1 or md.value_hidden < 1 or md.groups < 1:
        raise ValueError("invalid model value head or group count")

    if st.backend not in ("local", "hf"):
        raise ValueError("state.backend must be 'local' or 'hf'")
    if st.hf_repo_type not in ("dataset", "model"):
        raise ValueError("state.hf_repo_type must be 'dataset' or 'model'")
    if st.max_replay_positions < 0:
        raise ValueError("state.max_replay_positions must be >= 0")
