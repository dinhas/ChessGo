"""Launch C++ ``chessgo-selfplay`` worker processes against the inference server."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SelfPlayWorkerSpec:
    binary: str
    output_dir: Path
    host: str = "127.0.0.1"
    port: int = 5000
    model_id: int = 0
    worker_id: int = 0
    generation: int = 0
    seed: int = 1
    games: int = 1
    visits: int = 64
    batch_size: int = 4
    temperature_plies: int = 12
    temperature: float = 1.0
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    fpu_reduction: float = 0.15
    fpu_value: float = 0.0
    mate_discount: float = 1.0
    concurrent_games: int = 1
    max_plies: int = 512
    timeout_seconds: float | None = 900.0
    # RL v3 start typing (§5.4). Defaults preserve the legacy command line
    # exactly: no extra flags are emitted unless a field is non-default.
    use_noise: bool = True
    starts_file: str = ""
    start_type: int = 0
    noise_plies: int | None = None
    explore_temp_plies: int = -1
    explore_temperature: float = 0.8


def build_selfplay_command(spec: SelfPlayWorkerSpec) -> list[str]:
    command = [
        str(spec.binary),
        "--evaluator",
        "neural",
        "--games",
        str(int(spec.games)),
        "--concurrent-games",
        str(int(spec.concurrent_games)),
        "--visits",
        str(int(spec.visits)),
        "--batch",
        str(int(spec.batch_size)),
        "--temperature-plies",
        str(int(spec.temperature_plies)),
        "--temperature",
        repr(float(spec.temperature)),
        "--c-puct",
        repr(float(spec.c_puct)),
        "--dirichlet-alpha",
        repr(float(spec.dirichlet_alpha)),
        "--dirichlet-epsilon",
        repr(float(spec.dirichlet_epsilon)),
        "--fpu-reduction",
        repr(float(spec.fpu_reduction)),
        "--fpu-value",
        repr(float(spec.fpu_value)),
        "--mate-discount",
        repr(float(spec.mate_discount)),
        "--max-plies",
        str(int(spec.max_plies)),
        "--seed",
        str(int(spec.seed)),
        "--worker-id",
        str(int(spec.worker_id)),
        "--generation",
        str(int(spec.generation)),
        "--output-dir",
        str(spec.output_dir),
        "--host",
        str(spec.host),
        "--port",
        str(int(spec.port)),
        "--model-id",
        str(int(spec.model_id)),
    ]
    if not spec.use_noise:
        command.append("--no-noise")
    if spec.starts_file:
        command += ["--starts-file", str(spec.starts_file)]
    if int(spec.start_type) != 0:
        command += ["--start-type", str(int(spec.start_type))]
    if spec.noise_plies is not None:
        command += ["--noise-plies", str(int(spec.noise_plies))]
    if int(spec.explore_temp_plies) >= 0:
        command += [
            "--explore-temp-plies",
            str(int(spec.explore_temp_plies)),
            "--explore-temperature",
            repr(float(spec.explore_temperature)),
        ]
    return command


def _parse_last_json_line(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise RuntimeError(f"self-play worker produced no JSON summary; stdout={stdout!r}")


def run_selfplay_worker(spec: SelfPlayWorkerSpec) -> dict[str, Any]:
    Path(spec.output_dir).mkdir(parents=True, exist_ok=True)
    command = build_selfplay_command(spec)
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=spec.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"self-play worker {spec.worker_id} timed out after {spec.timeout_seconds}s"
        ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"self-play worker {spec.worker_id} failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    summary = _parse_last_json_line(completed.stdout)
    required = {
        "games",
        "positions",
        "whiteWins",
        "blackWins",
        "draws",
        "adjudicated",
        "elapsedMs",
        "positionsPerSecond",
        "gamesPerHour",
    }
    missing = required.difference(summary)
    if missing:
        raise RuntimeError(f"self-play summary missing fields {sorted(missing)}: {summary}")
    summary["workerId"] = int(spec.worker_id)
    summary["generation"] = int(spec.generation)
    summary["seed"] = int(spec.seed)
    summary["outputDir"] = str(spec.output_dir)
    return summary


def run_selfplay_workers(
    specs: list[SelfPlayWorkerSpec], *, max_workers: int | None = None
) -> list[dict[str, Any]]:
    """Run worker processes in parallel (one C++ process per worker)."""
    if not specs:
        return []
    for spec in specs:
        Path(spec.output_dir).mkdir(parents=True, exist_ok=True)
    workers = max_workers if max_workers is not None else len(specs)
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="selfplay") as pool:
        futures = [pool.submit(run_selfplay_worker, spec) for spec in specs]
        # Collect in submission order; exceptions propagate once all complete/cancel.
        return [future.result() for future in futures]


def make_worker_specs(
    *,
    binary: str,
    output_dir: str | os.PathLike[str],
    host: str,
    port: int,
    model_id: int,
    generation: int,
    base_seed: int,
    workers: int,
    games_per_worker: int,
    visits: int,
    batch_size: int,
    temperature_plies: int,
    temperature: float,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    max_plies: int,
    timeout_seconds: float | None,
    session_salt: int = 0,
    fpu_reduction: float = 0.15,
    fpu_value: float = 0.0,
    mate_discount: float = 1.0,
    concurrent_games: int = 1,
    use_noise: bool = True,
    start_type: int = 0,
    noise_plies: int | None = None,
    explore_temp_plies: int = -1,
    explore_temperature: float = 0.8,
    starts_files: list[str] | None = None,
) -> list[SelfPlayWorkerSpec]:
    """Build deterministic per-worker seeds (64-bit mixing)."""
    mask = 0xFFFFFFFFFFFFFFFF
    specs: list[SelfPlayWorkerSpec] = []
    for worker_id in range(int(workers)):
        mixed = (
            int(base_seed)
            + int(generation) * 0x9E3779B97F4A7C15
            + int(worker_id) * 0xD1B54A32D192ED03
            + int(session_salt) * 0x94D049BB133111EB
        ) & mask
        # splitmix64 finalizer so adjacent inputs give well-separated seeds
        mixed = (mixed + 0x9E3779B97F4A7C15) & mask
        z = mixed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        seed = (z ^ (z >> 31)) & mask
        specs.append(
            SelfPlayWorkerSpec(
                binary=binary,
                output_dir=Path(output_dir),
                host=host,
                port=port,
                model_id=model_id,
                worker_id=worker_id,
                generation=generation,
                seed=seed,
                games=games_per_worker,
                visits=visits,
                batch_size=batch_size,
                temperature_plies=temperature_plies,
                temperature=temperature,
                c_puct=c_puct,
                dirichlet_alpha=dirichlet_alpha,
                dirichlet_epsilon=dirichlet_epsilon,
                fpu_reduction=fpu_reduction,
                fpu_value=fpu_value,
                mate_discount=mate_discount,
                concurrent_games=concurrent_games,
                max_plies=max_plies,
                timeout_seconds=timeout_seconds,
                use_noise=use_noise,
                starts_file=(starts_files[worker_id] if starts_files and worker_id < len(starts_files) else ""),
                start_type=start_type,
                noise_plies=noise_plies,
                explore_temp_plies=explore_temp_plies,
                explore_temperature=explore_temperature,
            )
        )
    return specs
