from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from chessgo.config import config_from_dict
from chessgo.constants import (
    ENCODED_BYTES,
    INVALID_POLICY_INDEX,
    MAX_POLICY_INDEX,
    REPLAY_MAX_LEGAL_MOVES,
    REPLAY_TOPK,
)
from chessgo.encoding import unpack_planes_batch, unpack_planes_batch_float32
from chessgo.model import ModelConfig, gather_action_logits
from chessgo.orchestrator import Binaries, SessionRunner
from chessgo.replay import (
    ReplayFormatError,
    SLDataset,
    make_synthetic_shard,
    read_replay_shard,
    write_replay_shard,
)
from chessgo.state import LocalStateStore
from chessgo.trainer import (
    TrainConfig,
    Trainer,
    load_model_from_checkpoint,
    read_checkpoint_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_onehot_shard(path: Path, count: int, *, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    planes = rng.integers(0, 256, size=(count, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((count, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_prob = np.zeros((count, REPLAY_TOPK), dtype=np.uint16)
    legal_count = np.zeros(count, dtype=np.uint16)
    legal_index = np.full((count, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.uint16)
    for row in range(count):
        n_legal = int(rng.integers(5, 40))
        choices = np.sort(rng.choice(MAX_POLICY_INDEX + 1, size=n_legal, replace=False).astype(np.uint16))
        legal_count[row] = n_legal
        legal_index[row, :n_legal] = choices
        policy_index[row, 0] = choices[int(rng.integers(0, n_legal))]
        policy_prob[row, 0] = 65535
    values = rng.integers(-1, 2, size=count, dtype=np.int8)
    write_replay_shard(
        path,
        planes=planes,
        policy_index=policy_index,
        policy_probability=policy_prob,
        legal_move_count=legal_count,
        legal_move_index=legal_index,
        values=values,
        seed=seed,
    )


def _reference_compute_losses(
    output,
    policy_index,
    policy_probability,
    value,
    *,
    legal_move_index,
    legal_move_count,
    flags=None,
    policy_weight=1.0,
    value_weight=1.0,
    adjudicated_value_weight=0.0,
):
    """Unoptimized full-256 bmm reference implementation matching pre-SL math."""
    base_logits, promo_bias, wdl_logits = output
    base_logits = base_logits.float()
    promo_bias = promo_bias.float()
    wdl_logits = wdl_logits.float()
    target_idx = policy_index.long()
    target_valid = (target_idx >= 0) & (target_idx <= MAX_POLICY_INDEX)
    safe_target_idx = torch.where(target_valid, target_idx, torch.zeros_like(target_idx))
    legal_idx = legal_move_index.long()
    legal_count = legal_move_count.long()
    pos = torch.arange(legal_idx.shape[1], device=legal_idx.device).unsqueeze(0)
    legal_valid = (pos < legal_count.unsqueeze(1)) & (legal_idx >= 0) & (legal_idx <= MAX_POLICY_INDEX)
    safe_legal_idx = torch.where(legal_valid, legal_idx, torch.zeros_like(legal_idx))
    action_logits = gather_action_logits(base_logits, promo_bias, safe_legal_idx)
    action_logits = action_logits.masked_fill(~legal_valid, float("-inf"))
    log_probs = F.log_softmax(action_logits, dim=-1)
    log_probs = torch.nan_to_num(log_probs, nan=0.0, neginf=0.0, posinf=0.0).masked_fill(~legal_valid, 0.0)
    raw_targets = policy_probability.float().masked_fill(~target_valid, 0.0).clamp_min(0.0)
    norm_targets = raw_targets / raw_targets.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    match = (
        (safe_target_idx[:, :, None] == legal_idx[:, None, :])
        & target_valid[:, :, None]
        & legal_valid[:, None, :]
    ).to(norm_targets.dtype)
    targets = torch.bmm(norm_targets.unsqueeze(1), match).squeeze(1)
    matched_sum = targets.sum(dim=-1, keepdim=True)
    has_target = matched_sum > 0.0
    targets = torch.where(has_target, targets / matched_sum.clamp_min(1e-12), torch.zeros_like(targets))
    policy_loss = -(targets * log_probs).sum(dim=-1).mean()
    predicted = torch.softmax(action_logits, dim=-1)
    predicted = torch.nan_to_num(predicted, nan=0.0, neginf=0.0, posinf=0.0).masked_fill(~legal_valid, 0.0)
    policy_entropy = (-(predicted * torch.log(predicted.clamp_min(1e-12))).sum(dim=-1)).clamp_min(0.0).mean()
    policy_confidence = predicted.max(dim=-1).values.mean()
    policy_mass_outside = (predicted * (targets <= 0.0).to(predicted.dtype)).sum(dim=-1).mean()
    target_class = (value.long() + 1).clamp(0, 2)
    per_row_value = F.cross_entropy(wdl_logits, target_class, reduction="none")
    weights = (
        torch.where((flags.long() & 2) != 0, torch.full_like(per_row_value, adjudicated_value_weight), torch.ones_like(per_row_value))
        if flags is not None
        else torch.ones_like(per_row_value)
    )
    value_loss = (per_row_value * weights).sum() / weights.sum().clamp_min(1e-12)
    return {
        "total_loss": policy_weight * policy_loss + value_weight * value_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "policy_entropy": policy_entropy,
        "policy_confidence": policy_confidence,
        "policy_mass_outside_target": policy_mass_outside,
    }


def test_lut_unpack_matches_numpy_unpackbits() -> None:
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(17, ENCODED_BYTES), dtype=np.uint8)
    expected = unpack_planes_batch(raw).astype(np.float32)
    actual = unpack_planes_batch_float32(raw)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_read_replay_shard_mmap_matches_and_validates(tmp_path: Path) -> None:
    shard = tmp_path / "m.cgr"
    make_synthetic_shard(shard, 15, seed=9)
    info_mem, rec_mem = read_replay_shard(shard, verify_records=True, mmap=False)
    info_mm, rec_mm = read_replay_shard(shard, verify_records=True, mmap=True)
    assert info_mm == info_mem
    np.testing.assert_array_equal(rec_mm["planes"], rec_mem["planes"])
    np.testing.assert_array_equal(rec_mm["legal_move_index"], rec_mem["legal_move_index"])
    np.testing.assert_array_equal(rec_mm["policy_index"], rec_mem["policy_index"])
    rec_mm._mmap.close()  # type: ignore[attr-defined]

    corrupt = bytearray(shard.read_bytes())
    corrupt[64 + 5] ^= 0x01
    bad = tmp_path / "bad.cgr"
    bad.write_bytes(bytes(corrupt))
    with pytest.raises(ReplayFormatError):
        read_replay_shard(bad, verify_records=True, mmap=True)


def test_sl_dataset_epochs_preload_mmap_prefetch_and_resume(tmp_path: Path) -> None:
    s1 = tmp_path / "a.cgr"
    s2 = tmp_path / "b.cgr"
    _make_onehot_shard(s1, 13, seed=1)
    _make_onehot_shard(s2, 11, seed=2)

    with SLDataset(tmp_path, mmap=True, preload=False, verify_records=True) as ds_mm, SLDataset(
        tmp_path, mmap=False, preload=True, verify_records=True
    ) as ds_pre:
        assert len(ds_mm) == len(ds_pre) == 24
        seen_mm: list[bytes] = []
        seen_pre: list[bytes] = []
        for (c1, b1), (c2, b2) in zip(
            ds_mm.iter_batches(7, shuffle=True, perm_seed=42, prefetch=2),
            ds_pre.iter_batches(7, shuffle=True, perm_seed=42, prefetch=0),
        ):
            assert c1 == c2
            np.testing.assert_array_equal(b1["planes"], b2["planes"])
            np.testing.assert_array_equal(b1["policy_index"], b2["policy_index"])
            for i in range(b1["planes"].shape[0]):
                seen_mm.append(b1["planes"][i].tobytes())
                seen_pre.append(b2["planes"][i].tobytes())
        assert len(seen_mm) == 24 and len(set(seen_mm)) == 24
        assert seen_mm == seen_pre

        # Mid-epoch resume reproduces remaining batches exactly.
        full_batches = list(ds_pre.iter_batches(7, shuffle=True, perm_seed=99, prefetch=0))
        resume_cursor = full_batches[1][0]
        resumed_batches = list(
            ds_pre.iter_batches(7, shuffle=True, perm_seed=99, start_cursor=resume_cursor, prefetch=0)
        )
        assert len(resumed_batches) == len(full_batches) - 2
        for (cf, bf), (cr, br) in zip(full_batches[2:], resumed_batches):
            assert cf == cr
            np.testing.assert_array_equal(bf["planes"], br["planes"])


@pytest.mark.parametrize("onehot", [True, False])
def test_compute_losses_trimmed_and_onehot_match_reference(onehot: bool) -> None:
    rng = np.random.default_rng(123)
    B = 16
    base = torch.randn(B, 4096, requires_grad=True)
    promo = torch.randn(4, requires_grad=True)
    wdl = torch.randn(B, 3, requires_grad=True)
    policy_index = torch.full((B, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=torch.long)
    policy_prob = torch.zeros((B, REPLAY_TOPK), dtype=torch.float32)
    legal_index = torch.full((B, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=torch.long)
    legal_count = torch.zeros(B, dtype=torch.long)
    for r in range(B):
        n_legal = int(rng.integers(3, 35))
        choices = rng.choice(MAX_POLICY_INDEX + 1, size=n_legal, replace=False)
        legal_count[r] = n_legal
        legal_index[r, :n_legal] = torch.from_numpy(choices)
        if onehot:
            policy_index[r, 0] = int(choices[0])
            policy_prob[r, 0] = 1.0
        else:
            k = int(rng.integers(1, min(6, n_legal + 1)))
            policy_index[r, :k] = torch.from_numpy(choices[:k])
            probs = rng.random(k).astype(np.float32) + 0.1
            policy_prob[r, :k] = torch.from_numpy(probs)
    if onehot:
        # Also include one edge-case row with no target.
        policy_index[0, 0] = INVALID_POLICY_INDEX
        policy_prob[0, 0] = 0.0
    value = torch.from_numpy(rng.integers(-1, 2, size=B))
    flags = torch.from_numpy(rng.choice([0, 2], size=B))

    ref = _reference_compute_losses(
        (base, promo, wdl),
        policy_index,
        policy_prob,
        value,
        legal_move_index=legal_index,
        legal_move_count=legal_count,
        flags=flags,
        adjudicated_value_weight=0.25,
    )
    fast = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        policy_prob,
        value,
        legal_move_index=legal_index,
        legal_move_count=legal_count,
        flags=flags,
        adjudicated_value_weight=0.25,
        compute_diagnostics=True,
    )
    for key in ("total_loss", "policy_loss", "value_loss", "policy_entropy", "policy_confidence", "policy_mass_outside_target"):
        assert fast[key].item() == pytest.approx(ref[key].item(), abs=1e-5), key

    nodiag = Trainer.compute_losses(
        (base, promo, wdl),
        policy_index,
        policy_prob,
        value,
        legal_move_index=legal_index,
        legal_move_count=legal_count,
        flags=flags,
        adjudicated_value_weight=0.25,
        compute_diagnostics=False,
    )
    assert "policy_entropy" not in nodiag
    assert nodiag["total_loss"].item() == pytest.approx(ref["total_loss"].item(), abs=1e-5)


def test_train_sl_cpu_smoke_resume_and_rl_warm_start(tmp_path: Path) -> None:
    data_dir = tmp_path / "sl_data"
    _make_onehot_shard(data_dir / "train" / "sl_train_000000.cgr", 64, seed=10)
    _make_onehot_shard(data_dir / "val" / "sl_val_000000.cgr", 16, seed=20)
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"format": "chessgo-sl-dataset-v1", "source": "synthetic_test", "license": "CC0"}),
        encoding="utf-8",
    )

    work_dir = tmp_path / "sl_run"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "python" / "scripts" / "train_sl.py"),
        "--config",
        str(REPO_ROOT / "configs" / "sl_mini_cpu.yaml"),
        "--data-dir",
        str(data_dir),
        "--work-dir",
        str(work_dir),
        "--epochs",
        "2",
        "--batch-size",
        "16",
        "--threads",
        "2",
        "--memory-format",
        "channels_last",
        "--set",
        "model.channels=16",
        "--set",
        "model.blocks=1",
        "--set",
        "model.embedding=4",
        "--set",
        "model.value_channels=4",
        "--set",
        "model.value_hidden=16",
        "--set",
        "model.groups=4",
        "--set",
        "train.warmup_steps=1",
        "--set",
        "train.lr_max=0.01",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    best_ckpt = work_dir / "best.pt"
    last_ckpt = work_dir / "last.pt"
    report_path = work_dir / "sl_report.json"
    assert best_ckpt.is_file() and last_ckpt.is_file() and report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["format"] == "chessgo-sl-report-v1"
    assert report["globalStep"] == 8
    assert report["dataset"]["source"] == "synthetic_test"
    assert report["memoryFormat"] == "channels_last"

    # Benchmark mode works cleanly without overwriting full run state.
    bench = subprocess.run(
        [*cmd, "--work-dir", str(tmp_path / "sl_bench"), "--benchmark-steps", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bench.returncode == 0, bench.stderr + "\n" + bench.stdout
    assert "benchmark_done" in bench.stdout

    # Resume runs cleanly for an additional epoch.
    res_resume = subprocess.run(
        [*cmd, "--epochs", "3", "--resume", str(last_ckpt)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_resume.returncode == 0, res_resume.stderr + "\n" + res_resume.stdout
    resumed_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert resumed_report["globalStep"] == 12

    # Reload best.pt AFTER resume (epoch 3 may have improved best.pt).
    sl_model = load_model_from_checkpoint(best_ckpt, "cpu")
    assert sl_model is not None

    # Warm-start into a fresh RL SessionRunner resets optimizer/LR/global_step to 0
    # while copying the exact SL model weights.
    rl_state = tmp_path / "rl_state"
    rl_work = tmp_path / "rl_work"
    cfg = config_from_dict(
        {
            "name": "rl_warmstart_test",
            "trainer_device": "cpu",
            "inference_device": "cpu",
            "model": {
                "channels": 16,
                "blocks": 1,
                "embedding": 4,
                "value_channels": 4,
                "value_hidden": 16,
                "groups": 4,
            },
            "train": {
                "optimizer": "sgd",
                "lr_max": 0.005,
                "lr_min": 0.0005,
                "warmup_steps": 10,
                "decay_steps": 100,
                "init_checkpoint": str(best_ckpt),
            },
            "state": {"backend": "local", "local_dir": str(rl_state)},
        }
    )
    runner = SessionRunner(cfg, Binaries(selfplay="unused", match="unused"), LocalStateStore(rl_state), rl_work)
    runner._restore_or_initialise()
    assert runner.trainer is not None
    assert runner.trainer.global_step == 0
    assert len(runner.trainer.optimizer.state) == 0
    init_ckpt_path = rl_work / "checkpoints" / "gen_000000_init.pt"
    init_meta = read_checkpoint_metadata(init_ckpt_path)
    assert init_meta["extra"]["init_checkpoint"] == str(best_ckpt)
    assert init_meta["extra"]["init_source_global_step"] > 0

    for k, v in sl_model.state_dict().items():
        assert torch.allclose(runner.trainer.model.state_dict()[k], v)

    # Resuming an existing RL run ignores train.init_checkpoint safely.
    runner.trainer.global_step = 5
    runner.trainer.save_checkpoint(init_ckpt_path, generation=0, extra={"kind": "resumed_test"})
    runner2 = SessionRunner(cfg, Binaries(selfplay="unused", match="unused"), LocalStateStore(rl_state), tmp_path / "rl_work2")
    runner2._restore_or_initialise()
    assert runner2.trainer is not None
    assert runner2.trainer.global_step == 0  # init_ckpt_path on remote was published before step=5
    # Verify mismatched model_config is rejected cleanly by load_weights_only.
    wrong = Trainer(ModelConfig(channels=8, blocks=1, embedding=4), TrainConfig(amp=False), device="cpu")
    with pytest.raises(ValueError, match="model_config"):
        wrong.load_weights_only(best_ckpt, strict_model_config=True)


def test_play_uci_command_builder() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("play_uci", REPO_ROOT / "python" / "scripts" / "play_uci.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.build_uci_command("/bin/chessgo-uci", host="127.0.0.1", port=5555, batch_size=8)
    assert cmd[:6] == ["/bin/chessgo-uci", "--evaluator", "neural", "--host", "127.0.0.1", "--port"]
    assert "5555" in cmd and "8" in cmd
    assert "--mate-discount" in cmd and "0.99" in cmd


def test_train_sl_init_checkpoint_weights_only(tmp_path: Path) -> None:
    """train.init_checkpoint warm-starts SL weights with a fresh optimizer/step.

    Covers the Stockfish-SL -> human-game fine-tune path: a 1-epoch run seeded
    from a previous checkpoint must restart global_step at 0, record init
    provenance in the new checkpoint's extra, and reject nothing else.
    """
    data_dir = tmp_path / "sl_data"
    _make_onehot_shard(data_dir / "train" / "sl_train_000000.cgr", 64, seed=11)
    _make_onehot_shard(data_dir / "val" / "sl_val_000000.cgr", 16, seed=21)
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"format": "chessgo-sl-dataset-v1", "source": "synthetic_test", "license": "CC0"}),
        encoding="utf-8",
    )
    tiny_overrides = [
        "--set", "model.channels=16",
        "--set", "model.blocks=1",
        "--set", "model.embedding=4",
        "--set", "model.value_channels=4",
        "--set", "model.value_hidden=16",
        "--set", "model.groups=4",
        "--set", "train.warmup_steps=1",
        "--set", "train.lr_max=0.01",
    ]
    base_cmd = [
        sys.executable,
        str(REPO_ROOT / "python" / "scripts" / "train_sl.py"),
        "--config", str(REPO_ROOT / "configs" / "sl_mini_cpu.yaml"),
        "--data-dir", str(data_dir),
        "--epochs", "1",
        "--batch-size", "16",
        "--threads", "2",
        "--memory-format", "channels_last",
        *tiny_overrides,
    ]
    seed_work = tmp_path / "seed_run"
    res = subprocess.run([*base_cmd, "--work-dir", str(seed_work)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    seed_best = seed_work / "best.pt"
    assert seed_best.is_file()
    assert json.loads((seed_work / "sl_report.json").read_text())["globalStep"] == 4

    ft_work = tmp_path / "finetune_run"
    res_ft = subprocess.run(
        [*base_cmd, "--work-dir", str(ft_work), "--set", f"train.init_checkpoint={seed_best}"],
        capture_output=True, text=True, check=False,
    )
    assert res_ft.returncode == 0, res_ft.stderr + "\n" + res_ft.stdout
    # Fresh step counter: 1 epoch x (64/16) steps, not 4 + 4.
    assert json.loads((ft_work / "sl_report.json").read_text())["globalStep"] == 4
    meta = read_checkpoint_metadata(ft_work / "best.pt")
    assert meta["global_step"] == 4
    assert meta["extra"]["init_source_global_step"] == 4
    assert meta["extra"]["init_checkpoint"] == str(seed_best)
