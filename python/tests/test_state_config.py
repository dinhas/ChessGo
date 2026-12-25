from __future__ import annotations

import json

import pytest

from chessgo.config import (
    apply_overrides,
    config_from_dict,
    config_hash,
    config_to_dict,
    load_config,
)
from chessgo.model import ModelConfig
from chessgo.state import (
    HFStateStore,
    LocalStateStore,
    MANIFEST_PATH,
    STATE_FORMAT,
    StateConflictError,
    create_store,
    publish_manifest,
    utc_now_iso,
)


def test_load_config_yaml_and_overrides() -> None:
    config = load_config("configs/mini_smoke.yaml")
    assert config.name == "mini_smoke"
    assert isinstance(config.model, ModelConfig)
    assert config.model.channels == 64 and config.model.blocks == 4
    assert config.state.backend == "local"
    assert config.max_generations == 2

    overridden = load_config(
        "configs/mini_smoke.yaml",
        {"max_generations": 3, "selfplay.visits": 8, "train.amp": False, "state.local_dir": "elsewhere"},
    )
    assert overridden.max_generations == 3
    assert overridden.selfplay.visits == 8
    assert overridden.train.amp is False
    assert overridden.state.local_dir == "elsewhere"
    assert config_hash(overridden) != config_hash(config)
    assert config_hash(load_config("configs/mini_smoke.yaml")) == config_hash(config)
    assert config_to_dict(overridden)["model"]["blocks"] == 4

    kaggle = load_config("configs/kaggle_smoke.yaml")
    assert kaggle.state.backend == "hf"
    # Periodic publishing is the crash-safe default for real runs.
    assert kaggle.publish_only_at_end is False
    assert kaggle.selfplay.workers == 4
    assert kaggle.eval.games_vs_random == 20
    # Promotion gate: full self-play visit budget, credible SPRT block size.
    assert kaggle.eval.visits == kaggle.selfplay.visits == 64
    assert kaggle.eval.screening_visits == 32
    assert kaggle.eval.promote_method == "sprt"
    assert kaggle.eval.games_vs_champion >= kaggle.eval.promote_min_games >= 100
    assert kaggle.selfplay.concurrent_games == 4
    assert kaggle.selfplay.batch_size == 4
    assert kaggle.selfplay.fpu_reduction > 0
    assert kaggle.selfplay.mate_discount == kaggle.eval.mate_discount == 1.0

    with pytest.raises(ValueError):
        config_from_dict({"unknown_key": 1})
    with pytest.raises(ValueError):
        config_from_dict({"max_generations": "two"})
    with pytest.raises(ValueError):
        config_from_dict({"max_generations": True})
    with pytest.raises(ValueError):
        config_from_dict({"selfplay": {"visits": 0}})
    with pytest.raises(ValueError):
        config_from_dict({"train": {"lr_min": 1.0, "lr_max": 0.1}})
    with pytest.raises(ValueError):
        config_from_dict({"state": {"backend": "s3"}})
    with pytest.raises(ValueError):
        apply_overrides(config, {"model.nope": 1})
    with pytest.raises(ValueError):
        config_from_dict({"finalize_reserve_seconds": 600.0, "max_minutes": 5.0})
    with pytest.raises(ValueError):
        config_from_dict({"selfplay": {"mate_discount": 0.0}})
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"mate_discount": 1.5}})
    # Scalar mate discount removed (RL v3 §4.4): anything but exactly 1.0 fails.
    with pytest.raises(ValueError):
        config_from_dict({"selfplay": {"mate_discount": 0.99}})
    with pytest.raises(ValueError):
        config_from_dict({"eval": {"mate_discount": 0.99}})
    with pytest.raises(ValueError):
        config_from_dict({"train": {"sl_value_weight": 1.5}})
    with pytest.raises(ValueError):
        config_from_dict({"train": {"inference_zero_planes": [20]}})


def test_gpu_campaign_configs_load() -> None:
    rl = load_config("configs/rl_kaggle_gpu.yaml")
    assert rl.name == "rl_kaggle_gpu"
    assert rl.trainer_device == "cuda:0" and rl.inference_device == "cuda:1"
    assert rl.inference_amp is True and rl.train.amp is True
    assert rl.model.channels == 96 and rl.model.blocks == 8
    assert rl.selfplay.visits == 256 and rl.selfplay.mate_discount == 1.0
    assert rl.eval.mate_discount == 1.0
    assert rl.train.history_unmask is True
    assert rl.train.sl_value_weight == 0.0
    assert tuple(rl.train.inference_zero_planes) == ()
    assert rl.eval.visits == rl.selfplay.visits
    # Warm-starting from the GPU SL checkpoint requires matching shapes.
    assert rl.model.embedding == 32 and rl.model.value_channels == 32


def test_local_state_store_and_manifest_cas(tmp_path) -> None:
    store = LocalStateStore(tmp_path / "state")
    assert store.load_manifest() is None
    with pytest.raises(FileNotFoundError):
        store.download("state/missing.bin", tmp_path / "out.bin")
    assert not store.exists("state/missing.bin")

    local = tmp_path / "checkpoint.pt"
    local.write_bytes(b"weights")
    store.upload(local, "state/checkpoints/ckpt.pt")
    assert store.exists("state/checkpoints/ckpt.pt")
    downloaded = store.download("state/checkpoints/ckpt.pt", tmp_path / "copy.pt")
    assert downloaded.read_bytes() == b"weights"
    assert not (tmp_path / "copy.pt.tmp").exists()
    with pytest.raises(ValueError):
        store.upload(local, "../escape.bin")
    with pytest.raises(FileNotFoundError):
        store.upload(tmp_path / "missing.bin", "state/x.bin")

    manifest = {
        "format": STATE_FORMAT,
        "generation": 0,
        "run_id": "run-a",
        "created_at": utc_now_iso(),
    }
    publish_manifest(store, manifest, expected_generation=None, local_path=tmp_path / "manifest.json")
    loaded = store.load_manifest()
    assert loaded is not None and loaded["generation"] == 0 and loaded["run_id"] == "run-a"
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["run_id"] == "run-a"
    assert (store.root / MANIFEST_PATH).is_file()

    # Newer generation from the same run is fine.
    publish_manifest(store, {**manifest, "generation": 1}, expected_generation=0)
    assert store.load_manifest()["generation"] == 1  # type: ignore[index]

    # A stale generation, a stale expected_generation, or another run at the same generation is rejected.
    with pytest.raises(StateConflictError):
        publish_manifest(store, {**manifest, "generation": 0}, expected_generation=None)
    with pytest.raises(StateConflictError):
        publish_manifest(store, {**manifest, "generation": 2}, expected_generation=0)
    with pytest.raises(StateConflictError):
        publish_manifest(store, {**manifest, "generation": 1, "run_id": "run-b"})
    with pytest.raises(ValueError):
        publish_manifest(store, {**manifest, "format": "wrong"})

    # Re-publishing the same generation for the same run is idempotent.
    publish_manifest(store, {**manifest, "generation": 1, "note": "retry"}, expected_generation=1)
    assert store.load_manifest()["note"] == "retry"  # type: ignore[index]


def test_state_store_factory_and_hf_validation(monkeypatch) -> None:
    store = create_store("local", state_dir="some/dir")
    assert isinstance(store, LocalStateStore)
    with pytest.raises(ValueError):
        create_store("bogus")
    monkeypatch.delenv("CHESSGO_HF_REPO", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    with pytest.raises(ValueError):
        create_store("hf")
    with pytest.raises(ValueError):
        HFStateStore("not-a-repo")
    hf_store = create_store("hf", hf_repo="owner/name", hf_token="secret")
    assert isinstance(hf_store, HFStateStore)
    assert hf_store.repo_id == "owner/name"
    assert hf_store.token == "secret"
    # Environment fallback uses the documented variable names.
    monkeypatch.setenv("CHESSGO_HF_REPO", "owner/env-repo")
    monkeypatch.setenv("HF_TOKEN", "env-token")
    env_store = create_store("hf")
    assert isinstance(env_store, HFStateStore)
    assert env_store.repo_id == "owner/env-repo"
    assert env_store.token == "env-token"


def test_hf_upload_many_single_commit_and_download_many(tmp_path) -> None:
    calls: list[dict] = []

    class _FakeOp:
        def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class _FakeApi:
        def __init__(self, token=None) -> None:
            self.token = token

        def create_commit(self, **kwargs) -> None:
            calls.append(kwargs)

    class _FakeHF:
        CommitOperationAdd = _FakeOp
        HfApi = _FakeApi

        @staticmethod
        def hf_hub_download(repo_id, filename, repo_type, revision, token, force_download=False):
            src = tmp_path / "remote_cache" / filename.replace("/", "_")
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_bytes(f"data:{filename}".encode("utf-8"))
            return str(src)

    file_a = tmp_path / "a.bin"
    file_b = tmp_path / "b.bin"
    file_a2 = tmp_path / "a2.bin"
    file_a.write_bytes(b"a")
    file_b.write_bytes(b"b")
    file_a2.write_bytes(b"a2")

    store = HFStateStore("owner/repo", token="tok", download_workers=4)
    store._hf = _FakeHF()
    assert store.bundle_replay is True

    store.upload_many(
        [
            (file_a, "state/a.bin"),
            (file_b, "state/b.bin"),
            (file_a2, "state/a.bin"),  # duplicate path -> last wins
        ],
        commit_message="batch test",
    )
    assert len(calls) == 1
    ops = calls[0]["operations"]
    assert [op.path_in_repo for op in ops] == ["state/b.bin", "state/a.bin"]
    assert [op.path_or_fileobj for op in ops] == [str(file_b), str(file_a2)]
    assert calls[0]["commit_message"] == "batch test"

    out_paths = store.download_many(
        [
            ("state/x.bin", tmp_path / "dl" / "x.bin"),
            ("state/y.bin", tmp_path / "dl" / "y.bin"),
            ("state/z.bin", tmp_path / "dl" / "z.bin"),
        ]
    )
    assert [p.read_bytes() for p in out_paths] == [
        b"data:state/x.bin",
        b"data:state/y.bin",
        b"data:state/z.bin",
    ]


def test_publish_manifest_batches_extra_uploads_and_checks_cas_first(tmp_path) -> None:
    recorded_batches: list[list[str]] = []

    class _RecordingStore(LocalStateStore):
        def upload_many(self, items, *, commit_message=None) -> None:
            recorded_batches.append([remote for _, remote in items])
            super().upload_many(items, commit_message=commit_message)

    store = _RecordingStore(tmp_path / "state")
    extra = tmp_path / "ckpt.pt"
    extra.write_bytes(b"model")
    manifest = {
        "format": STATE_FORMAT,
        "generation": 1,
        "global_step": 10,
        "run_id": "run-1",
        "publish_reason": "final",
        "created_at": utc_now_iso(),
    }
    publish_manifest(store, manifest, extra_uploads=[(extra, "state/checkpoints/ckpt.pt")])
    assert recorded_batches == [["state/checkpoints/ckpt.pt", MANIFEST_PATH]]
    assert store.exists("state/checkpoints/ckpt.pt")

    # CAS rejection happens before any upload_many call.
    with pytest.raises(StateConflictError):
        publish_manifest(
            store,
            {**manifest, "generation": 0},
            extra_uploads=[(extra, "state/checkpoints/should_not_upload.pt")],
        )
    assert len(recorded_batches) == 1
    assert not store.exists("state/checkpoints/should_not_upload.pt")
