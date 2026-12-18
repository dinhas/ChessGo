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
    assert kaggle.selfplay.workers == 3
    assert kaggle.eval.games_vs_random == 20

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
