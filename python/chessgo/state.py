"""Persistent state stores for stateless sessions.

Remote layout (mirrored locally by ``LocalStateStore``):

  state/latest/manifest.json              latest published manifest (single source of truth)
  state/checkpoints/<name>.pt             trainer checkpoints (latest + champion + archive)
  state/replay/<shard>.cgr (+ .json)      replay shards and C++ sidecars
  state/eval/<run>_gen<g>_<kind>.json     evaluation summaries and per-game details
  state/runs/<run_id>.jsonl               append-only per-generation metrics
  state/runs/<run_id>_report.json         final session report

``HFStateStore`` uses a private Hugging Face Hub repository (dataset repo by
default) through ``huggingface_hub``. The write token is read from Kaggle
Secrets / the environment and never stored in Git or logs. ``publish_manifest``
refuses to overwrite a newer generation or another session's manifest.
"""

from __future__ import annotations

import json
import os
import shutil
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

MANIFEST_PATH = "state/latest/manifest.json"
CHECKPOINT_PREFIX = "state/checkpoints"
REPLAY_PREFIX = "state/replay"
EVAL_PREFIX = "state/eval"
RUNS_PREFIX = "state/runs"
STATE_FORMAT = "chessgo-state-v1"


class StateConflictError(RuntimeError):
    """Raised when publishing would overwrite newer or another session's state."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def write_json_atomic(path: str | os.PathLike[str], data: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


class StateStore(ABC):
    # Remote object stores (HF Hub) prefer bundling many tiny replay shards into
    # one archive per publish to minimize per-file HTTP/LFS overhead.
    bundle_replay: bool = False

    @abstractmethod
    def load_manifest(self) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def download(self, remote_path: str, local_path: str | os.PathLike[str]) -> Path:
        ...

    @abstractmethod
    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> None:
        ...

    @abstractmethod
    def exists(self, remote_path: str) -> bool:
        ...

    def upload_many(
        self,
        items: Sequence[tuple[str | os.PathLike[str], str]],
        *,
        commit_message: str | None = None,
    ) -> None:
        del commit_message
        for local_path, remote_path in items:
            self.upload(local_path, remote_path)

    def download_many(
        self,
        items: Sequence[tuple[str, str | os.PathLike[str]]],
    ) -> list[Path]:
        return [self.download(remote_path, local_path) for remote_path, local_path in items]


class LocalStateStore(StateStore):
    """Filesystem-backed store rooted at a directory (local runs and tests)."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, remote_path: str) -> Path:
        relative = Path(remote_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid remote path: {remote_path}")
        return self.root / relative

    def load_manifest(self) -> dict[str, Any] | None:
        path = self._resolve(MANIFEST_PATH)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def download(self, remote_path: str, local_path: str | os.PathLike[str]) -> Path:
        source = self._resolve(remote_path)
        if not source.is_file():
            raise FileNotFoundError(f"remote state file not found: {remote_path}")
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        return target

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> None:
        source = Path(local_path)
        if not source.is_file():
            raise FileNotFoundError(f"local file not found: {local_path}")
        target = self._resolve(remote_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)

    def exists(self, remote_path: str) -> bool:
        return self._resolve(remote_path).is_file()


class HFStateStore(StateStore):
    """Hugging Face Hub backed store (private repo, dataset repo by default)."""

    bundle_replay: bool = True

    def __init__(
        self,
        repo_id: str,
        *,
        token: str | None = None,
        repo_type: str = "dataset",
        revision: str = "main",
        download_workers: int = 8,
    ) -> None:
        if not repo_id or "/" not in repo_id:
            raise ValueError("hf_repo must look like '<owner>/<repo>'")
        self.repo_id = repo_id
        self.token = token
        self.repo_type = repo_type
        self.revision = revision
        self.download_workers = max(1, int(download_workers))
        self._hf = None

    def _module(self):
        if self._hf is None:
            try:
                import huggingface_hub as hf  # type: ignore
            except ImportError as error:  # pragma: no cover - depends on environment
                raise RuntimeError(
                    "huggingface_hub is required for the HF state backend: pip install huggingface_hub"
                ) from error
            self._hf = hf
        return self._hf

    def _api(self):
        hf = self._module()
        kwargs: dict[str, Any] = {}
        if self.token:
            kwargs["token"] = self.token
        return hf.HfApi(**kwargs)

    @staticmethod
    def _is_entry_not_found(error: Exception) -> bool:
        name = type(error).__name__
        if "RepositoryNotFound" in name or "GatedRepo" in name or "RevisionNotFound" in name:
            return False
        if "EntryNotFound" in name or isinstance(error, FileNotFoundError):
            return True
        response = getattr(error, "response", None)
        return getattr(response, "status_code", None) == 404

    def _not_found_message(self, error: Exception, remote_path: str) -> RuntimeError:
        return RuntimeError(
            f"cannot access HF repo {self.repo_id} ({self.repo_type}) for {remote_path}: {error}. "
            "Check the repo name, that it is private-but-accessible to the token, and the token permissions."
        )

    def load_manifest(self) -> dict[str, Any] | None:
        hf = self._module()
        try:
            path = hf.hf_hub_download(
                repo_id=self.repo_id,
                filename=MANIFEST_PATH,
                repo_type=self.repo_type,
                revision=self.revision,
                token=self.token,
                force_download=True,
            )
        except Exception as error:  # huggingface_hub error hierarchy varies by version
            if type(error).__name__ == "EntryNotFoundError" or self._is_entry_not_found(error):
                return None
            raise self._not_found_message(error, MANIFEST_PATH) from error
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def download(self, remote_path: str, local_path: str | os.PathLike[str]) -> Path:
        hf = self._module()
        try:
            cached = hf.hf_hub_download(
                repo_id=self.repo_id,
                filename=remote_path,
                repo_type=self.repo_type,
                revision=self.revision,
                token=self.token,
            )
        except Exception as error:
            if self._is_entry_not_found(error):
                raise FileNotFoundError(f"remote HF file not found: {remote_path}") from error
            raise self._not_found_message(error, remote_path) from error
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(cached, temporary)
        os.replace(temporary, target)
        return target

    def upload(self, local_path: str | os.PathLike[str], remote_path: str) -> None:
        hf = self._module()
        source = Path(local_path)
        if not source.is_file():
            raise FileNotFoundError(f"local file not found: {local_path}")
        hf.upload_file(
            path_or_fileobj=str(source),
            path_in_repo=remote_path,
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            revision=self.revision,
            token=self.token,
            commit_message=f"chessgo: upload {remote_path}",
        )

    def upload_many(
        self,
        items: Sequence[tuple[str | os.PathLike[str], str]],
        *,
        commit_message: str | None = None,
    ) -> None:
        if not items:
            return
        hf = self._module()
        # Deduplicate by remote path (last entry wins) while preserving order.
        dedup: dict[str, Path] = {}
        for local_path, remote_path in items:
            source = Path(local_path)
            if not source.is_file():
                raise FileNotFoundError(f"local file not found: {local_path}")
            if remote_path in dedup:
                del dedup[remote_path]
            dedup[remote_path] = source
        operations = [
            hf.CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(source))
            for remote_path, source in dedup.items()
        ]
        message = commit_message or f"chessgo: upload {len(operations)} file(s)"
        try:
            self._api().create_commit(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                revision=self.revision,
                operations=operations,
                commit_message=message,
            )
        except Exception as error:
            raise self._not_found_message(error, f"{len(operations)} file commit") from error

    def download_many(
        self,
        items: Sequence[tuple[str, str | os.PathLike[str]]],
    ) -> list[Path]:
        if len(items) <= 1 or self.download_workers <= 1:
            return [self.download(remote_path, local_path) for remote_path, local_path in items]
        workers = min(self.download_workers, len(items))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(self.download, remote_path, local_path)
                for remote_path, local_path in items
            ]
            return [future.result() for future in futures]

    def exists(self, remote_path: str) -> bool:
        try:
            return bool(
                self._api().file_exists(
                    repo_id=self.repo_id,
                    filename=remote_path,
                    repo_type=self.repo_type,
                    revision=self.revision,
                )
            )
        except Exception as error:
            raise self._not_found_message(error, remote_path) from error


def publish_manifest(
    store: StateStore,
    manifest: dict[str, Any],
    *,
    expected_generation: int | None = None,
    local_path: str | os.PathLike[str] | None = None,
    extra_uploads: Sequence[tuple[str | os.PathLike[str], str]] | None = None,
    commit_message: str | None = None,
) -> None:
    """Commit ``extra_uploads`` and ``manifest`` together after CAS check."""
    if manifest.get("format") != STATE_FORMAT:
        raise ValueError(f"manifest format must be {STATE_FORMAT}")
    new_generation = int(manifest["generation"])
    remote = store.load_manifest()
    remote_generation = -1 if remote is None else int(remote.get("generation", -1))
    if expected_generation is not None and remote_generation != int(expected_generation):
        raise StateConflictError(
            f"manifest changed concurrently: expected generation {expected_generation}, "
            f"remote has {remote_generation}"
        )
    if remote is not None:
        if remote_generation > new_generation:
            raise StateConflictError(
                f"refusing to publish generation {new_generation} over newer remote generation {remote_generation}"
            )
        if remote_generation == new_generation and remote.get("run_id") != manifest.get("run_id"):
            raise StateConflictError(
                f"generation {new_generation} already published by run {remote.get('run_id')} "
                f"(this run is {manifest.get('run_id')})"
            )
    if local_path is not None:
        write_json_atomic(local_path, manifest)
    payload = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    # Write via a temporary local file so every backend uploads identical bytes.
    import tempfile

    with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".json") as handle:
        handle.write(payload)
        temporary_name = handle.name
    try:
        items: list[tuple[str | os.PathLike[str], str]] = list(extra_uploads or ())
        # Manifest goes last so non-atomic backends still treat it as the commit point.
        items.append((temporary_name, MANIFEST_PATH))
        message = commit_message or (
            f"chessgo: publish gen {new_generation} step {manifest.get('global_step', 0)} "
            f"({manifest.get('publish_reason', 'publish')}, {len(items)} file(s))"
        )
        store.upload_many(items, commit_message=message)
    finally:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass


def create_store(
    backend: str = "local",
    *,
    state_dir: str | os.PathLike[str] = "state",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    hf_repo_type: str = "dataset",
) -> StateStore:
    backend = backend.lower()
    if backend == "local":
        return LocalStateStore(state_dir)
    if backend == "hf":
        repo = hf_repo or os.environ.get("CHESSGO_HF_REPO") or os.environ.get("HF_REPO_ID")
        if not repo:
            raise ValueError("HF backend requires --hf-repo or CHESSGO_HF_REPO/HF_REPO_ID")
        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        return HFStateStore(repo, token=token, repo_type=hf_repo_type)
    raise ValueError(f"unknown state backend: {backend}")


def create_hf_repo(repo_id: str, *, token: str | None = None, repo_type: str = "dataset", private: bool = True) -> str:
    """Create the private HF repo if needed (used by the Kaggle bootstrap helper)."""
    try:
        import huggingface_hub as hf  # type: ignore
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("pip install huggingface_hub to create the HF repo") from error
    api = hf.HfApi(token=token)
    url = api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    return str(url)


def upload_bytes(store: StateStore, data: bytes, remote_path: str) -> None:
    """Small helper used by tests/scripts to upload generated bytes."""
    import tempfile

    with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".bin") as handle:
        handle.write(data)
        temporary_name = handle.name
    try:
        store.upload(temporary_name, remote_path)
    finally:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
