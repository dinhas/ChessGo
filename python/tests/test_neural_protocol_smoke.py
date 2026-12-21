#!/usr/bin/env python3
"""Stdlib-only C++ <-> Python neural protocol smoke test.

Starts a tiny deterministic mock inference server (no torch, no numpy) and runs
the real ``chessgo-selfplay`` and ``chessgo-match`` binaries against it. This
proves the wire framing in ``cpp/src/neural_client.cpp`` matches the protocol
documented in docs/inference-protocol.md and implemented by
``python/chessgo/protocol.py``, on every CI platform.

Usage:
    python python/tests/test_neural_protocol_smoke.py --selfplay PATH --match PATH
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import zlib
from pathlib import Path

MAGIC = 0x314E4743
VERSION = 2
ENCODED_BYTES = 160  # replay-v3 record offset base (also the 20-plane size)
MAX_BATCH = 256
MAX_LEGAL = 256
REPLAY_MAGIC = 0x31524743
REPLAY_VERSION = 3
REPLAY_HEADER_SIZE = 64
REPLAY_RECORD_SIZE = 820
REPLAY_LEGAL_OFFSET = 304
REPLAY_TOPK = 32
INVALID_POLICY_INDEX = 0xFFFF
MAX_POLICY_INDEX = 20479
REPLAY_HEADER = struct.Struct("<IHHHHIIIIQI")
assert REPLAY_HEADER.size == 40


def recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("peer closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def last_json_line(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise AssertionError(f"no JSON summary in stdout: {stdout!r}")


class MockInferenceServer:
    """Uniform-policy, zero-value protocol server using only the stdlib."""

    def __init__(self) -> None:
        self._listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen.bind(("127.0.0.1", 0))
        self._listen.listen(8)
        self._listen.settimeout(0.2)
        self.port = int(self._listen.getsockname()[1])
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.requests: list[dict] = []
        self.errors: list[str] = []
        self._connections: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> "MockInferenceServer":
        self._accept_thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._listen.close()
        except OSError:
            pass
        with self._lock:
            connections = list(self._connections)
        for connection in connections:
            try:
                connection.close()
            except OSError:
                pass
        self._accept_thread.join(timeout=3.0)
        for thread in list(self._threads):
            thread.join(timeout=1.0)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                connection, _ = self._listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                connection.settimeout(10.0)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with self._lock:
                self._connections.add(connection)
            thread = threading.Thread(target=self._handle, args=(connection,), daemon=True)
            self._threads.append(thread)
            thread.start()

    def _handle(self, connection: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                header = recv_exact(connection, 16)
                magic, version, batch, model_id = struct.unpack("<IIII", header)
                if magic != MAGIC:
                    raise AssertionError(f"bad request header magic={magic:#x} version={version}")
                if version == 2:
                    input_planes, encoded_bytes = struct.unpack("<II", recv_exact(connection, 8))
                    if encoded_bytes != input_planes * 8 or input_planes not in (20, 56):
                        raise AssertionError(f"bad v2 featureset planes={input_planes} bytes={encoded_bytes}")
                elif version == 1:
                    # Legacy binary: no featureset fields on the wire.
                    input_planes, encoded_bytes = 20, ENCODED_BYTES
                else:
                    raise AssertionError(f"bad request header magic={magic:#x} version={version}")
                if not 1 <= batch <= MAX_BATCH:
                    raise AssertionError(f"bad batch size {batch}")
                legal_counts: list[int] = []
                position_count_with_moves = 0
                for _ in range(batch):
                    recv_exact(connection, encoded_bytes)
                    (count,) = struct.unpack("<H", recv_exact(connection, 2))
                    if count > MAX_LEGAL:
                        raise AssertionError(f"bad legal count {count}")
                    if count:
                        recv_exact(connection, 2 * count)
                        position_count_with_moves += 1
                    legal_counts.append(count)
                parts = [struct.pack("<III", MAGIC, version, batch)]
                for count in legal_counts:
                    parts.append(struct.pack("<fH", 0.0, count))
                    if count:
                        uniform = 1.0 / float(count)
                        parts.append(struct.pack(f"<{count}f", *([uniform] * count)))
                connection.sendall(b"".join(parts))
                with self._lock:
                    self.requests.append(
                        {
                            "model_id": model_id,
                            "batch": batch,
                            "input_planes": input_planes,
                            "legal_counts": legal_counts,
                            "with_moves": position_count_with_moves,
                        }
                    )
        except (ConnectionError, OSError):
            pass
        except BaseException as error:  # recorded and surfaced by caller
            with self._lock:
                self.errors.append(f"{type(error).__name__}: {error}")
        finally:
            with self._lock:
                self._connections.discard(connection)
            try:
                connection.close()
            except OSError:
                pass

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.requests)


def verify_replay_shard(shard_path: Path, sidecar: dict, *, generation: int, worker: int) -> int:
    data = shard_path.read_bytes()
    assert len(data) >= REPLAY_HEADER_SIZE
    unpacked = REPLAY_HEADER.unpack_from(data, 0)
    magic, version, header_size, record_size, flags, count, gen, worker_id, game_id, seed, crc = unpacked
    assert magic == REPLAY_MAGIC and version == REPLAY_VERSION
    assert header_size == REPLAY_HEADER_SIZE and record_size == REPLAY_RECORD_SIZE
    assert flags == 0 and data[40:REPLAY_HEADER_SIZE] == b"\x00" * 24
    assert gen == generation and worker_id == worker
    assert seed == sidecar["seed"]
    assert count == sidecar["records"] == sidecar["plies"]
    assert game_id == sidecar["game"]
    payload = data[REPLAY_HEADER_SIZE:]
    assert len(payload) == count * REPLAY_RECORD_SIZE
    assert (zlib.crc32(payload) & 0xFFFFFFFF) == crc == sidecar["crc32"]
    # Every record carries its own CRC32 over the first 816 bytes and the
    # legal-move fields at offsets 300..815 (v3 layout).
    for index in range(count):
        row = payload[index * REPLAY_RECORD_SIZE : (index + 1) * REPLAY_RECORD_SIZE]
        stored = struct.unpack_from("<I", row, 816)[0]
        assert (zlib.crc32(row[:816]) & 0xFFFFFFFF) == stored, index
        legal_count = struct.unpack_from("<H", row, 300)[0]
        reserved = struct.unpack_from("<H", row, 302)[0]
        assert reserved == 0, index
        assert 0 <= legal_count <= MAX_LEGAL, (index, legal_count)
        legal = struct.unpack_from(f"<{MAX_LEGAL}H", row, REPLAY_LEGAL_OFFSET)
        active = legal[:legal_count]
        assert all(0 <= value <= MAX_POLICY_INDEX for value in active), index
        assert len(set(active)) == legal_count, index
        assert all(value == INVALID_POLICY_INDEX for value in legal[legal_count:]), index
        policy_index = struct.unpack_from(f"<{REPLAY_TOPK}H", row, ENCODED_BYTES)
        targets = {value for value in policy_index if value != INVALID_POLICY_INDEX}
        assert targets <= set(active), index
    return count


def default_binary(name: str) -> Path | None:
    env_value = os.environ.get("CHESSGO_" + name.upper().replace("-", "_"))
    root = Path(__file__).resolve().parents[2]
    candidates = []
    if env_value:
        candidates.append(Path(env_value))
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates.extend(
        [
            root / "build" / exe,
            root / "build" / "Release" / exe,
            root / "build" / "Debug" / exe,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def run_smoke(selfplay: Path, match: Path) -> dict:
    server = MockInferenceServer().start()
    work = Path(tempfile.mkdtemp(prefix="chessgo_protocol_smoke_"))
    try:
        # 1. chessgo-selfplay with neural evaluator writes valid shards + sidecars.
        output_dir = work / "selfplay"
        output_dir.mkdir()
        command = [
            str(selfplay),
            "--evaluator",
            "neural",
            "--games",
            "1",
            "--visits",
            "4",
            "--batch",
            "2",
            "--max-plies",
            "12",
            "--temperature-plies",
            "4",
            "--seed",
            "7",
            "--worker-id",
            "1",
            "--generation",
            "3",
            "--output-dir",
            str(output_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
            "--model-id",
            "0",
            "--timeout-ms",
            "5000",
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        assert completed.returncode == 0, f"selfplay failed: {completed.stderr}\n{completed.stdout}"
        summary = last_json_line(completed.stdout)
        assert summary["games"] == 1
        assert 1 <= summary["positions"] <= 12
        assert summary["whiteWins"] + summary["blackWins"] + summary["draws"] == 1
        sidecars = sorted(output_dir.glob("*.cgr.json"))
        assert len(sidecars) == 1, sidecars
        sidecar = json.loads(sidecars[0].read_text(encoding="utf-8"))
        shard_path = output_dir / sidecar["file"]
        assert shard_path.is_file()
        records = verify_replay_shard(shard_path, sidecar, generation=3, worker=1)
        assert records == summary["positions"]
        assert sidecar["generation"] == 3 and sidecar["worker"] == 1
        selfplay_requests = server.snapshot()
        assert selfplay_requests, "self-play sent no requests"
        assert all(r["model_id"] == 0 for r in selfplay_requests)
        assert all(1 <= r["batch"] <= 2 for r in selfplay_requests)
        assert sum(r["with_moves"] for r in selfplay_requests) > 0
        print(f"[ok] chessgo-selfplay neural protocol ({records} positions, {len(selfplay_requests)} requests)")

        # 2. chessgo-match: neural candidate (model_id 5) vs random opponent.
        details_path = work / "match_details.jsonl"
        command = [
            str(match),
            "--games",
            "2",
            "--visits",
            "4",
            "--batch",
            "2",
            "--max-plies",
            "12",
            "--opening-plies",
            "2",
            "--seed",
            "11",
            "--candidate",
            "neural",
            "--candidate-host",
            "127.0.0.1",
            "--candidate-port",
            str(server.port),
            "--candidate-model-id",
            "5",
            "--candidate-timeout-ms",
            "5000",
            "--opponent",
            "random",
            "--details-out",
            str(details_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        assert completed.returncode == 0, f"match failed: {completed.stderr}\n{completed.stdout}"
        match_summary = last_json_line(completed.stdout)
        assert match_summary["games"] == 2
        assert match_summary["wins"] + match_summary["losses"] + match_summary["draws"] == 2
        assert 0.0 <= match_summary["score"] <= 1.0
        lines = [json.loads(line) for line in details_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 2
        assert lines[0]["candidateIsWhite"] is True and lines[1]["candidateIsWhite"] is False
        match_requests = server.snapshot()[len(selfplay_requests) :]
        assert match_requests, "match sent no neural requests"
        assert all(r["model_id"] == 5 for r in match_requests)
        assert all(1 <= r["batch"] <= 2 for r in match_requests)
        assert sum(r["with_moves"] for r in match_requests) > 0
        assert not server.errors, server.errors
        print(f"[ok] chessgo-match neural protocol ({len(match_requests)} requests, score {match_summary['score']})")

        # 3. Mixed-featureset match: legacy 56-plane candidate vs current
        # 20-plane opponent through one server (old model vs new model).
        before = len(server.snapshot())
        command = [
            str(match),
            "--games",
            "2",
            "--visits",
            "4",
            "--batch",
            "2",
            "--max-plies",
            "12",
            "--opening-plies",
            "2",
            "--seed",
            "13",
            "--candidate",
            "neural",
            "--candidate-host",
            "127.0.0.1",
            "--candidate-port",
            str(server.port),
            "--candidate-model-id",
            "6",
            "--candidate-featureset",
            "history56",
            "--opponent",
            "neural",
            "--opponent-host",
            "127.0.0.1",
            "--opponent-port",
            str(server.port),
            "--opponent-model-id",
            "7",
            "--opponent-featureset",
            "nohistory20",
            "--details-out",
            str(details_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        assert completed.returncode == 0, f"mixed-featureset match failed: {completed.stderr}\n{completed.stdout}"
        mixed_summary = last_json_line(completed.stdout)
        assert mixed_summary["games"] == 2
        assert mixed_summary["candidateFeatureset"] == "history56"
        assert mixed_summary["opponentFeatureset"] == "nohistory20"
        mixed_requests = server.snapshot()[before:]
        assert mixed_requests, "mixed match sent no requests"
        assert {r["model_id"] for r in mixed_requests} == {6, 7}
        assert all(r["input_planes"] == (56 if r["model_id"] == 6 else 20) for r in mixed_requests)
        assert not server.errors, server.errors
        print(f"[ok] chessgo-match mixed featuresets (56p vs 20p, {len(mixed_requests)} requests)")
        print("Neural protocol smoke test passed")
        return {"selfplay": summary, "match": match_summary, "requests": len(server.snapshot())}
    finally:
        server.stop()
        import shutil

        shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfplay", type=Path, default=None)
    parser.add_argument("--match", type=Path, default=None)
    args = parser.parse_args(argv)
    selfplay = args.selfplay or default_binary("chessgo-selfplay")
    match = args.match or default_binary("chessgo-match")
    if selfplay is None or not selfplay.is_file():
        print(f"error: chessgo-selfplay binary not found: {selfplay}", file=sys.stderr)
        return 2
    if match is None or not match.is_file():
        print(f"error: chessgo-match binary not found: {match}", file=sys.stderr)
        return 2
    try:
        run_smoke(selfplay, match)
    except AssertionError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
