"""Framing for the C++ <-> Python neural inference protocol (docs/inference-protocol.md).

All integers are little-endian:

  request  = magic u32 (0x314E4743 "CGN1"), version u32 (1), batch u32, model_id u32,
             then per position: 160 plane bytes, legal_count u16, legal_count x u16 indices
  response = magic u32, version u32, batch u32,
             then per position: value f32, legal_count u16, legal_count x f32 probabilities

The C++ implementation lives in cpp/src/neural_client.cpp; keep the two in sync.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

from .constants import (
    ENCODED_BYTES,
    MAX_NEURAL_BATCH,
    MAX_NEURAL_LEGAL_MOVES,
    MAX_POLICY_INDEX,
    NEURAL_MAGIC,
    NEURAL_VERSION,
)

REQUEST_HEADER = struct.Struct("<IIII")
RESPONSE_HEADER = struct.Struct("<III")
U16 = struct.Struct("<H")
F32 = struct.Struct("<f")
FIXED_RESPONSE = struct.Struct("<fH")


class ProtocolError(ValueError):
    """Malformed or unsupported inference protocol frame."""


@dataclass
class EvalRequest:
    model_id: int
    positions: list[bytes]
    legal_indices: list[list[int]]

    def __post_init__(self) -> None:
        if len(self.positions) != len(self.legal_indices):
            raise ProtocolError("positions and legal_indices must have the same length")


@dataclass
class EvalResponse:
    value: float
    policy: list[float]


def _check_index(index: int) -> int:
    if not isinstance(index, int) or isinstance(index, bool):
        raise ProtocolError(f"policy index must be an int, got {type(index).__name__}")
    if index < 0 or index > MAX_POLICY_INDEX:
        raise ProtocolError(f"policy index out of range: {index}")
    return index


def pack_request(request: EvalRequest) -> bytes:
    batch = len(request.positions)
    if batch <= 0 or batch > MAX_NEURAL_BATCH:
        raise ProtocolError(f"batch size {batch} outside 1..{MAX_NEURAL_BATCH}")
    if not 0 <= request.model_id <= 0xFFFFFFFF:
        raise ProtocolError(f"model_id out of uint32 range: {request.model_id}")
    parts = [REQUEST_HEADER.pack(NEURAL_MAGIC, NEURAL_VERSION, batch, request.model_id)]
    for position, legal in zip(request.positions, request.legal_indices):
        if len(position) != ENCODED_BYTES:
            raise ProtocolError(f"position must be {ENCODED_BYTES} bytes, got {len(position)}")
        if len(legal) > MAX_NEURAL_LEGAL_MOVES:
            raise ProtocolError(f"legal move count {len(legal)} exceeds {MAX_NEURAL_LEGAL_MOVES}")
        parts.append(bytes(position))
        parts.append(U16.pack(len(legal)))
        if legal:
            parts.append(struct.pack(f"<{len(legal)}H", *(_check_index(int(i)) for i in legal)))
    return b"".join(parts)


def pack_response(responses: list[EvalResponse]) -> bytes:
    batch = len(responses)
    if batch <= 0 or batch > MAX_NEURAL_BATCH:
        raise ProtocolError(f"batch size {batch} outside 1..{MAX_NEURAL_BATCH}")
    parts = [RESPONSE_HEADER.pack(NEURAL_MAGIC, NEURAL_VERSION, batch)]
    for response in responses:
        count = len(response.policy)
        if count > MAX_NEURAL_LEGAL_MOVES:
            raise ProtocolError(f"policy length {count} exceeds {MAX_NEURAL_LEGAL_MOVES}")
        parts.append(FIXED_RESPONSE.pack(float(response.value), count))
        if count:
            parts.append(struct.pack(f"<{count}f", *(float(p) for p in response.policy)))
    return b"".join(parts)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly ``size`` bytes or raise ConnectionError on EOF."""
    if size < 0:
        raise ValueError("size must be non-negative")
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("peer closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _unpack_header(data: bytes, struct_type: struct.Struct) -> tuple[int, ...]:
    if len(data) != struct_type.size:
        raise ProtocolError("truncated header")
    return struct_type.unpack(data)


def read_request(sock: socket.socket) -> EvalRequest:
    header = _unpack_header(recv_exact(sock, REQUEST_HEADER.size), REQUEST_HEADER)
    magic, version, batch, model_id = header
    if magic != NEURAL_MAGIC:
        raise ProtocolError(f"bad request magic 0x{magic:08X}")
    if version != NEURAL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if batch <= 0 or batch > MAX_NEURAL_BATCH:
        raise ProtocolError(f"batch size {batch} outside 1..{MAX_NEURAL_BATCH}")
    positions: list[bytes] = []
    legal_indices: list[list[int]] = []
    for _ in range(batch):
        positions.append(recv_exact(sock, ENCODED_BYTES))
        (count,) = U16.unpack(recv_exact(sock, U16.size))
        if count > MAX_NEURAL_LEGAL_MOVES:
            raise ProtocolError(f"legal move count {count} exceeds {MAX_NEURAL_LEGAL_MOVES}")
        if count:
            legal_indices.append(list(struct.unpack(f"<{count}H", recv_exact(sock, count * 2))))
        else:
            legal_indices.append([])
    return EvalRequest(model_id=model_id, positions=positions, legal_indices=legal_indices)


def read_response(sock: socket.socket) -> list[EvalResponse]:
    header = _unpack_header(recv_exact(sock, RESPONSE_HEADER.size), RESPONSE_HEADER)
    magic, version, batch = header
    if magic != NEURAL_MAGIC:
        raise ProtocolError(f"bad response magic 0x{magic:08X}")
    if version != NEURAL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if batch <= 0 or batch > MAX_NEURAL_BATCH:
        raise ProtocolError(f"batch size {batch} outside 1..{MAX_NEURAL_BATCH}")
    responses: list[EvalResponse] = []
    for _ in range(batch):
        value, count = FIXED_RESPONSE.unpack(recv_exact(sock, FIXED_RESPONSE.size))
        if count > MAX_NEURAL_LEGAL_MOVES:
            raise ProtocolError(f"policy length {count} exceeds {MAX_NEURAL_LEGAL_MOVES}")
        policy = list(struct.unpack(f"<{count}f", recv_exact(sock, count * 4))) if count else []
        responses.append(EvalResponse(value=float(value), policy=[float(p) for p in policy]))
    return responses


def send_request(sock: socket.socket, request: EvalRequest) -> None:
    sock.sendall(pack_request(request))


def send_response(sock: socket.socket, responses: list[EvalResponse]) -> None:
    sock.sendall(pack_response(responses))


class NeuralClient:
    """Small synchronous Python client for tests, scripts and diagnostics."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5000, timeout: float | None = 30.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None

    def connect(self) -> None:
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "NeuralClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def evaluate(self, request: EvalRequest) -> list[EvalResponse]:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        send_request(self._sock, request)
        return read_response(self._sock)
