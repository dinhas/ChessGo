"""Framing for the C++ <-> Python neural inference protocol (docs/inference-protocol.md).

All integers are little-endian:

  request v2 = magic u32 (0x314E4743 "CGN1"), version u32 (2), batch u32, model_id u32,
               input_planes u32, encoded_bytes u32,
               then per position: encoded_bytes plane bytes, legal_count u16,
               legal_count x u16 indices
  request v1 = same without the two featureset fields (legacy binaries; the
               position size is resolved from the registered model)
  response   = magic u32, version u32, batch u32,
               then per position: value f32, legal_count u16, legal_count x f32 probabilities

The v2 featureset fields let one server serve a current 20-plane model and a
legacy 56-plane model side by side (old-vs-new matches). The C++ implementation
lives in cpp/src/neural_client.cpp; keep the two in sync.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Any

from .constants import (
    ENCODED_BYTES,
    INPUT_PLANES,
    MAX_NEURAL_BATCH,
    MAX_NEURAL_LEGAL_MOVES,
    MAX_POLICY_INDEX,
    NEURAL_MAGIC,
    NEURAL_VERSION,
    NEURAL_VERSION_LEGACY,
    encoded_bytes_for_planes,
)

REQUEST_HEADER = struct.Struct("<IIII")
REQUEST_HEADER_V2 = struct.Struct("<IIIIII")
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
    # Featureset width of every position in this request (20 current /
    # 56 legacy). Inferred from the position byte length when omitted.
    input_planes: int | None = None

    def __post_init__(self) -> None:
        if len(self.positions) != len(self.legal_indices):
            raise ProtocolError("positions and legal_indices must have the same length")
        if self.input_planes is None:
            if self.positions:
                size = len(self.positions[0])
                if size % 8 != 0:
                    raise ProtocolError(f"position byte length {size} is not a whole number of planes")
                self.input_planes = size // 8
            else:
                self.input_planes = INPUT_PLANES
        try:
            expected = encoded_bytes_for_planes(self.input_planes)
        except ValueError as error:
            raise ProtocolError(str(error)) from error
        for position in self.positions:
            if len(position) != expected:
                raise ProtocolError(
                    f"position must be {expected} bytes for input_planes={self.input_planes}, got {len(position)}"
                )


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
    input_planes = int(request.input_planes or INPUT_PLANES)
    encoded_bytes = encoded_bytes_for_planes(input_planes)
    parts = [
        REQUEST_HEADER_V2.pack(NEURAL_MAGIC, NEURAL_VERSION, batch, request.model_id, input_planes, encoded_bytes)
    ]
    for position, legal in zip(request.positions, request.legal_indices):
        if len(position) != encoded_bytes:
            raise ProtocolError(f"position must be {encoded_bytes} bytes, got {len(position)}")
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


def read_request(
    sock: socket.socket,
    *,
    resolve_input_planes: Any = None,
) -> EvalRequest:
    """Read one request frame.

    v2 frames are self-describing. For legacy v1 frames the position size is
    not on the wire, so ``resolve_input_planes(model_id)`` (supplied by the
    inference server from its model registry) decides it; without a resolver
    the current 20-plane size is assumed, matching pre-v2 Python clients.
    """
    header = _unpack_header(recv_exact(sock, REQUEST_HEADER.size), REQUEST_HEADER)
    magic, version, batch, model_id = header
    if magic != NEURAL_MAGIC:
        raise ProtocolError(f"bad request magic 0x{magic:08X}")
    if version == NEURAL_VERSION:
        extra = _unpack_header(recv_exact(sock, REQUEST_HEADER_V2.size - REQUEST_HEADER.size), struct.Struct("<II"))
        input_planes, encoded_bytes = extra
        try:
            expected = encoded_bytes_for_planes(input_planes)
        except ValueError as error:
            raise ProtocolError(str(error)) from error
        if encoded_bytes != expected:
            raise ProtocolError(f"encoded_bytes {encoded_bytes} != {expected} for input_planes={input_planes}")
    elif version == NEURAL_VERSION_LEGACY:
        if resolve_input_planes is not None:
            input_planes = int(resolve_input_planes(model_id))
            encoded_bytes = encoded_bytes_for_planes(input_planes)
        else:
            input_planes = INPUT_PLANES
            encoded_bytes = ENCODED_BYTES
    else:
        raise ProtocolError(f"unsupported protocol version {version}")
    if batch <= 0 or batch > MAX_NEURAL_BATCH:
        raise ProtocolError(f"batch size {batch} outside 1..{MAX_NEURAL_BATCH}")
    positions: list[bytes] = []
    legal_indices: list[list[int]] = []
    for _ in range(batch):
        positions.append(recv_exact(sock, encoded_bytes))
        (count,) = U16.unpack(recv_exact(sock, U16.size))
        if count > MAX_NEURAL_LEGAL_MOVES:
            raise ProtocolError(f"legal move count {count} exceeds {MAX_NEURAL_LEGAL_MOVES}")
        if count:
            legal_indices.append(list(struct.unpack(f"<{count}H", recv_exact(sock, count * 2))))
        else:
            legal_indices.append([])
    return EvalRequest(model_id=model_id, positions=positions, legal_indices=legal_indices, input_planes=input_planes)


def read_response(sock: socket.socket) -> list[EvalResponse]:
    header = _unpack_header(recv_exact(sock, RESPONSE_HEADER.size), RESPONSE_HEADER)
    magic, version, batch = header
    if magic != NEURAL_MAGIC:
        raise ProtocolError(f"bad response magic 0x{magic:08X}")
    if version not in (NEURAL_VERSION, NEURAL_VERSION_LEGACY):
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
