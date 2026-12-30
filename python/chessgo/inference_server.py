"""Multi-threaded TCP inference server for the C++ self-play / match clients.

One inference thread owns the GPU: connection handler threads submit decoded
requests to a queue, and the inference thread coalesces queued requests from
several C++ workers into as few forward passes as possible (up to
``max_forward_batch`` positions). Models are stored in a registry keyed by the
``model_id`` field of the protocol, so a match can evaluate a candidate and a
previous/champion checkpoint against each other through one server.

See docs/inference-protocol.md for the wire format.
"""

from __future__ import annotations

import array
import collections
import contextlib
import io
import logging
import os
import queue
import socket
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .constants import INPUT_PLANES, encoded_bytes_for_planes, featureset_for_planes
from .encoding import _UNPACK_LUT_F32, unpack_planes_batch_float32
from .model import ChessNet, gather_action_logits, wdl_to_value
from .protocol import EvalRequest, EvalResponse, ProtocolError, read_request, send_response
from .trainer import load_model_from_checkpoint, resolve_device

LOGGER = logging.getLogger(__name__)


class _OnnxExportWrap(torch.nn.Module):
    """Export shell for ONNX: ChessNet.forward -> (base_logits, wdl_logits).

    The promotion bias is a plain parameter read separately by the server,
    so the exported graph is exactly the trunk + policy/value heads.
    """

    def __init__(self, model: ChessNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(x)
        return output.base_logits, output.wdl_logits


@dataclass
class _Job:
    request: EvalRequest
    done: threading.Event = field(default_factory=threading.Event)
    responses: list[EvalResponse] | None = None
    error: BaseException | None = None


class InferenceServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        device: str | torch.device = "cpu",
        amp: bool = False,
        max_forward_batch: int = 512,
        coalesce_seconds: float = 0.0005,
        models: dict[int, ChessNet] | None = None,
        zero_planes_by_model: dict[int, tuple[int, ...]] | None = None,
        use_onnx_cpu: bool = False,
        use_compile: bool = False,
        channels_last: bool = False,
        eval_cache_size: int = 50_000,
    ) -> None:
        if max_forward_batch <= 0:
            raise ValueError("max_forward_batch must be positive")
        self.host = host
        self.device = resolve_device(device)
        self.use_amp = bool(amp and self.device.type == "cuda")
        # Optional CPU fast path: export each registered ChessNet to ONNX
        # (fp32, same weights/graph) and evaluate with ONNX Runtime's CPU
        # kernels instead of eager PyTorch. Semantics are unchanged — same
        # trunk/heads, same gather/softmax/WDL tail below; only the kernel
        # implementations differ (measured ~1.9x forward speed at batch 4
        # on the dev laptop). Any failure (onnxruntime/onnx not installed,
        # export error) falls back to eager PyTorch for that model.
        self.use_onnx_cpu = bool(use_onnx_cpu and self.device.type == "cpu")
        # Optional torch.compile'd inference model (CUDA): eager dispatch
        # overhead dominates at the small/medium batches self-play produces
        # (~200-op forward); compilation is warmup-verified at registration
        # with eager fallback. channels_last converts weights+inputs to
        # NHWC (tensor-core friendly; measured big win for the trainer).
        self.use_compile = bool(use_compile and self.device.type == "cuda")
        self.use_channels_last = bool(channels_last and self.device.type == "cuda")
        self._onnx_sessions: dict[int, Any] = {}
        self._onnx_promo_bias: dict[int, torch.Tensor] = {}
        self.max_forward_batch = int(max_forward_batch)
        self.coalesce_seconds = max(0.0, float(coalesce_seconds))

        self._models: dict[int, ChessNet] = {}
        # Per-model input planes forced to zero before the forward pass. This
        # is an inference-only train/play alignment knob (e.g. a checkpoint
        # trained with FEN counters fixed at "0 1" never saw halfmove or
        # repetition planes 17-19 vary); encoding itself stays authoritative.
        self._zero_planes_by_model: dict[int, tuple[int, ...]] = {}
        if zero_planes_by_model:
            for zero_model_id, zero_planes in zero_planes_by_model.items():
                self._zero_planes_by_model[int(zero_model_id)] = self._validate_zero_planes(zero_planes)
        self._models_lock = threading.Lock()
        # Exact position-evaluation cache, per model_id: (encoded position
        # bytes + packed legal indices) -> (value, policy as float32 array).
        # MCTS trees revisit the same boards constantly (transpositions within
        # one search, and subtree positions again on the next move's search),
        # and the network is a pure function of (position, legal list, model
        # weights, zero-plane mask), so a hit returns bit-identical results
        # without a forward pass. Entries are dropped whenever the weights or
        # mask for a model change (register/remove/set_zero_planes). The cap
        # is enforced by wholesale eviction (clear-all) - simple and rare
        # enough at the default size. 0 disables the cache entirely.
        if eval_cache_size < 0:
            raise ValueError("eval_cache_size must be >= 0")
        self.eval_cache_size = int(eval_cache_size)
        self._eval_cache: dict[int, dict[bytes, tuple[float, array.array]]] = {}
        self._eval_cache_lock = threading.Lock()
        # Lazily-built device copy of the byte->bits float32 unpack LUT
        # (only touched by the single inference thread).
        self._unpack_lut_device: torch.Tensor | None = None
        if models:
            for model_id, model in models.items():
                self.register_model(model_id, model)

        self._jobs: queue.Queue[_Job] = queue.Queue()
        self._stop_event = threading.Event()
        self._started = False
        self._start_lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._handler_threads: set[threading.Thread] = set()

        self._stats_lock = threading.Lock()
        self._stats = {
            "requests": 0,
            "positions": 0,
            "batches": 0,
            "max_batch_positions": 0,
            "inference_seconds": 0.0,
            "failures": 0,
            "cache_hits": 0,
        }

        self._listen_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen_socket.bind((host, int(port)))
        self._listen_socket.listen(32)
        self._listen_socket.settimeout(0.2)
        self.port = int(self._listen_socket.getsockname()[1])

    # ------------------------------------------------------------------- models
    @staticmethod
    def _validate_zero_planes(planes: tuple[int, ...] | list[int]) -> tuple[int, ...]:
        cleaned: list[int] = []
        for plane in planes:
            if isinstance(plane, bool) or not isinstance(plane, int) or not 0 <= plane <= 255:
                raise ValueError(f"zero plane index out of range: {plane!r}")
            if plane not in cleaned:
                cleaned.append(plane)
        return tuple(sorted(cleaned))

    def set_zero_planes(self, model_id: int, planes: tuple[int, ...] | list[int]) -> None:
        """Force ``planes`` to zero in this model's inputs (matched models only)."""
        if not 0 <= int(model_id) <= 0xFFFFFFFF:
            raise ValueError(f"model_id out of range: {model_id}")
        with self._models_lock:
            self._zero_planes_by_model[int(model_id)] = self._validate_zero_planes(planes)
        # Cached answers were computed under the previous mask.
        self._drop_eval_cache(int(model_id))

    def get_zero_planes(self, model_id: int) -> tuple[int, ...]:
        with self._models_lock:
            return self._zero_planes_by_model.get(int(model_id), ())

    def _drop_eval_cache(self, model_id: int) -> None:
        """Forget cached evaluations for one model (weights/mask changed)."""
        if self.eval_cache_size <= 0:
            return
        with self._eval_cache_lock:
            self._eval_cache.pop(int(model_id), None)

    @staticmethod
    def _eval_cache_key(flat: bytes, legal: list[int], zero_planes: tuple[int, ...]) -> bytes:
        # Masked planes are zeroed before the forward pass, so positions
        # differing only there are the same evaluation for this model -
        # normalize them out of the key (still bit-identical results).
        if zero_planes:
            masked = bytearray(flat)
            for plane in zero_planes:
                masked[plane * 8 : (plane + 1) * 8] = b"\x00" * 8
            flat = bytes(masked)
        return flat + array.array("H", legal).tobytes()

    def _create_onnx_session(self, model: ChessNet) -> tuple[Any, torch.Tensor] | None:
        """Export ``model`` to an in-memory ONNX session, or None on failure."""
        try:
            import onnxruntime as ort

            wrapper = _OnnxExportWrap(model)
            wrapper.eval()
            planes = int(getattr(model, "input_planes", INPUT_PLANES))
            dummy = torch.zeros(1, planes, 8, 8, dtype=torch.float32)
            buffer = io.BytesIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(
                    wrapper,
                    dummy,
                    buffer,
                    input_names=["x"],
                    output_names=["base_logits", "wdl_logits"],
                    dynamic_axes={"x": {0: "B"}, "base_logits": {0: "B"}, "wdl_logits": {0: "B"}},
                    opset_version=17,
                    dynamo=False,
                )
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(torch.get_num_threads()))
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # The C++ client does real work (leaf collection/encoding)
            # between RPCs on the same few cores; ORT's spin-waiting intra-op
            # threads steal those cores in the gap. Default spinning off
            # (env CHESSGO_ORT_ALLOW_SPINNING=1 restores ORT's default).
            if os.environ.get("CHESSGO_ORT_ALLOW_SPINNING", "0") != "1":
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(
                buffer.getvalue(),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            promo = model.promo_bias.detach().to(dtype=torch.float32).clone()
            return session, promo
        except Exception as error:  # noqa: BLE001 - eager fallback is always available
            LOGGER.warning("ONNX CPU export unavailable (%s: %s); using eager PyTorch", type(error).__name__, error)
            return None

    def register_model(self, model_id: int, model: ChessNet) -> None:
        if not 0 <= int(model_id) <= 0xFFFFFFFF:
            raise ValueError(f"model_id out of range: {model_id}")
        model.to(self.device)
        if self.use_channels_last:
            model.to(memory_format=torch.channels_last)
        model.eval()
        if self.use_compile:
            try:
                compiled = torch.compile(model, dynamic=True, mode="default")
                planes = int(getattr(model, "input_planes", INPUT_PLANES))
                with torch.inference_mode(), self._autocast():
                    for warmup_batch in (256, 32):
                        dummy = torch.zeros(
                            warmup_batch, planes, 8, 8, device=self.device, dtype=torch.float32
                        )
                        if self.use_channels_last:
                            dummy = dummy.contiguous(memory_format=torch.channels_last)
                        _ = compiled(dummy)
                model = compiled  # type: ignore[assignment]
            except Exception as error:  # noqa: BLE001 - eager fallback always available
                LOGGER.warning(
                    "torch.compile unavailable (%s: %s); using eager inference",
                    type(error).__name__, error,
                )
        with self._models_lock:
            self._models[int(model_id)] = model
        # Cached answers came from the previous weights under this id.
        self._drop_eval_cache(int(model_id))
        if self.use_onnx_cpu:
            created = self._create_onnx_session(model)
            if created is not None:
                session, promo = created
                with self._models_lock:
                    # The model may have been replaced/removed during export.
                    if self._models.get(int(model_id)) is model:
                        self._onnx_sessions[int(model_id)] = session
                        self._onnx_promo_bias[int(model_id)] = promo

    def register_checkpoint(self, model_id: int, path: str) -> ChessNet:
        model = load_model_from_checkpoint(path, self.device)
        self.register_model(model_id, model)
        return model

    def get_model(self, model_id: int) -> ChessNet | None:
        with self._models_lock:
            return self._models.get(int(model_id))

    def remove_model(self, model_id: int) -> None:
        with self._models_lock:
            self._models.pop(int(model_id), None)
            self._zero_planes_by_model.pop(int(model_id), None)
            self._onnx_sessions.pop(int(model_id), None)
            self._onnx_promo_bias.pop(int(model_id), None)
        self._drop_eval_cache(int(model_id))

    def using_onnx_cpu(self, model_id: int) -> bool:
        """True when ``model_id`` is served by the ONNX CPU fast path."""
        with self._models_lock:
            return int(model_id) in self._onnx_sessions

    def model_ids(self) -> list[int]:
        with self._models_lock:
            return sorted(self._models)

    def model_input_planes(self, model_id: int) -> int:
        """Featureset width of a registered model (legacy v1 frame decoding)."""
        model = self.get_model(model_id)
        if model is None:
            # Unknown model: fall back to the current featureset so the frame
            # still parses; _evaluate_jobs then reports the unknown model_id.
            return INPUT_PLANES
        return int(getattr(model, "input_planes", getattr(model.config, "input_planes", INPUT_PLANES)))

    def model_info(self) -> list[dict[str, Any]]:
        with self._models_lock:
            items = sorted(self._models.items())
        info: list[dict[str, Any]] = []
        for model_id, model in items:
            planes = int(getattr(model, "input_planes", getattr(model.config, "input_planes", INPUT_PLANES)))
            try:
                featureset = featureset_for_planes(planes)
            except ValueError:
                featureset = None
            with self._models_lock:
                zero_planes = self._zero_planes_by_model.get(model_id, ())
            info.append(
                {
                    "model_id": model_id,
                    "input_planes": planes,
                    "featureset": featureset,
                    "zero_planes": list(zero_planes),
                }
            )
        return info

    # --------------------------------------------------------------- lifecycle
    def start(self) -> "InferenceServer":
        with self._start_lock:
            if self._started:
                return self
            self._started = True
            self._stop_event.clear()
            inference_thread = threading.Thread(
                target=self._inference_loop, name="chessgo-inference", daemon=True
            )
            accept_thread = threading.Thread(target=self._accept_loop, name="chessgo-accept", daemon=True)
            self._threads = [inference_thread, accept_thread]
            inference_thread.start()
            accept_thread.start()
        return self

    def stop(self) -> None:
        with self._start_lock:
            if not self._started:
                try:
                    self._listen_socket.close()
                except OSError:
                    pass
                return
            self._started = False
            self._stop_event.set()
            try:
                self._listen_socket.close()
            except OSError:
                pass
            with self._connections_lock:
                connections = list(self._connections)
            for connection in connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    connection.close()
                except OSError:
                    pass
            threads, self._threads = self._threads, []
        for thread in threads:
            thread.join(timeout=5.0)

    def __enter__(self) -> "InferenceServer":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict[str, int | float]:
        with self._stats_lock:
            snapshot = dict(self._stats)
        seconds = float(snapshot["inference_seconds"])
        snapshot["positions_per_second"] = float(snapshot["positions"]) / seconds if seconds > 0 else 0.0
        batches = int(snapshot["batches"])
        snapshot["mean_batch_positions"] = float(snapshot["positions"]) / batches if batches > 0 else 0.0
        snapshot["device"] = str(self.device)
        snapshot["amp"] = self.use_amp
        with self._eval_cache_lock:
            snapshot["cache_entries"] = sum(len(entries) for entries in self._eval_cache.values())
        return snapshot

    def reset_stats(self) -> None:
        with self._stats_lock:
            for key in self._stats:
                self._stats[key] = 0.0 if key == "inference_seconds" else 0

    # ------------------------------------------------------------------ network
    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                connection, _address = self._listen_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with self._connections_lock:
                self._connections.add(connection)
            handler = threading.Thread(
                target=self._handle_connection, args=(connection,), name="chessgo-client", daemon=True
            )
            with self._connections_lock:
                self._handler_threads.add(handler)
            handler.start()

    def _handle_connection(self, connection: socket.socket) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    request = read_request(connection, resolve_input_planes=self.model_input_planes)
                except (ConnectionError, OSError):
                    break
                except ProtocolError as error:
                    LOGGER.warning("inference protocol error: %s", error)
                    break
                job = _Job(request=request)
                self._jobs.put(job)
                while not job.done.wait(timeout=0.1):
                    if self._stop_event.is_set():
                        break
                if not job.done.is_set():
                    break
                if job.error is not None:
                    LOGGER.error("inference request failed: %s", job.error)
                    break
                try:
                    send_response(connection, job.responses or [])
                except (OSError, ProtocolError):
                    break
        finally:
            with self._connections_lock:
                self._connections.discard(connection)
                self._handler_threads.discard(threading.current_thread())
            try:
                connection.close()
            except OSError:
                pass

    def _inference_loop(self) -> None:
        pending: collections.deque[_Job] = collections.deque()
        while not (self._stop_event.is_set() and self._jobs.empty() and not pending):
            jobs: list[_Job] = []
            if pending:
                first = pending.popleft()
            else:
                try:
                    first = self._jobs.get(timeout=0.05)
                except queue.Empty:
                    continue
            jobs.append(first)
            model_id = first.request.model_id
            positions_in_batch = len(first.request.positions)

            # Fill from requests that had to wait for a previous forward pass.
            while pending:
                candidate = pending[0]
                if candidate.request.model_id != model_id:
                    break
                if positions_in_batch + len(candidate.request.positions) > self.max_forward_batch:
                    break
                jobs.append(pending.popleft())
                positions_in_batch += len(jobs[-1].request.positions)

            # Briefly wait for requests arriving from other workers so they coalesce.
            if (
                not self._stop_event.is_set()
                and not pending
                and self.coalesce_seconds > 0.0
                and positions_in_batch < self.max_forward_batch
            ):
                deadline = time.monotonic() + self.coalesce_seconds
                while positions_in_batch < self.max_forward_batch:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    try:
                        candidate = self._jobs.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if candidate.request.model_id != model_id:
                        pending.append(candidate)
                        break
                    if positions_in_batch + len(candidate.request.positions) > self.max_forward_batch:
                        pending.append(candidate)
                        break
                    jobs.append(candidate)
                    positions_in_batch += len(candidate.request.positions)

            try:
                responses_per_job = self._evaluate_jobs(jobs)
            except BaseException as error:  # propagate to every waiting client
                with self._stats_lock:
                    self._stats["failures"] += 1
                for job in jobs:
                    job.error = error
                    job.done.set()
                continue
            for job, responses in zip(jobs, responses_per_job):
                job.responses = responses
                job.done.set()

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _unpack_planes(self, raw: np.ndarray, input_planes: int = INPUT_PLANES) -> torch.Tensor:
        """Decode (B, planes*8) packed planes to float32 on the server device.

        CPU uses the NumPy LUT unpack directly to float32. CUDA ships only the
        packed uint8 bytes (32x less host->device data than float32 planes) and
        expands them with the same LUT on-device.
        """
        if self.device.type == "cuda":
            if self._unpack_lut_device is None:
                self._unpack_lut_device = torch.from_numpy(_UNPACK_LUT_F32).to(self.device)
            raw_t = torch.from_numpy(np.array(raw, dtype=np.uint8, copy=True)).to(self.device, non_blocking=True)
            planes = self._unpack_lut_device[raw_t.long()].reshape(raw.shape[0], input_planes, 8, 8)
            if self.use_channels_last:
                planes = planes.contiguous(memory_format=torch.channels_last)
            return planes
        return torch.from_numpy(unpack_planes_batch_float32(raw, input_planes))

    def _evaluate_jobs(self, jobs: list[_Job]) -> list[list[EvalResponse]]:
        model_id = jobs[0].request.model_id
        model = self.get_model(model_id)
        if model is None:
            raise LookupError(f"model_id {model_id} is not registered on the inference server")
        # Jobs in one batch share a model_id (grouped by the inference loop),
        # hence one featureset. Reject a client/model mismatch loudly instead
        # of feeding a 56-plane frame into a 20-plane stem (or vice versa).
        input_planes = int(getattr(model, "input_planes", getattr(model.config, "input_planes", INPUT_PLANES)))
        encoded_bytes = encoded_bytes_for_planes(input_planes)
        for job in jobs:
            if int(job.request.input_planes or input_planes) != input_planes:
                raise ValueError(
                    f"model_id {model_id} expects {input_planes} planes "
                    f"({featureset_for_planes(input_planes)}), got a {job.request.input_planes}-plane request; "
                    "the C++ engine process must be started with the matching --featureset"
                )
            for flat in job.request.positions:
                if len(flat) != encoded_bytes:
                    raise ValueError(f"model_id {model_id} expects {encoded_bytes}-byte positions, got {len(flat)}")

        flats: list[bytes] = []
        legal_lists: list[list[int]] = []
        for job in jobs:
            flats.extend(job.request.positions)
            legal_lists.extend(job.request.legal_indices)
        batch = len(flats)
        if batch == 0:
            return [[] for _ in jobs]

        zero_planes = self.get_zero_planes(model_id)
        if zero_planes:
            out_of_range = [p for p in zero_planes if not 0 <= p < input_planes]
            if out_of_range:
                raise ValueError(
                    f"model_id {model_id} zero_planes {out_of_range} are outside its "
                    f"{input_planes}-plane input"
                )

        # Exact-result cache partition: only positions never evaluated for
        # this (weights, mask) go through the network; repeats (transposed
        # tree nodes, subtree positions re-searched next move) are answered
        # from the cache with bit-identical values/policies. The key appends
        # the legal indices to the fixed-length encoded position, so it is
        # unambiguous. Stats below count forwarded positions/batches.
        computed: dict[bytes, tuple[float, array.array]] = {}
        miss_flats: list[bytes] = []
        miss_legals: list[list[int]] = []
        miss_keys: list[bytes] = []
        cache_hits = 0
        if self.eval_cache_size > 0:
            with self._eval_cache_lock:
                model_cache = self._eval_cache.setdefault(int(model_id), {})
                for flat, legal in zip(flats, legal_lists):
                    key = self._eval_cache_key(flat, legal, zero_planes)
                    if key in computed:
                        cache_hits += 1
                        continue
                    cached = model_cache.get(key)
                    if cached is not None:
                        computed[key] = cached
                        cache_hits += 1
                    else:
                        computed[key] = (0.0, array.array("f"))  # filled after the forward pass
                        miss_keys.append(key)
                        miss_flats.append(flat)
                        miss_legals.append(legal)
        else:
            miss_flats = flats
            miss_legals = legal_lists
        miss_batch = len(miss_flats)

        start = time.perf_counter()
        raw = np.frombuffer(b"".join(miss_flats), dtype=np.uint8).reshape(miss_batch, encoded_bytes)
        planes = self._unpack_planes(raw, input_planes)
        if zero_planes:
            planes[:, list(zero_planes), :, :] = 0
        lengths = np.fromiter(
            (len(legal) for legal in miss_legals), dtype=np.int64, count=miss_batch
        )
        width = max(1, int(lengths.max()) if miss_batch else 0)
        index_np = np.zeros((miss_batch, width), dtype=np.int64)
        mask_np = np.zeros((miss_batch, width), dtype=bool)
        total_legal = int(lengths.sum()) if miss_batch else 0
        if total_legal:
            flat_legal = np.concatenate(
                [np.asarray(legal, dtype=np.int64) for legal in miss_legals if legal]
            )
            starts = np.cumsum(lengths) - lengths
            rows = np.repeat(np.arange(miss_batch), lengths)
            cols = np.arange(total_legal) - np.repeat(starts, lengths)
            index_np[rows, cols] = flat_legal
            mask_np[rows, cols] = True

        values_np = np.zeros(0, dtype=np.float32)
        probabilities_np = np.zeros((0, 0), dtype=np.float32)
        if miss_batch > 0:
            indices = torch.from_numpy(index_np).to(self.device)
            legal_mask = torch.from_numpy(mask_np).to(self.device)

            onnx_session = self._onnx_sessions.get(model_id) if self.use_onnx_cpu else None
            with torch.inference_mode(), self._autocast():
                if onnx_session is not None:
                    # Same fp32 graph as ChessNet.forward via ONNX Runtime;
                    # the gather/softmax/WDL tail below is identical to
                    # ChessNet.evaluate_indices.
                    planes_np = np.ascontiguousarray(planes.numpy(), dtype=np.float32)
                    base_np, wdl_np = onnx_session.run(None, {"x": planes_np})
                    base_logits = torch.from_numpy(np.ascontiguousarray(base_np, dtype=np.float32))
                    wdl_logits = torch.from_numpy(np.ascontiguousarray(wdl_np, dtype=np.float32))
                    logits = gather_action_logits(base_logits, self._onnx_promo_bias[model_id], indices)
                    logits = logits.masked_fill(~legal_mask, float("-inf"))
                    probabilities = torch.nan_to_num(torch.softmax(logits, dim=-1), nan=0.0)
                    values = wdl_to_value(wdl_logits)
                else:
                    values, probabilities = model.evaluate_indices(planes, indices, legal_mask)
                # One host transfer for value+probabilities (value becomes
                # column 0) instead of two synchronizing copies per batch.
                packed = torch.cat(
                    [values.to(dtype=torch.float32).unsqueeze(1), probabilities.to(dtype=torch.float32)], dim=1
                )
                packed_np = packed.to("cpu").numpy()
                values_np = packed_np[:, 0]
                probabilities_np = packed_np[:, 1:]

        elapsed = time.perf_counter() - start

        if self.eval_cache_size > 0 and miss_batch > 0:
            for row, key in enumerate(miss_keys):
                count = len(miss_legals[row])
                # Row-wise tolist() (C loop) instead of per-element float().
                policy = (
                    array.array("f", probabilities_np[row, :count].tolist()) if count else array.array("f")
                )
                computed[key] = (float(values_np[row]), policy)
            with self._eval_cache_lock:
                model_cache = self._eval_cache.setdefault(int(model_id), {})
                if len(model_cache) + miss_batch > self.eval_cache_size:
                    model_cache.clear()  # wholesale eviction at the cap
                for key in miss_keys:
                    model_cache[key] = computed[key]

        with self._stats_lock:
            self._stats["requests"] += len(jobs)
            self._stats["positions"] += miss_batch
            if miss_batch > 0:
                self._stats["batches"] += 1
                self._stats["max_batch_positions"] = max(int(self._stats["max_batch_positions"]), miss_batch)
                self._stats["inference_seconds"] += elapsed
            self._stats["cache_hits"] += cache_hits

        # Cache-off fast path: one C-loop tolist() for the whole batch instead
        # of per-row NumPy scalar/slice conversions in the assembly loop below.
        values_list: list[float] = []
        prob_rows: list[list[float]] = []
        if self.eval_cache_size <= 0 and miss_batch > 0:
            values_list = values_np.tolist()
            prob_rows = probabilities_np.tolist()

        responses_per_job: list[list[EvalResponse]] = []
        offset = 0
        for job in jobs:
            job_responses: list[EvalResponse] = []
            for flat, legal in zip(job.request.positions, job.request.legal_indices):
                count = len(legal)
                if self.eval_cache_size > 0:
                    key = self._eval_cache_key(flat, legal, zero_planes)
                    value, policy = computed[key]
                    job_responses.append(EvalResponse(value=value, policy=policy.tolist()))
                else:
                    job_responses.append(
                        EvalResponse(value=values_list[offset], policy=prob_rows[offset][:count])
                    )
                offset += 1
            responses_per_job.append(job_responses)
        return responses_per_job
