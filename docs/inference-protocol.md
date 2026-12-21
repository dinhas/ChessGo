# Neural inference protocol (CGN1, version 2)

C++ self-play and match processes request network evaluations from a Python
PyTorch inference server over a local TCP connection. The wire format is
implemented twice and kept in sync:

- C++ client: `cpp/include/chessgo/neural_client.hpp`,
  `cpp/src/neural_client.cpp`
- Python server/client framing: `python/chessgo/protocol.py`,
  `python/chessgo/inference_server.py`

All integers and floats are **little-endian**. A connection carries a sequence
of synchronous request/response pairs: the client sends one request frame and
reads one response frame before sending the next. Multiple C++ worker processes
may connect at once; the server coalesces their requests into shared forward
passes.

## 1. Constants

| Name | Value | Meaning |
|---|---|---|
| magic | `0x314E4743` | bytes `CGN1` in both directions |
| version | `2` (requests; `1` still accepted by the server for legacy binaries) | protocol version |
| max batch | `256` | positions per request / response |
| max legal moves | `256` | legal entries per position (a chess position has at most 218) |
| max policy index | `20479` | `(4 << 12) \| (63 << 6) \| 63` |

## 2. Request frame (client → server)

Header, 24 bytes (v2; v1 frames are the first 16 bytes only):

| Offset | Type | Field |
|---:|---|---|
| 0 | u32 | magic `0x314E4743` |
| 4 | u32 | version `2` (`1` for legacy frames without the fields below) |
| 8 | u32 | `batch` (1..256) |
| 12 | u32 | `model_id` (uint32; selects a model registered on the server) |
| 16 | u32 | `input_planes` (20 current no-history, or 56 legacy history) |
| 20 | u32 | `encoded_bytes` (`input_planes * 8`: 160 or 448) |

The two featureset fields are what let one server serve a legacy 56-plane
checkpoint and a current 20-plane checkpoint side by side (old-vs-new
matches): each C++ client process declares its model's featureset
(`--featureset` on `chessgo-uci`, `--candidate-featureset` /
`--opponent-featureset` on `chessgo-match`) and encodes accordingly. For v1
frames the server resolves the position size from the registered model's
stem width instead.

Then `batch` position blocks, concatenated:

| Field | Size | Meaning |
|---|---:|---|
| `planes` | `encoded_bytes` | encoded position (`docs/encoding.md`; legacy layout in §5) |
| `legal_count` | u16 | number of legal moves (0..256) |
| `legal_index` | `legal_count × u16` | canonical policy indices of the legal moves, in the order the search expects probabilities back |

## 3. Response frame (server → client)

Header, 12 bytes:

| Offset | Type | Field |
|---:|---|---|
| 0 | u32 | magic `0x314E4743` |
| 4 | u32 | version (echoes the request version; clients accept `1` or `2`) |
| 8 | u32 | `batch` (must equal the request batch) |

Then `batch` evaluation blocks:

| Field | Size | Meaning |
|---|---:|---|
| `value` | f32 | expected outcome for the side to move in `[-1, 1]` (win positive) |
| `count` | u16 | number of returned probabilities (must equal the request's `legal_count`) |
| `probability` | `count × f32` | softmax probabilities over the legal moves, same order as the request indices |

The server computes `value = P(win) - P(loss)` from the WDL head and a softmax
over exactly the gathered legal action logits (see `docs/encoding.md`), so
probabilities are non-negative and sum to 1 for any position with at least one
legal move.

## 4. Client behaviour (C++)

- `NeuralClient` connects lazily on the first `evaluate()` call, so constructing
  an evaluator before the server is ready cannot fail.
- Socket send/receive timeouts default to 30000 ms (`--timeout-ms` on
  `chessgo-selfplay` and `chessgo-match`). `timeoutMs <= 0` resets to 30000.
- A request is encoded into one buffer and sent with `sendAll()` (partial
  sends/reads and `EINTR` handled).
- On a **transport** failure (connect/send/receive error including timeout),
  the client closes the socket and retries the request once from a fresh
  connection. Protocol errors (bad magic/version, batch or legal-count
  mismatch) are not retried.
- `NeuralEvaluator` adapts the client to `BatchedEvaluator`: for each
  `EvaluationRequest` it encodes the current board in the client's featureset
  (20-plane no-history by default — ADR-011; 56-plane history for legacy
  checkpoints, using the request's `PositionHistory`, which MCTS maintains
  along every search path), maps each legal move through
  `policyIndex(move, sideToMove)` in legal-move order, and returns the response
  value/policy as an `Evaluation`. `MCTS::simulateBatch()` sends all collected
  leaf positions of a search batch in one protocol request.
- Wire helpers are also exercised by a stdlib-only mock server in
  `python/tests/test_neural_protocol_smoke.py` (run in CI against the real
  `chessgo-selfplay` and `chessgo-match` binaries).

## 5. Server behaviour (Python)

`InferenceServer` (`python/chessgo/inference_server.py`):

- Owns one listening socket on `127.0.0.1` (port 0 picks an ephemeral port for
  each session) with an accept thread and one handler thread per client
  connection.
- A single inference thread owns the model and device, so all GPU work happens
  on one thread. Handler threads decode incoming requests and enqueue jobs.
- **Coalescing:** the inference thread takes a queued job and gathers further
  jobs with the same `model_id` (up to `max_forward_batch` total positions),
  waiting up to `coalesce_seconds` (`coalesce_ms / 1000`) for more arrivals
  once the queue is empty. Requests for a different model are set aside in a
  pending deque and processed in order. `max_forward_batch` allows combining
  several worker requests even if one request alone is smaller; a single
  request is never split.
- Each forward pass unpacks planes batch-wise, gathers legal logits, computes
  values and legal-move probabilities under `torch.inference_mode()`; on CUDA
  with `inference_amp: true` it runs under float16 autocast and converts outputs
  back to float32. With no CUDA device AMP is disabled.
- **Model registry:** models are stored under integer IDs, each with its own
  `input_planes` (inferred from the checkpoint stem at load time). A request
  whose featureset disagrees with the registered model is rejected with an
  error naming both, instead of silently corrupting the search. The orchestrator
  uses `MODEL_LATEST = 0` for self-play and the candidate side of matches, and
  `MODEL_CHAMPION = 2` for the champion side (ID 1 unused). After each training
  generation the orchestrator calls `register_checkpoint(0, ...)` to swap in
  the new weights; a match can evaluate both IDs through the same server
  instance. `remove_model()` / `model_ids()` manage and inspect the registry.
- Unknown `model_id` fails the affected jobs; the handler reports the error to
  those clients and closes their connections. Protocol errors close the
  offending connection.
- `stats()` reports requests, positions, batches, max batch size, inference
  seconds, failures, positions/s and mean batch size. The orchestrator takes
  deltas around self-play to report inference throughput separately from
  C++/CPU time.

A standalone diagnostic server is available:

```sh
python python/scripts/serve_model.py \
  --model 0=state/checkpoints/gen_000001_step_000020.pt \
  --port 5000 --device cpu
```

It registers the given checkpoint(s), prints the listening address and model
IDs as JSON, and serves until interrupted (`stats()` remains available through
the `InferenceServer` API).

## 6. Why this shape

- It keeps the expensive equipment split clean: C++ on the CPU runs rules,
  MCTS, virtual-loss batching and replay writes; the Python/PyTorch side owns
  the network, inference and training. The boundary is only bit-packed planes,
  legal indices, floats and small metadata.
- A loopback TCP framing works identically on Linux (Kaggle) and Windows
  (laptop/CI) without extra dependencies, and lets several C++ processes share
  one GPU-resident model.
- `model_id` in the request removes the need to restart clients when weights
  are updated, and enables candidate-vs-champion matches on one server.

Self-play workers may interleave several games (`--concurrent-games`): a
C++ coalescing evaluator merges the per-game leaf batches into single
protocol requests (<= 256 positions, the protocol max above), so the wire
format is unchanged; the Python server further coalesces across workers.
Training and evaluation still run sequentially per generation (see
ADR-005/ADR-008). Larger visit campaigns, neural UCI evaluation and optional
post-v1 RL work remain Phase 3+/post-v1 work.
