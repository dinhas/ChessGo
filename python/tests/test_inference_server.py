from __future__ import annotations

import threading

import numpy as np
import pytest
import torch

from chessgo.constants import ENCODED_BYTES, INPUT_PLANES
from chessgo.encoding import pack_planes
from chessgo.inference_server import InferenceServer
from chessgo.model import ChessNet, ModelConfig
from chessgo.protocol import EvalRequest, NeuralClient
from chessgo.trainer import Trainer, TrainConfig


def _tiny_model(seed: int = 0) -> ChessNet:
    torch.manual_seed(seed)
    return ChessNet(ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4))


def _encoded_positions(count: int, seed: int = 0) -> list[bytes]:
    rng = np.random.default_rng(seed)
    return [pack_planes(rng.integers(0, 2, size=(INPUT_PLANES, 8, 8)).astype(np.uint8)) for _ in range(count)]


def _legal_lists(count: int) -> list[list[int]]:
    return [[(i * 137 + j * 101) % 19520 for j in range(4 + i % 3)] for i in range(count)]


def test_inference_server_model_ids_values_and_policy() -> None:
    model_zero = _tiny_model(1)
    model_one = _tiny_model(2)
    with torch.no_grad():
        # Make the two models produce clearly different values.
        model_zero.value_fc2.bias.copy_(torch.tensor([0.0, 0.0, 0.0]))
        model_one.value_fc2.bias.copy_(torch.tensor([25.0, 0.0, 0.0]))  # ~ -1 value
    server = InferenceServer(
        device="cpu", coalesce_seconds=0.0, max_forward_batch=64, models={0: model_zero, 2: model_one}
    )
    server.start()
    try:
        positions = _encoded_positions(3, seed=4)
        legal = _legal_lists(3)
        for model_id, expected_sign in ((0, 0.0), (2, -1.0)):
            with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
                responses = client.evaluate(EvalRequest(model_id=model_id, positions=positions, legal_indices=legal))
            assert len(responses) == 3
            for response, moves in zip(responses, legal):
                assert len(response.policy) == len(moves)
                assert sum(response.policy) == pytest.approx(1.0, abs=1e-4)
                assert all(p >= 0.0 for p in response.policy)
                if model_id == 0:
                    assert response.value == pytest.approx(0.0, abs=1e-5)
                else:
                    assert response.value == pytest.approx(expected_sign, abs=1e-4)

        # Empty legal move list is answered with an empty policy, not a crash.
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            responses = client.evaluate(
                EvalRequest(model_id=0, positions=[positions[0]], legal_indices=[[]])
            )
        assert len(responses) == 1
        assert responses[0].policy == []
        assert np.isfinite(responses[0].value)

        stats = server.stats()
        assert stats["requests"] == 3
        assert stats["positions"] == 7
        assert stats["batches"] == 3
        assert stats["failures"] == 0
        assert stats["positions_per_second"] > 0
    finally:
        server.stop()


def test_inference_server_hot_swap_and_unknown_model() -> None:
    model = _tiny_model(3)
    server = InferenceServer(device="cpu", coalesce_seconds=0.0, models={0: model})
    server.start()
    try:
        positions = _encoded_positions(1, seed=8)
        legal = [[10, 20, 30]]
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            before = client.evaluate(EvalRequest(model_id=0, positions=positions, legal_indices=legal))
        assert before[0].value == pytest.approx(0.0, abs=1e-5)

        replacement = _tiny_model(4)
        with torch.no_grad():
            replacement.value_fc2.bias.copy_(torch.tensor([25.0, 0.0, 0.0]))
        server.register_model(0, replacement)
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            after = client.evaluate(EvalRequest(model_id=0, positions=positions, legal_indices=legal))
        assert after[0].value == pytest.approx(-1.0, abs=1e-4)
        assert server.model_ids() == [0]

        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            with pytest.raises((ConnectionError, OSError)):
                client.evaluate(EvalRequest(model_id=99, positions=positions, legal_indices=legal))

        # The failed request must not kill the server.
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            again = client.evaluate(EvalRequest(model_id=0, positions=positions, legal_indices=legal))
        assert again[0].value == pytest.approx(-1.0, abs=1e-4)
        assert server.stats()["failures"] == 1
    finally:
        server.stop()


def _run_concurrent_clients(
    server: InferenceServer,
    model_ids: list[int],
    positions_per_client: int,
    *,
    seed_base: int = 100,
) -> tuple[list[list], list[BaseException]]:
    clients = len(model_ids)
    barrier = threading.Barrier(clients)
    errors: list[BaseException] = []
    results: list[list] = [None] * clients  # type: ignore[list-item]

    def worker(index: int) -> None:
        try:
            request = EvalRequest(
                model_id=model_ids[index],
                positions=_encoded_positions(positions_per_client, seed=seed_base + index),
                legal_indices=_legal_lists(positions_per_client),
            )
            with NeuralClient("127.0.0.1", server.port, timeout=20.0) as client:
                client.connect()
                barrier.wait(timeout=10.0)
                results[index] = client.evaluate(request)
        except BaseException as error:  # pragma: no cover - surfaced in assertion below
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
        assert not thread.is_alive()
    return results, errors


def test_inference_server_concurrent_clients_and_coalescing() -> None:
    model = _tiny_model(5)
    server = InferenceServer(device="cpu", coalesce_seconds=0.1, max_forward_batch=64, models={0: model})
    server.start()
    try:
        clients = 4
        per_client = 2
        results, errors = _run_concurrent_clients(server, [0] * clients, per_client)
        assert not errors, errors
        assert all(result is not None and len(result) == per_client for result in results)
        stats = server.stats()
        assert stats["requests"] == clients
        assert stats["positions"] == clients * per_client
        assert stats["failures"] == 0
        # All four clients released together share at least one forward pass, so
        # the server must perform fewer batches than there were requests and at
        # least one batch holds positions from more than one request.
        assert stats["batches"] < clients
        assert stats["max_batch_positions"] > per_client
    finally:
        server.stop()


def test_inference_server_concurrent_mixed_models_stay_separate() -> None:
    model_zero = _tiny_model(1)
    model_two = _tiny_model(2)
    with torch.no_grad():
        model_zero.value_fc2.bias.zero_()
        model_two.value_fc2.bias.copy_(torch.tensor([25.0, 0.0, 0.0]))  # ~ -1 value
    server = InferenceServer(
        device="cpu",
        coalesce_seconds=0.05,
        max_forward_batch=64,
        models={0: model_zero, 2: model_two},
    )
    server.start()
    try:
        clients = 4
        per_client = 2
        model_ids = [0, 2, 0, 2]
        results, errors = _run_concurrent_clients(server, model_ids, per_client, seed_base=200)
        assert not errors, errors
        for index, (model_id, responses) in enumerate(zip(model_ids, results)):
            assert responses is not None and len(responses) == per_client
            expected = 0.0 if model_id == 0 else -1.0
            for response, moves in zip(responses, _legal_lists(per_client)):
                assert response.value == pytest.approx(expected, abs=1e-4)
                assert len(response.policy) == len(moves)
                assert sum(response.policy) == pytest.approx(1.0, abs=1e-4)
        stats = server.stats()
        assert stats["requests"] == clients
        assert stats["positions"] == clients * per_client
        assert stats["failures"] == 0
        # Requests for different model IDs must never share a forward pass:
        # two requests per model, at most two positions each.
        assert stats["batches"] >= 2
        assert stats["max_batch_positions"] <= 2 * per_client
    finally:
        server.stop()


def test_inference_server_register_checkpoint_matches_direct_model(tmp_path) -> None:
    model_cfg = ModelConfig(channels=16, blocks=1, embedding=4, value_channels=4, value_hidden=16, groups=4)
    train_cfg = TrainConfig(batch_size=4, amp=False)
    trainer = Trainer(model_cfg, train_cfg, device="cpu", seed=7)
    trainer.model.eval()
    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(path)
    positions = _encoded_positions(2, seed=55)
    legal = _legal_lists(2)

    server = InferenceServer(device="cpu", coalesce_seconds=0.0)
    server.start()
    try:
        server.register_checkpoint(0, str(path))
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            responses = client.evaluate(EvalRequest(model_id=0, positions=positions, legal_indices=legal))
        flat = np.frombuffer(b"".join(positions), dtype=np.uint8).reshape(2, ENCODED_BYTES)
        from chessgo.encoding import unpack_planes_batch

        planes = torch.from_numpy(unpack_planes_batch(flat).astype(np.float32))
        # Build matching padded legal tensors for direct comparison.
        width = max(len(x) for x in legal)
        idx = torch.zeros((2, width), dtype=torch.int64)
        mask = torch.zeros((2, width), dtype=torch.bool)
        for row, moves in enumerate(legal):
            idx[row, : len(moves)] = torch.tensor(moves)
            mask[row, : len(moves)] = True
        with torch.inference_mode():
            values, probs = trainer.model.evaluate_indices(planes, idx, mask)
        for row, response in enumerate(responses):
            assert response.value == pytest.approx(float(values[row]), abs=1e-5)
            assert response.policy == pytest.approx(probs[row, : len(legal[row])].tolist(), abs=1e-5)
    finally:
        server.stop()


def test_inference_server_eval_cache_hits_and_weight_invalidation() -> None:
    model = _tiny_model(7)
    server = InferenceServer(
        device="cpu", coalesce_seconds=0.0, models={0: model}, eval_cache_size=16
    )
    server.start()
    try:
        positions = _encoded_positions(2, seed=11)
        legal = _legal_lists(2)
        request = EvalRequest(model_id=0, positions=positions, legal_indices=legal)
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            first = client.evaluate(request)
            second = client.evaluate(request)
        assert [r.value for r in second] == [r.value for r in first]
        assert [r.policy for r in second] == [r.policy for r in first]
        stats = server.stats()
        assert stats["cache_hits"] == 2
        assert stats["batches"] == 1
        assert stats["positions"] == 2

        replacement = _tiny_model(8)
        with torch.no_grad():
            replacement.value_fc2.bias.copy_(torch.tensor([25.0, 0.0, 0.0]))
        server.register_model(0, replacement)
        with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
            third = client.evaluate(request)
        assert third[0].value == pytest.approx(-1.0, abs=1e-4)
        stats_after = server.stats()
        assert stats_after["cache_hits"] == 2
        assert stats_after["batches"] == 2
        assert stats_after["positions"] == 4
    finally:
        server.stop()


def test_inference_server_zero_planes_mask_only_registered_model() -> None:
    # Train/play alignment knob: a model registered with zero_planes must see
    # those planes as zero even when the wire position has them set, while an
    # unmasked registration of the same weights sees the original planes.
    model = _tiny_model(11)
    rng = np.random.default_rng(21)
    arrays = [rng.integers(0, 2, size=(INPUT_PLANES, 8, 8)).astype(np.uint8) for _ in range(2)]
    for array in arrays:
        array[17:20] = 1
    masked_arrays = []
    for array in arrays:
        masked = array.copy()
        masked[17:20] = 0
        masked_arrays.append(masked)
    positions = [pack_planes(a) for a in arrays]
    masked_positions = [pack_planes(a) for a in masked_arrays]
    legal = _legal_lists(2)

    server = InferenceServer(
        device="cpu",
        coalesce_seconds=0.0,
        models={0: model, 2: model},
        zero_planes_by_model={2: (17, 18, 19)},
    )
    server.start()
    try:
        assert server.get_zero_planes(2) == (17, 18, 19)
        assert server.get_zero_planes(0) == ()
        info = {entry["model_id"]: entry for entry in server.model_info()}
        assert info[2]["zero_planes"] == [17, 18, 19]
        assert info[0]["zero_planes"] == []

        def evaluate(model_id: int, encoded: list[bytes]):
            with NeuralClient("127.0.0.1", server.port, timeout=10.0) as client:
                return client.evaluate(EvalRequest(model_id=model_id, positions=encoded, legal_indices=legal))

        plain_on_original = evaluate(0, positions)
        masked_on_original = evaluate(2, positions)
        masked_on_masked = evaluate(2, masked_positions)
        # Masked model: setting planes 17-19 on the wire changes nothing.
        for got, expected in zip(masked_on_original, masked_on_masked):
            assert got.value == pytest.approx(expected.value, abs=1e-6)
            assert got.policy == pytest.approx(expected.policy, abs=1e-6)
        # Unmasked model sees the original planes, so its answers differ.
        assert any(
            abs(a.value - b.value) > 1e-4
            or max((abs(x - y) for x, y in zip(a.policy, b.policy)), default=0.0) > 1e-4
            for a, b in zip(plain_on_original, masked_on_original)
        )
    finally:
        server.stop()
