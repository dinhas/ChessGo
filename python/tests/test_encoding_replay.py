from __future__ import annotations

import json

import numpy as np
import pytest

from chessgo.constants import ENCODED_BYTES, INVALID_POLICY_INDEX, REPLAY_TOPK
from chessgo.encoding import (
    decode_policy_index,
    encode_policy_index,
    pack_planes,
    unpack_planes,
    unpack_planes_batch,
)
from chessgo.replay import (
    ReplayBuffer,
    ReplayFormatError,
    load_sidecar_entries,
    make_synthetic_shard,
    read_replay_header,
    read_replay_shard,
    write_replay_shard,
)


def test_pack_unpack_roundtrip_and_bit_order() -> None:
    planes = np.zeros((56, 8, 8), dtype=np.uint8)
    planes[0, 0, 0] = 1  # a1 on plane 0 -> byte 0 bit 0
    planes[0, 3, 5] = 1  # f4 -> rank 3 byte 3 bit 5
    planes[47, 7, 7] = 1  # h8 on the last history plane
    planes[55, 1, 2] = 1  # padding plane still round-trips
    packed = pack_planes(planes)
    assert len(packed) == ENCODED_BYTES
    assert packed[0] == 0b00000001
    assert packed[3] == 0b00100000
    assert packed[47 * 8 + 7] == 0b10000000
    assert packed[55 * 8 + 1] == 0b00000100
    unpacked = unpack_planes(packed)
    assert unpacked.shape == (56, 8, 8)
    np.testing.assert_array_equal(unpacked, planes)

    shifted = np.roll(planes, 1, axis=1)
    batch = np.stack([planes, shifted])
    batch_bytes = np.stack(
        [
            np.frombuffer(pack_planes(planes), dtype=np.uint8),
            np.frombuffer(pack_planes(shifted), dtype=np.uint8),
        ]
    )
    unpacked_batch = unpack_planes_batch(batch_bytes)
    np.testing.assert_array_equal(unpacked_batch, batch)
    with pytest.raises(ValueError):
        unpack_planes(b"short")
    with pytest.raises(ValueError):
        pack_planes(np.zeros((55, 8, 8), dtype=np.uint8))


def test_policy_index_roundtrip() -> None:
    for from_sq in (0, 12, 63):
        for to_sq in (0, 37, 63):
            for promo in range(5):
                index = encode_policy_index(from_sq, to_sq, promo)
                parts = decode_policy_index(index)
                assert parts.from_square == from_sq
                assert parts.to_square == to_sq
                assert parts.promo_class == promo
                assert parts.base_index == from_sq * 64 + to_sq
                assert parts.action_index == promo * 4096 + from_sq * 64 + to_sq
    # Castling is encoded as the king's destination square (g1/c1 oriented).
    assert decode_policy_index(encode_policy_index(4, 6)).to_square == 6
    with pytest.raises(ValueError):
        decode_policy_index(0xFFFF)
    with pytest.raises(ValueError):
        decode_policy_index(5 << 12)
    with pytest.raises(ValueError):
        encode_policy_index(64, 0)


def test_replay_shard_roundtrip_crc_and_sidecar(tmp_path) -> None:
    path = tmp_path / "shard_0_0_0.cgr"
    count = 5
    rng = np.random.default_rng(7)
    planes = rng.integers(0, 256, size=(count, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((count, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_prob = np.zeros((count, REPLAY_TOPK), dtype=np.uint16)
    policy_index[:, 0] = [0, 4099, 8192, 12290, 19519]
    policy_prob[:, 0] = [65535, 40000, 32768, 10000, 1]
    values = np.array([-1, 0, 1, 1, -1], dtype=np.int8)
    info = write_replay_shard(
        path,
        planes=planes,
        policy_index=policy_index,
        policy_probability=policy_prob,
        values=values,
        generation=3,
        worker_id=2,
        game_id=0x02000001,
        seed=123456789,
    )
    assert info.record_count == count
    assert path.stat().st_size == 64 + count * 592

    header = read_replay_header(path)
    assert header.record_count == count
    assert header.generation == 3
    assert header.worker_id == 2
    assert header.seed == 123456789

    parsed_info, records = read_replay_shard(path, verify_records=True)
    assert parsed_info.crc32 == info.crc32 == header.crc32
    np.testing.assert_array_equal(records["planes"], planes)
    np.testing.assert_array_equal(records["policy_index"], policy_index)
    np.testing.assert_array_equal(records["policy_probability"], policy_prob)
    np.testing.assert_array_equal(records["value"], values)
    np.testing.assert_array_equal(records["ply"], np.arange(count))
    assert records["game_id"].tolist() == [0x02000001] * count
    assert records["generation"].tolist() == [3] * count

    sidecar = {
        "file": path.name,
        "records": count,
        "crc32": info.crc32,
        "generation": 3,
        "worker": 2,
        "game": 0x02000001,
        "seed": 123456789,
        "result": 1,
        "reason": "checkmate",
        "adjudicated": False,
        "plies": count,
    }
    (tmp_path / (path.name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    entries = load_sidecar_entries(tmp_path)
    assert len(entries) == 1
    assert entries[0]["file"] == path.name
    assert entries[0]["sidecar"] == path.name + ".json"
    assert entries[0]["size_bytes"] == path.stat().st_size

    # Flip one payload byte: both shard CRC and (after recomputing nothing) read fail.
    corrupted = bytearray(path.read_bytes())
    corrupted[64 + 588] ^= 0xFF
    bad_path = tmp_path / "bad.cgr"
    bad_path.write_bytes(bytes(corrupted))
    with pytest.raises(ReplayFormatError):
        read_replay_shard(bad_path)

    # Sidecar mismatch is caught during cross-check.
    sidecar["records"] = count + 1
    (tmp_path / (path.name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(ReplayFormatError):
        load_sidecar_entries(tmp_path)


def test_write_replay_shard_rejects_invalid_policies(tmp_path) -> None:
    planes = np.zeros((1, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((1, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_prob = np.zeros((1, REPLAY_TOPK), dtype=np.uint16)
    policy_index[0, 0] = 5 << 12
    with pytest.raises(ValueError):
        write_replay_shard(
            tmp_path / "bad.cgr",
            planes=planes,
            policy_index=policy_index,
            policy_probability=policy_prob,
            values=np.zeros(1, dtype=np.int8),
        )
    policy_index[0, 0] = INVALID_POLICY_INDEX
    policy_prob[0, 0] = 1
    with pytest.raises(ValueError):
        write_replay_shard(
            tmp_path / "bad.cgr",
            planes=planes,
            policy_index=policy_index,
            policy_probability=policy_prob,
            values=np.zeros(1, dtype=np.int8),
        )


def test_replay_buffer_sampling_and_trimming(tmp_path) -> None:
    shard_a = tmp_path / "a.cgr"
    shard_b = tmp_path / "b.cgr"
    make_synthetic_shard(shard_a, 10, seed=1, generation=0)
    make_synthetic_shard(shard_b, 12, seed=2, generation=1)
    buffer = ReplayBuffer(max_positions=100)
    info = buffer.add_shard_file(shard_a, verify_records=True)
    assert info.record_count == 10
    # Adding the same path again is a no-op.
    assert buffer.add_shard_file(shard_a).record_count == 10
    buffer.add_shard_file(shard_b, verify_records=True)
    assert buffer.total_positions == 22
    assert buffer.stats() == {"shards": 2, "positions": 22, "generations": [0, 1]}

    batch = buffer.sample_batch(16, rng=np.random.default_rng(3))
    assert batch["planes"].shape == (16, 56, 8, 8)
    assert set(np.unique(batch["planes"]).tolist()) <= {0.0, 1.0}
    assert batch["policy_index"].shape == (16, REPLAY_TOPK)
    assert batch["policy_probability"].shape == (16, REPLAY_TOPK)
    assert batch["value"].shape == (16,)
    assert set(np.unique(batch["value"]).tolist()) <= {-1, 0, 1}
    valid = batch["policy_index"] != INVALID_POLICY_INDEX
    assert np.all(batch["policy_probability"][~valid] == 0.0)
    assert np.all((batch["policy_probability"] >= 0.0) & (batch["policy_probability"] <= 1.0))

    trimmed = ReplayBuffer(max_positions=15)
    trimmed.add_shard_file(shard_a)
    trimmed.add_shard_file(shard_b)
    assert trimmed.total_positions == 12
    assert [info.generation for info in trimmed.shard_infos] == [1]
    with pytest.raises(ValueError):
        ReplayBuffer().sample_batch(4)
