from __future__ import annotations

import json
import struct
import zlib

import numpy as np
import pytest

from chessgo.constants import (
    ENCODED_BYTES,
    INPUT_PLANES,
    INVALID_POLICY_INDEX,
    MAX_POLICY_INDEX,
    REPLAY_MAX_LEGAL_MOVES,
    REPLAY_RECORD_SIZE,
    REPLAY_TOPK,
    REPLAY_VERSION,
)
from chessgo.encoding import (
    decode_policy_index,
    encode_policy_index,
    pack_planes,
    unpack_planes,
    unpack_planes_batch,
    unpack_planes_batch_float32,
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
    planes = np.zeros((INPUT_PLANES, 8, 8), dtype=np.uint8)
    planes[0, 0, 0] = 1  # a1 on plane 0 -> byte 0 bit 0
    planes[0, 3, 5] = 1  # f4 -> rank 3 byte 3 bit 5
    planes[19, 7, 7] = 1  # h8 on the last plane
    planes[19, 1, 2] = 1  # clock/repetition plane still round-trips
    packed = pack_planes(planes)
    assert len(packed) == ENCODED_BYTES
    assert packed[0] == 0b00000001
    assert packed[3] == 0b00100000
    assert packed[19 * 8 + 7] == 0b10000000
    assert packed[19 * 8 + 1] == 0b00000100
    unpacked = unpack_planes(packed)
    assert unpacked.shape == (INPUT_PLANES, 8, 8)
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
    # The inference server's LUT float32 unpack must be bit-identical.
    np.testing.assert_array_equal(unpack_planes_batch_float32(batch_bytes), batch.astype(np.float32))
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
    legal_count = np.array([3, 4, 2, 5, 3], dtype=np.uint16)
    legal_index = np.full((count, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.uint16)
    legal_choices = [
        [0, 1, 63],
        [4099, 4098, 4100, 5000],
        [8192, 8193],
        [12290, 12291, 12292, 12293, 20000],
        [19519, 19518, 19517],
    ]
    for row, choices in enumerate(legal_choices):
        legal_index[row, : len(choices)] = choices
    values = np.array([-1, 0, 1, 1, -1], dtype=np.int8)
    flags = np.array([0, 1, 2, 3, 1], dtype=np.uint8)
    info = write_replay_shard(
        path,
        planes=planes,
        policy_index=policy_index,
        policy_probability=policy_prob,
        legal_move_count=legal_count,
        legal_move_index=legal_index,
        values=values,
        flags=flags,
        generation=3,
        worker_id=2,
        game_id=0x02000001,
        seed=123456789,
    )
    assert info.record_count == count
    assert info.version == REPLAY_VERSION == 3
    assert path.stat().st_size == 64 + count * REPLAY_RECORD_SIZE == 64 + count * 820

    header = read_replay_header(path)
    assert header.record_count == count
    assert header.generation == 3
    assert header.worker_id == 2
    assert header.seed == 123456789
    assert header.version == 3 and header.record_size == 820

    parsed_info, records = read_replay_shard(path, verify_records=True)
    assert parsed_info.crc32 == info.crc32 == header.crc32
    np.testing.assert_array_equal(records["planes"], planes)
    np.testing.assert_array_equal(records["policy_index"], policy_index)
    np.testing.assert_array_equal(records["policy_probability"], policy_prob)
    np.testing.assert_array_equal(records["legal_move_count"], legal_count)
    np.testing.assert_array_equal(records["legal_move_index"], legal_index)
    np.testing.assert_array_equal(records["reserved"], np.zeros(count, dtype=np.uint16))
    np.testing.assert_array_equal(records["value"], values)
    np.testing.assert_array_equal(records["flags"], flags)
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

    # Flip one payload byte: shard CRC fails.
    corrupted = bytearray(path.read_bytes())
    corrupted[64 + REPLAY_RECORD_SIZE - 4] ^= 0xFF
    bad_path = tmp_path / "bad.cgr"
    bad_path.write_bytes(bytes(corrupted))
    with pytest.raises(ReplayFormatError):
        read_replay_shard(bad_path)

    # Sidecar mismatch is caught during cross-check.
    sidecar["records"] = count + 1
    (tmp_path / (path.name + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(ReplayFormatError):
        load_sidecar_entries(tmp_path)


def test_replay_v3_record_crc_reserved_and_reader_validation(tmp_path) -> None:
    path = tmp_path / "valid.cgr"
    make_synthetic_shard(path, 2, seed=11, generation=1)
    original = path.read_bytes()

    def rewrite_with_crcs(mutate) -> Path:
        data = bytearray(original)
        mutate(data)
        count = struct.unpack_from("<I", data, 12)[0]
        for index in range(count):
            start = 64 + index * REPLAY_RECORD_SIZE
            row = memoryview(data)[start : start + REPLAY_RECORD_SIZE]
            struct.pack_into(
                "<I", data, start + REPLAY_RECORD_SIZE - 4, zlib.crc32(row[: REPLAY_RECORD_SIZE - 4]) & 0xFFFFFFFF
            )
        payload = bytes(data[64:])
        struct.pack_into("<I", data, 36, zlib.crc32(payload) & 0xFFFFFFFF)
        target = tmp_path / "mutated.cgr"
        target.write_bytes(bytes(data))
        return target

    # Payload byte changed and shard CRC recomputed, but record CRC left stale.
    data = bytearray(original)
    data[64 + 3] ^= 0x01
    struct.pack_into("<I", data, 36, zlib.crc32(bytes(data[64:])) & 0xFFFFFFFF)
    stale = tmp_path / "stale_record_crc.cgr"
    stale.write_bytes(bytes(data))
    with pytest.raises(ReplayFormatError, match="record checksum"):
        read_replay_shard(stale)

    # Reserved carries the RL start type (§5.1): 1 is valid with refreshed
    # CRCs and round-trips; values above 7 are rejected on read.
    typed = rewrite_with_crcs(lambda buf: buf.__setitem__(64 + 302, 1))
    _, typed_records = read_replay_shard(typed)
    assert int(typed_records["reserved"][0]) == 1
    reserved = rewrite_with_crcs(lambda buf: buf.__setitem__(64 + 302, 8))
    with pytest.raises(ReplayFormatError, match="reserved"):
        read_replay_shard(reserved)

    # Active legal count/index invariants are also checked on read.
    def invalid_active(buf) -> None:
        buf[64 + 300] = 2  # count=2 but slot 1 remains 0xFFFF padding

    illegal = rewrite_with_crcs(invalid_active)
    with pytest.raises(ReplayFormatError):
        read_replay_shard(illegal)


def test_write_replay_shard_rejects_invalid_policies_and_legal_fields(tmp_path) -> None:
    planes = np.zeros((1, ENCODED_BYTES), dtype=np.uint8)
    policy_index = np.full((1, REPLAY_TOPK), INVALID_POLICY_INDEX, dtype=np.uint16)
    policy_prob = np.zeros((1, REPLAY_TOPK), dtype=np.uint16)
    legal_count = np.array([1], dtype=np.uint16)
    legal_index = np.full((1, REPLAY_MAX_LEGAL_MOVES), INVALID_POLICY_INDEX, dtype=np.uint16)
    legal_index[0, 0] = 5

    def write(**overrides):
        kwargs = {
            "planes": planes,
            "policy_index": policy_index,
            "policy_probability": policy_prob,
            "legal_move_count": legal_count,
            "legal_move_index": legal_index,
            "values": np.zeros(1, dtype=np.int8),
        }
        kwargs.update(overrides)
        return write_replay_shard(tmp_path / "bad.cgr", **kwargs)

    policy_index[0, 0] = 5 << 12
    with pytest.raises(ValueError):
        write()
    policy_index[0, 0] = INVALID_POLICY_INDEX
    policy_prob[0, 0] = 1
    with pytest.raises(ValueError):
        write()
    policy_prob[0, 0] = 0

    # Duplicate target index.
    policy_index[0, 0] = 5
    policy_index[0, 1] = 5
    with pytest.raises(ValueError):
        write()
    policy_index[0, 1] = INVALID_POLICY_INDEX

    # Legal list count over capacity.
    with pytest.raises(ValueError):
        write(legal_move_count=np.array([REPLAY_MAX_LEGAL_MOVES + 1], dtype=np.uint16))
    # Active entry invalid.
    bad = legal_index.copy()
    bad[0, 0] = INVALID_POLICY_INDEX
    with pytest.raises(ValueError):
        write(legal_move_index=bad)
    # Active entry non-canonical.
    bad = legal_index.copy()
    bad[0, 0] = MAX_POLICY_INDEX + 1
    with pytest.raises(ValueError):
        write(legal_move_index=bad)
    # Inactive entry not padded with 0xFFFF.
    bad = legal_index.copy()
    bad[0, 1] = 6
    with pytest.raises(ValueError):
        write(legal_move_index=bad)
    # Duplicate active legal move.
    bad = legal_index.copy()
    bad[0, 1] = 5
    with pytest.raises(ValueError):
        write(legal_move_count=np.array([2], dtype=np.uint16), legal_move_index=bad)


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
    assert buffer.stats() == {
        "shards": 2,
        "positions": 22,
        "rootQPositions": 0,
        "generations": [0, 1],
        "generationMin": 0,
        "generationMax": 1,
        "adjudicatedPositions": 0,
        "adjudicatedFraction": 0.0,
    }

    batch = buffer.sample_batch(16, rng=np.random.default_rng(3))
    assert batch["planes"].shape == (16, INPUT_PLANES, 8, 8)
    assert set(np.unique(batch["planes"]).tolist()) <= {0.0, 1.0}
    assert batch["policy_index"].shape == (16, REPLAY_TOPK)
    assert batch["policy_probability"].shape == (16, REPLAY_TOPK)
    assert batch["legal_move_count"].shape == (16,)
    assert batch["legal_move_index"].shape == (16, REPLAY_MAX_LEGAL_MOVES)
    for key in ("value", "flags", "generation", "game_id", "ply"):
        assert batch[key].shape == (16,)
    assert set(np.unique(batch["value"]).tolist()) <= {-1, 0, 1}
    valid = batch["policy_index"] != INVALID_POLICY_INDEX
    assert np.all(batch["policy_probability"][~valid] == 0.0)
    assert np.all((batch["policy_probability"] >= 0.0) & (batch["policy_probability"] <= 1.0))
    slot_positions = np.arange(REPLAY_MAX_LEGAL_MOVES)[None, :]
    active = slot_positions < batch["legal_move_count"][:, None]
    assert np.all(batch["legal_move_index"][~active] == INVALID_POLICY_INDEX)
    assert np.all((batch["legal_move_index"][active] >= 0) & (batch["legal_move_index"][active] <= MAX_POLICY_INDEX))
    for row in range(16):
        row_active = batch["legal_move_index"][row, active[row]].tolist()
        assert len(row_active) == len(set(row_active))
        target_indices = set(batch["policy_index"][row, valid[row]].tolist())
        assert target_indices <= set(row_active)

    trimmed = ReplayBuffer(max_positions=15)
    trimmed.add_shard_file(shard_a)
    trimmed.add_shard_file(shard_b)
    assert trimmed.total_positions == 12
    assert [info.generation for info in trimmed.shard_infos] == [1]
    with pytest.raises(ValueError):
        ReplayBuffer().sample_batch(4)
    with pytest.raises(ValueError):
        ReplayBuffer(recent_fraction=1.5)
    with pytest.raises(ValueError):
        ReplayBuffer(recent_generations=0)


def test_replay_buffer_recency_mixture_metadata_and_no_replacement(tmp_path) -> None:
    buffer = ReplayBuffer(recent_fraction=0.6, recent_generations=2)
    for generation in range(6):
        shard = tmp_path / f"g{generation}.cgr"
        flags = np.full(10, 2 if generation % 2 else 0, dtype=np.uint8)
        make_synthetic_shard(
            shard,
            10,
            seed=100 + generation,
            generation=generation,
            game_id=1000 + generation,
            flags=flags,
        )
        buffer.add_shard_file(shard, verify_records=True)

    batch = buffer.sample_batch(10, rng=np.random.default_rng(123))
    assert 10 * REPLAY_MAX_LEGAL_MOVES == batch["legal_move_index"].size
    # 60% of the batch (6) comes from the last two generations; 4 from older replay.
    assert np.all(np.isin(batch["generation"][:6], [4, 5]))
    assert np.all(np.isin(batch["generation"][6:], [0, 1, 2, 3]))
    assert np.all(np.isin(batch["flags"], [0, 2]))
    for generation in range(6):
        rows = batch["generation"] == generation
        if np.any(rows):
            assert np.all(batch["game_id"][rows] == 1000 + generation)
    # Both pools are larger than the requested counts, so every sampled row is unique.
    fingerprints = [batch["planes"][row].tobytes() for row in range(10)]
    assert len(set(fingerprints)) == 10
    # A recent_fraction of 1.0 draws exclusively from recent generations.
    recent_only = ReplayBuffer(recent_fraction=1.0, recent_generations=1)
    for path in buffer.shard_paths:
        recent_only.add_shard_file(path)
    recent_batch = recent_only.sample_batch(8, rng=np.random.default_rng(5))
    assert set(recent_batch["generation"].tolist()) == {5}


def test_replay_buffer_root_q_sidecar_and_nan_fallback(tmp_path) -> None:
    plain = tmp_path / "plain.cgr"
    with_q = tmp_path / "with_q.cgr"
    make_synthetic_shard(plain, 10, seed=11, generation=0)
    make_synthetic_shard(with_q, 12, seed=12, generation=1)
    expected_q = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    expected_q[3] = np.nan
    expected_q.astype("<f2").tofile(tmp_path / "with_q.cgr.q")

    buffer = ReplayBuffer(recent_fraction=0.5, recent_generations=1)
    buffer.add_shard_file(plain)
    buffer.add_shard_file(with_q)
    assert buffer.stats()["rootQPositions"] == 12

    batch = buffer.sample_batch(22, rng=np.random.default_rng(1))
    assert batch["root_q"].shape == (22,)
    assert batch["root_q"].dtype == np.float32
    plain_rows = batch["generation"] == 0
    q_rows = batch["generation"] == 1
    assert int(plain_rows.sum()) == 10
    assert int(q_rows.sum()) == 12
    # No sidecar -> NaN root_q (trainer falls back to outcome-only target).
    assert np.all(np.isnan(batch["root_q"][plain_rows]))
    sampled_q = np.sort(batch["root_q"][q_rows][np.isfinite(batch["root_q"][q_rows])])
    expected_sorted = np.sort(expected_q[np.isfinite(expected_q)]).astype("<f2").astype(np.float32)
    np.testing.assert_allclose(sampled_q, expected_sorted, rtol=0, atol=1e-3)
    assert int(np.isnan(batch["root_q"][q_rows]).sum()) == 1

    # A present sidecar with the wrong record count is loud corruption.
    corrupt = tmp_path / "corrupt.cgr"
    make_synthetic_shard(corrupt, 4, seed=13, generation=2)
    np.zeros(3, dtype="<f2").tofile(tmp_path / "corrupt.cgr.q")
    with pytest.raises(ReplayFormatError):
        ReplayBuffer().add_shard_file(corrupt)

    # A present sidecar with a trailing odd byte must also fail loudly
    # (np.fromfile would silently truncate the extra byte).
    odd_byte = tmp_path / "odd_byte.cgr"
    make_synthetic_shard(odd_byte, 4, seed=14, generation=3)
    (tmp_path / "odd_byte.cgr.q").write_bytes(b"\x00" * (4 * 2 + 1))
    with pytest.raises(ReplayFormatError):
        ReplayBuffer().add_shard_file(odd_byte)
