# SPDX-License-Identifier: Apache-2.0
"""Offline conversion of synthetic canonical MX blocks and indexed checkpoints."""
import hashlib
import json
import math
import struct
import weakref

import numpy as np
import pytest

from ref import exl3_ref
from tools import quantize_qwen4_mtp_exl3 as mtp


GATE = "model.layers.3.mlp.experts.1.w1"
UP = "model.layers.3.mlp.experts.1.w3"
DOWN = "model.layers.3.mlp.experts.1.w2"
INDEX = "model.safetensors.index.json"
OPTIONS = dict(source_revision="fixture-v1", calibration_id="synthetic", seed=42, beam_width=2)


@pytest.fixture
def mx():
    from tools import convert_mxfp4_exl3
    return convert_mxfp4_exl3


def _scalar(code, exponent):
    e, m = (code >> 1) & 3, code & 1
    x = math.ldexp(1 + .5 * m, e - 1) if e else .5 * m
    return math.ldexp(-x if code & 8 else x, exponent - 127)


def _reference(packed, scale):
    return np.array([[_scalar(int(row[i // 2]) >> (4 * (i % 2)) & 15, int(s[i // 32]))
                      for i in range(2 * len(row))] for row, s in zip(packed, scale)], dtype=np.float32)


def test_mx_exact_all_bytes_signed_zero_subnormal_and_group_order(mx):
    packed = np.arange(256, dtype=np.uint8).reshape(4, 64)
    scale = np.tile(np.array([0, 126, 127, 128], dtype=np.uint8), (4, 1))
    got = mx.decode_mxfp4(packed, scale)
    np.testing.assert_array_equal(got.view(np.uint32), _reference(packed, scale).view(np.uint32))
    assert got[0, 4] == 2 ** -127
    assert np.signbit(got[0, 16]) and not np.signbit(got[0, 0])


@pytest.mark.parametrize("packed,scale", [
    (np.zeros((1, 16), np.uint8), np.array([[255]], np.uint8)),
    (np.full((1, 16), 0x77, np.uint8), np.array([[254]], np.uint8)),
    (np.zeros((1, 16), np.uint8), np.ones((1, 1), np.float32)),
    (np.zeros((1, 16), np.int8), np.ones((1, 1), np.uint8)),
    (np.zeros(16, np.uint8), np.ones((1, 1), np.uint8)),
    (np.zeros((1, 17), np.uint8), np.ones((1, 1), np.uint8)),
    (np.zeros((1, 0), np.uint8), np.ones((1, 0), np.uint8)),
    (np.zeros((2, 16), np.uint8), np.ones((1, 2), np.uint8)),
])
def test_invalid_mx(mx, packed, scale):
    with pytest.raises(ValueError):
        mx.decode_mxfp4(packed, scale)


def _pair(prefix=GATE, rows=256, cols=128, seed=305):
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(119, 125, (rows, cols // 32), dtype=np.uint8)
    return {prefix + ".weight_packed": packed, prefix + ".weight_scale": scales}


def _checkpoint(path, *shards):
    path.mkdir()
    index = {}
    size = 0
    for i, tensors in enumerate(shards):
        shard = f"part{i}.safetensors"
        entries = {}
        for key, data in tensors.items():
            dtype = {"u1": "U8", "u2": "BF16", "f2": "F16", "f4": "F32"}[data.dtype.str[1:]]
            entries[key] = dtype, list(data.shape), data.tobytes()
            index[key] = shard
            size += data.nbytes
        mtp.write_safetensors_atomic(path / shard, entries, {"format": "pt"})
    (path / INDEX).write_text(json.dumps({"weight_map": index, "metadata": {"total_size": size}}))
    return path


def _stored(reader, prefix):
    return {key: reader.read_numpy(f"{prefix}.{key}") for key in ("trellis", "suh", "svh", "mul1")}


@pytest.mark.parametrize("bits", [2, 2.5, 3, 3.5, 4, 5, 6, 7, 8])
def test_index_to_reference_at_each_expert_width(mx, tmp_path, bits):
    pair = _pair()
    packed, scale = pair.values()
    src = _checkpoint(tmp_path / "in", {GATE + ".weight_scale": scale}, {GATE + ".weight_packed": packed})
    dst = tmp_path / "out"
    mx.convert(src, dst, bits=bits, **OPTIONS)
    reader = mtp.SafetensorsReader.from_checkpoint_dir(dst, prefix="")
    q = _stored(reader, GATE)
    assert len(reader.tensor_names()) == 4
    assert q["trellis"].shape == (8, 16, int(16 * bits)) and q["trellis"].dtype == np.int16
    assert q["mul1"].shape == () and q["mul1"].dtype == np.int32
    assert exl3_ref.stored_codebook(q) == "mul1"
    assert reader.total_bytes() == 128 * 256 * bits / 8 + 2 * (128 + 256) + 4
    w = _reference(packed, scale).T
    rec = exl3_ref.reconstruct(q)
    assert np.linalg.norm(rec - w) / np.linalg.norm(w) < .55
    x = np.random.default_rng(7).standard_normal(128).astype(np.float16)
    y = exl3_ref.matvec(x, q, out_dtype=np.float32)
    assert np.linalg.norm(y - x.astype(np.float32) @ rec) / np.linalg.norm(y) < .01


def test_streaming_mixed_pack_and_manifest(mx, tmp_path, monkeypatch):
    norm = np.array([0x3F80, 0x4000], dtype=np.uint16)
    small = _pair("layers.1.tail", 129, 96)
    src = _checkpoint(tmp_path / "in", _pair() | _pair(UP) | {"norm.weight": norm},
                      _pair(DOWN, 128, 256) | small)
    dst = tmp_path / "out"
    encode = mx.quantize_matrix_cpu
    refs = []

    def one_at_a_time(w, **options):
        assert not dst.exists() and all(ref() is None for ref in refs)
        result = encode(w, **options)
        refs.extend(weakref.ref(a) for a in [w, *result.values()])
        return result

    monkeypatch.setattr(mx, "quantize_matrix_cpu", one_at_a_time)
    mx.convert(src, dst, bits=2.5, **OPTIONS)
    reader = mtp.SafetensorsReader.from_checkpoint_dir(dst, prefix="")
    assert len(refs) == 15
    assert reader.read_raw("norm.weight") == norm.tobytes()
    assert reader.read_raw("layers.1.tail.weight") == _reference(*small.values()).tobytes()
    for prefix in (GATE, UP, DOWN):
        assert reader.has(prefix + ".trellis")
    manifest = json.loads((dst / "manifest.json").read_text())
    assert all(manifest[key] == value for key, value in OPTIONS.items())
    assert manifest["bits"] == 2.5 and manifest["scale_convention"] == "E8M0: 2^(e-127) per 32 input weights"
    assert manifest["expert_roles"]["w1"] == "gate"
    assert manifest["expert_roles"]["w3"] == "up" and manifest["expert_roles"]["w2"] == "down"
    assert manifest["quantized"] == 3 and manifest["dense_fallbacks"] == 1
    assert manifest["payload_bytes"] == reader.total_bytes()
    index = json.loads((dst / INDEX).read_text())
    assert index["metadata"]["total_size"] == reader.total_bytes()
    files = set(index["weight_map"].values())
    assert len(files) == 2
    assert manifest["sha256"] == {name: hashlib.sha256((dst / name).read_bytes()).hexdigest()
                                  for name in files | {INDEX}}


@pytest.mark.parametrize("settings", [dict(bits=k) for k in (0, 1.5, 2.6, 4.5, 9, 25, float("nan"))] + [
    dict(seed=-1), dict(beam_width=0), dict(beam_width=32767), dict(source_revision="")])
def test_options_fail_before_input(mx, tmp_path, settings):
    with pytest.raises(ValueError):
        mx.convert(tmp_path / "missing", tmp_path / "out", **(OPTIONS | settings))


def test_half_width_is_routed_only(mx, tmp_path):
    src = _checkpoint(tmp_path / "in", _pair("layers.0.attn.q_proj"))
    with pytest.raises(ValueError, match="routed"):
        mx.convert(src, tmp_path / "out", bits=3.5, **OPTIONS)


def _unexpected(*args, **kwargs):
    pytest.fail("Attempted to read a matrix before preflight completed")


@pytest.mark.parametrize("fault", ["traversal", "symlink", "duplicate", "wrong-shard", "extra", "missing", "size"])
def test_preflight_index(mx, tmp_path, monkeypatch, fault):
    src = _checkpoint(tmp_path / "in", _pair(), _pair(UP))
    path = src / INDEX
    index = json.loads(path.read_text())
    mapping = index["weight_map"]
    key = UP + ".weight_packed"
    if fault == "traversal":
        mapping[key] = "../part1.safetensors"
    elif fault == "symlink":
        (src / "link.safetensors").symlink_to(src / mapping[key])
        mapping[key] = mapping[UP + ".weight_scale"] = "link.safetensors"
    elif fault == "wrong-shard":
        mapping[key] = "part0.safetensors"
    elif fault == "extra":
        mapping.pop(key)
    elif fault == "missing":
        mapping["absent"] = "part1.safetensors"
    elif fault == "size":
        index["metadata"]["total_size"] += 1
    raw = json.dumps(index)
    if fault == "duplicate":
        raw = raw.replace('"weight_map": {', '"weight_map": {"' + key + '": "part1.safetensors",')
    path.write_text(raw)
    monkeypatch.setattr(mx, "decode_mxfp4", _unexpected)
    with pytest.raises((ValueError, OSError)):
        mx.convert(src, tmp_path / "out", **OPTIONS)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fault", ["length", "truncated", "duplicate", "overlap", "trailing", "dtype", "bool",
                                   "layout", "padding", "axis", "noncanonical", "huge"])
def test_last_header_fails_before_first_decode(mx, tmp_path, monkeypatch, fault):
    src = _checkpoint(tmp_path / "in", _pair(), _pair(UP))
    path = src / "part1.safetensors"
    raw = path.read_bytes()
    end = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:end])
    scale = header[UP + ".weight_scale"]
    if fault == "overlap":
        scale["data_offsets"] = [0, 1024]
    elif fault == "dtype":
        scale["dtype"] = "I8"
    elif fault == "bool":
        scale["shape"] = [True, 1024]
    elif fault == "layout":
        header["__metadata__"]["layout"] = "swizzled"
    elif fault == "padding":
        scale["padding"] = 16
    elif fault == "axis":
        scale["shape"] = [4, 256]
    elif fault == "noncanonical":
        scale["dtype"], scale["shape"] = "F32", [256, 1]
    elif fault == "huge":
        scale["shape"] = [1 << 64, 4]
    doc = json.dumps(header).encode()
    if fault == "duplicate":
        doc = b'{"__metadata__": {},' + doc[1:]
    data = struct.pack("<Q", (1 << 40) if fault == "length" else len(doc)) + doc + raw[end:]
    path.write_bytes(data[:6] if fault == "truncated" else data + (b"!" if fault == "trailing" else b""))
    monkeypatch.setattr(mx, "decode_mxfp4", _unexpected)
    with pytest.raises(ValueError):
        mx.convert(src, tmp_path / "out", **OPTIONS)


@pytest.mark.parametrize("fault", ["orphan", "unpaired", "collision", "mixed", "limit"])
def test_invalid_pair_inventory(mx, tmp_path, monkeypatch, fault):
    pair = _pair(UP)
    if fault == "orphan":
        pair.pop(UP + ".weight_packed")
    elif fault == "unpaired":
        pair.pop(UP + ".weight_scale")
    elif fault == "collision":
        pair[UP + ".weight"] = np.ones((256, 128), dtype=np.float16)
    elif fault == "mixed":
        pair[UP + ".trellis"] = np.ones(1, dtype=np.float16)
    else:
        monkeypatch.setattr(mx, "MAX_MATRIX_ELEMENTS", 128 * 128)
    src = _checkpoint(tmp_path / "in", _pair(rows=128), pair)
    monkeypatch.setattr(mx, "decode_mxfp4", _unexpected)
    with pytest.raises(ValueError):
        mx.convert(src, tmp_path / "out", **OPTIONS)


@pytest.mark.parametrize("late", ["exponent", "dense", "interrupted"])
def test_pack_publication_is_atomic(mx, tmp_path, monkeypatch, late):
    last = _pair(UP)
    if late == "exponent":
        last[UP + ".weight_scale"][-1, -1] = 255
    if late == "dense":
        last["norm"] = np.array([np.inf], dtype=np.float32)
    src = _checkpoint(tmp_path / "in", _pair(), last)
    dst = tmp_path / "out"
    if late == "interrupted":
        def interrupt(*args, **kwargs):
            raise OSError("out of space")
        monkeypatch.setattr(mx, "quantize_matrix_cpu", interrupt)
    with pytest.raises((ValueError, OSError)):
        mx.convert(src, dst, **OPTIONS)
    assert list(tmp_path.iterdir()) == [src]
    dst.mkdir()
    (dst / "existing").write_text("keep")
    with pytest.raises((ValueError, FileExistsError)):
        mx.convert(src, dst, **OPTIONS)
    assert (dst / "existing").read_text() == "keep"


def test_mtp_reuses_shared_encoder_and_preserves_tile_results(monkeypatch):
    from tools import exl3_encoder as cpu
    assert mtp.quantize_matrix_cpu is cpu.quantize_matrix_cpu
    assert mtp.QuantizeError is cpu.QuantizeError
    w = np.random.default_rng(9).standard_normal((128, 256), dtype=np.float32)
    expected = mtp.quantize_matrix_cpu(w, bits=4, seed=5, beam_width=2)
    monkeypatch.setattr(cpu, "TILE_BATCH", 33)
    sizes = []
    beam = cpu._encode_tiles_beam_cpu

    def measure(tiles, *args, **kwargs):
        sizes.append(len(tiles))
        return beam(tiles, *args, **kwargs)

    monkeypatch.setattr(cpu, "_encode_tiles_beam_cpu", measure)
    actual = cpu.quantize_matrix_cpu(w, bits=4, seed=5, beam_width=2)
    assert max(sizes) == 33
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])


def test_single_file_cli_and_dense_chunks(mx, tmp_path, monkeypatch, capsys):
    from tools import mxfp4_checkpoint as checkpoint
    monkeypatch.setattr(checkpoint, "CHUNK_BYTES", 16)
    single = _pair("proj", 128, 96)
    bias = np.arange(19, dtype=np.float32)
    src = _checkpoint(tmp_path / "src", single | {"bias": bias}) / "part0.safetensors"
    dst = tmp_path / "pack"
    args = ["--source", str(src), "--output", str(dst), "--source-revision", "example"]
    assert mx.main(args) == 0
    assert json.loads(capsys.readouterr().out)["dense_fallbacks"] == 1
    reader = mtp.SafetensorsReader.from_checkpoint_dir(dst, prefix="")
    assert reader.read_raw("proj.weight") == _reference(*single.values()).tobytes()
    assert reader.read_raw("bias") == bias.tobytes()
    assert mx.main(args) == 1
    assert "Choose a new output" in capsys.readouterr().err


@pytest.mark.parametrize("error", ["index_layout", "expert_shape", "role_alias", "index_size", "tensor_count"])
def test_incompatible_pack_rejected_before_encoding(mx, tmp_path, monkeypatch, error):
    src = _checkpoint(tmp_path / "in", _pair(), _pair(UP))
    if error == "index_layout":
        index = json.loads((src / INDEX).read_text())
        index["metadata"]["layout"] = "swizzled"
        (src / INDEX).write_text(json.dumps(index))
    elif error == "expert_shape":
        src = _checkpoint(tmp_path / "bad", _pair(), _pair(DOWN))
    elif error == "role_alias":
        src = _checkpoint(tmp_path / "alias", _pair(), _pair(GATE.replace("w1", "gate_proj")))
    elif error == "index_size":
        monkeypatch.setattr(mx, "MAX_INDEX_BYTES", (src / INDEX).stat().st_size)
    else:
        monkeypatch.setattr(mx, "MAX_TENSORS", 4)
    monkeypatch.setattr(mx, "decode_mxfp4", _unexpected)
    with pytest.raises(ValueError):
        mx.convert(src, tmp_path / "out", **OPTIONS)


def test_rejects_shard_replaced_after_preflight(mx, tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "in", _pair(), _pair(UP))
    decode = mx.decode_mxfp4

    def replace(*args):
        (src / "part0.safetensors").replace(src / "part1.safetensors")
        return decode(*args)

    monkeypatch.setattr(mx, "decode_mxfp4", replace)
    with pytest.raises(ValueError, match="changed"):
        mx.convert(src, tmp_path / "out", **OPTIONS)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("nonzero", [True, False])
def test_fp16_scale_underflow_aborts_before_publication(mx, tmp_path, nonzero):
    pair = _pair(rows=512)
    codes, scales = pair.values()
    codes.fill(0)
    if nonzero:
        # 128 exactly representable values of 2**-13. FP16 input scales can
        # round to zero after normalization across 512 output channels.
        codes[0].fill(0x22)
    scales.fill(114)
    src = _checkpoint(tmp_path / "in", pair)
    dst = tmp_path / "out"
    if nonzero:
        with pytest.raises(ValueError, match="underflow"):
            mx.convert(src, dst, source_revision="fixture-v1")
        assert not dst.exists()
    else:
        mx.convert(src, dst, source_revision="fixture-v1")
        reader = mtp.SafetensorsReader.from_checkpoint_dir(dst, prefix="")
        assert not exl3_ref.reconstruct(_stored(reader, GATE)).any()


@pytest.mark.parametrize("name", [GATE.replace("w1", "gate_proj"), DOWN])
def test_mixed_expert_checks_dense_roles_and_orientation(mx, tmp_path, monkeypatch, name):
    src = _checkpoint(tmp_path / "in", _pair(), {name + ".weight": np.ones((256, 128), np.float16)})
    monkeypatch.setattr(mx, "decode_mxfp4", _unexpected)
    with pytest.raises(ValueError, match="expert"):
        mx.convert(src, tmp_path / "out", **OPTIONS)


def test_publish_refuses_new_empty_destination_after_stale_check(mx, tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "in", _pair(rows=1))
    dst = tmp_path / "out"
    dst.mkdir()
    inode = dst.stat().st_ino
    exists = mx.os.path.lexists
    # Model another process creating the destination just after the last check.
    monkeypatch.setattr(mx.os.path, "lexists", lambda path: False if path == dst else exists(path))
    with pytest.raises(FileExistsError):
        mx.convert(src, dst, **OPTIONS)
    assert dst.stat().st_ino == inode and not list(dst.iterdir())
