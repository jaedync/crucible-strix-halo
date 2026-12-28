# SPDX-License-Identifier: Apache-2.0
import struct

import numpy as np
import pytest

from tools.qualification import kld_rows as rows


HASHES = tuple(bytes([i]) * 32 for i in range(1, 5))
KEYS = tuple(rows.Row(i, 0, 65536+i, i, 4, int(i > 0), 0, i, bytes([i]) * 32) for i in range(8))
LOGITS = np.arange(80, dtype='<f4').reshape(8, 10)


def test_layout_and_identity(tmp_path):
    path = tmp_path / 'scores'
    rows.write_rows(path, 1, HASHES, KEYS, LOGITS, vocab=10)
    data = path.read_bytes()
    assert data[:32] == struct.pack('<8s6I', b'KLDGT001', 1, 1, 8, 10, 64, 1)
    assert data[32:4096] == b''.join(HASHES).ljust(4064, bytes(1))
    assert data[4096:4608] == b''.join(struct.pack('<8I32s', *key) for key in KEYS)
    assert data[4608:] == LOGITS.tobytes()
    actual = rows.read_rows(path, 1, HASHES, KEYS, vocab=10)
    assert not actual.flags.writeable
    np.testing.assert_array_equal(actual, LOGITS)
    with pytest.raises(FileExistsError):
        rows.write_rows(path, 2, HASHES, KEYS, LOGITS, vocab=10)
    for role, hashes, keys, width in ((3, HASHES, KEYS, 10), (1, HASHES[::-1], KEYS, 10),
                                     (1, HASHES, KEYS, 11), (1, HASHES, KEYS[:-1], 10)):
        with pytest.raises(ValueError):
            rows.read_rows(path, role, hashes, keys, vocab=width)
    assert rows.byte_size(1024, 248320) == 1017188352


@pytest.mark.parametrize('n,v', [(0, 5), (2**32, 1), (1, -1), (1024, 2**32-1), (True, 4)])
def test_limits(n, v):
    with pytest.raises(ValueError):
        rows.byte_size(n, v)


def test_corrupt_file(tmp_path):
    path = tmp_path / 'rows'
    rows.write_rows(path, 2, HASHES, KEYS, LOGITS, vocab=10)
    data = path.read_bytes()
    for change in [data[:-1], data + b'!', data[:16] + bytes([255])*8 + data[24:],
                   data[:4200] + b'X' + data[4201:], data[:4104] + bytes(4) + data[4108:],
                   data[:4096] + data[4160:4224] + data[4096:4160] + data[4224:],
                   data[:4160] + data[4096:4160] + data[4224:], data[:160] + b'X' + data[161:],
                   *(data[:-4] + struct.pack('<f', x) for x in (np.nan, np.inf, -np.inf))]:
        path.write_bytes(change)
        with pytest.raises(ValueError):
            rows.read_rows(path, 2, HASHES, KEYS, vocab=10)


def test_bad_inputs(tmp_path):
    for keys in (KEYS[::-1], KEYS[:1]*8, (*KEYS[:-1], KEYS[-1]._replace(visible=65536)),
                 (*KEYS[:-1], KEYS[-1]._replace(conditioning=b''))):
        with pytest.raises(ValueError):
            rows.write_rows(tmp_path/'bad', 1, HASHES, keys, LOGITS, vocab=10)
    for matrix, width in ((np.zeros((8, 201024)), 200058), (LOGITS[:-1], 10), (LOGITS*np.nan, 10)):
        with pytest.raises(ValueError):
            rows.write_rows(tmp_path/'bad', 1, HASHES, KEYS, matrix, vocab=width)
    assert not (tmp_path/'bad').exists()
    assert rows.conditioning(b'ab', b'c') != rows.conditioning(b'a', b'bc')


def test_normalization_can_hide_strict_fp32_order(tmp_path):
    x = np.broadcast_to(np.arange(260, dtype='<f4'), (96, 260)).copy()
    x[:, -1] = 1e25
    categories = np.repeat(np.arange(6), 16)
    rows.write_compact(tmp_path, x, x, categories)
    native, _, _ = rows.read_compact(tmp_path, categories, 260)
    assert native[0]['ids'][:3].tolist() == [259, 258, 257]
    assert native[0]['logp'][1] == native[0]['logp'][2]


def test_compact(tmp_path):
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(120, 270)).astype('<f4')
    matrix[0] = 1
    matrix[1, -14:] = -1000
    categories = np.repeat(np.arange(6), 20)
    selected = rows.write_compact(tmp_path, matrix, -matrix, categories)
    assert list(selected) == [i for i in range(120) if i % 20 < 16]
    native, fp32, anchors = rows.read_compact(tmp_path, categories, 270)
    assert native.dtype.itemsize == fp32.dtype.itemsize == 3088
    assert list(native[0]['ids']) == list(range(256))
    assert native[0]['tail_mass'] == pytest.approx(14/270)
    assert native[1]['tail_entropy_conditional'] == pytest.approx(np.log(14))
    assert native[1]['tail_mass'] == 0
    np.testing.assert_array_equal(anchors, matrix[selected])
    assert fp32[10]['ids'][0] == matrix[10].argmin()
    path = tmp_path/'compact/native.top256'
    data = path.read_bytes()
    for mutant in (data[:-1], data + b'!', data[:4] + data[:4] + data[8:],
                   data[:3072] + struct.pack('<d', 1.5) + data[3080:]):
        path.write_bytes(mutant)
        with pytest.raises(ValueError):
            rows.read_compact(tmp_path, categories, 270)
    path.write_bytes(data)
    (tmp_path/'compact/anchors.f32').write_bytes((-anchors).tobytes())
    with pytest.raises(ValueError, match='anchor'):
        rows.read_compact(tmp_path, categories, 270)
