from hashlib import sha256
import struct

import numpy as np
import pytest

from bench.rabitq_pca import fit, prepare


def test_fp64_uncentered_subspace_and_cache(tmp_path):
    rng = np.random.default_rng(21)
    x = rng.standard_normal((144, 256)).astype('<f4')
    x[:, :16] += 5
    b = fit(x, 64)
    assert b.dtype == np.float64
    np.testing.assert_allclose(b @ b.T, np.eye(64), atol=1e-12)
    residual = x - (x @ b.T) @ b
    np.testing.assert_allclose(residual @ b.T, 0, atol=1e-12)
    assert np.linalg.norm(residual) < .45 * np.linalg.norm(x)
    rows = tmp_path / 'test.rows'
    weights = sha256(b'head').digest()
    rows.write_bytes(weights + struct.pack('<I', 256) + x.tobytes())
    a = prepare(rows, tmp_path, 64)
    assert weights.hex() in a.name and sha256(x.tobytes()).hexdigest() in a.name
    assert prepare(rows, tmp_path, 64) == a
    expected = a.read_bytes()
    a.write_bytes(expected[:-3])
    assert prepare(rows, tmp_path, 64).read_bytes() == expected
    rows.write_bytes(rows.read_bytes() + x[:1].tobytes())
    assert prepare(rows, tmp_path, 64) != a
    rows.write_bytes(rows.read_bytes()[:-1])
    with pytest.raises(ValueError):
        prepare(rows, tmp_path, 64)


def test_invalid_calibration():
    for x in (np.zeros((70, 70)), np.full((70, 70), np.nan), np.eye(8)):
        with pytest.raises(ValueError):
            fit(x, 64)
