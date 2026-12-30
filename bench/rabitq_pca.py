"""Fit the uncentered activation subspace for CRUCIBLE_HEAD_SCREEN=v2:<file>."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np


def fit(x, rank):
    # Keep the mean direction: the head computes a dot product, not a distance.
    if x.ndim != 2 or min(x.shape) < rank or rank not in (64, 128) or not np.isfinite(x).all():
        raise ValueError('invalid activation matrix or rank')
    _, values, right = np.linalg.svd(x.astype(np.float64), full_matrices=False)
    if values[rank - 1] <= values[0] * 1e-12:
        raise ValueError('insufficient independent activation rows')
    return np.ascontiguousarray(right[:rank], dtype='<f8')


def prepare(rows, folder, rank):
    data = rows.read_bytes()
    if len(data) < 36:
        raise ValueError('incomplete activation header')
    weights = data[:32]
    width, = struct.unpack_from('<I', data, 32)
    if not 1 <= width <= 3072 or (len(data) - 36) % (4 * width):
        raise ValueError('incomplete activation row')
    payload = memoryview(data)[36:]
    calib = sha256(payload).digest()
    header = struct.pack('<8sII32s32s', b'RABITQ01', width, rank, weights, calib)
    dest = folder / f'{weights.hex()}.{calib.hex()}.{rank}.pca'
    if dest.is_file():
        cached = dest.read_bytes()
        if (len(cached) == 112 + rank * width * 8 and cached.startswith(header)
                and sha256(cached[:-32]).digest() == cached[-32:]):
            return dest
    basis = fit(np.frombuffer(payload, dtype='<f4').reshape(-1, width), rank)
    body = header + basis.tobytes()
    folder.mkdir(parents=True, exist_ok=True)
    # Publish only a complete record. Concurrent readers always see a full basis.
    with TemporaryDirectory(dir=folder) as tmp:
        pending = Path(tmp) / dest.name
        pending.write_bytes(body + sha256(body).digest())
        pending.replace(dest)
    return dest


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--rank', required=True, type=int, choices=(64, 128))
    args = parser.parse_args()
    print(prepare(args.rows, args.folder, args.rank))
