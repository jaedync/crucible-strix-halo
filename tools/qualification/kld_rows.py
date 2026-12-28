# SPDX-License-Identifier: Apache-2.0
"""Canonical KLDGT001 matrices and the strictly weaker public top-256 audit."""
import hashlib
import math
import os
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .kld_metrics import BLOCK, log_softmax, top

HEADER = 4096
INDEX = struct.Struct('<8I32s')
MAX_ROWS, MAX_VOCAB = 1024, 262144
NATIVE, SHIP, EXACT, FP32 = range(1, 5)
K = 256
ANCHORS = 16
COMPACT = np.dtype([('ids', '<u4', K), ('logp', '<f8', K),
                    ('tail_mass', '<f8'), ('tail_entropy_conditional', '<f8')])


class Row(NamedTuple):
    row_id: int
    sequence: int
    visible: int
    label: int
    category: int
    phase: int
    turn: int
    step: int
    conditioning: bytes


def conditioning(*fields):
    digest = hashlib.sha256()
    for field in fields:
        digest.update(struct.pack('<Q', len(field)))
        digest.update(field)
    return digest.digest()


def byte_size(n, vocab):
    if (type(n) is not int or type(vocab) is not int or not 1 <= n <= MAX_ROWS
            or not 1 <= vocab <= MAX_VOCAB):
        raise ValueError('Invalid matrix dimensions')
    return HEADER + n*(INDEX.size+4*vocab)


def _header(role, hashes, n, vocab):
    byte_size(n, vocab)
    if type(role) is not int or role not in (NATIVE, SHIP, EXACT, FP32):
        raise ValueError('Unknown role')
    if len(hashes) != 4 or any(not isinstance(h, bytes) or len(h) != 32 for h in hashes):
        raise ValueError('Expected four SHA-256 digests')
    fixed = struct.pack('<8s6I', b'KLDGT001', 1, role, n, vocab, INDEX.size, 1)
    return (fixed + b''.join(hashes)).ljust(HEADER, bytes(1))


def _records(keys, vocab):
    previous = None
    for row in keys:
        if (any(type(x) is not int or not 0 <= x < 2**32 for x in row[:-1])
                or not isinstance(row.conditioning, bytes) or len(row.conditioning) != 32
                or not 1 <= row.visible <= 65543 or row.label >= vocab or row.category >= 6
                or row.step >= 8 or row.phase != int(row.step != 0)):
            raise ValueError(f'Invalid row in case {row.sequence}')
        if previous and (row.row_id <= previous.row_id or row.sequence < previous.sequence):
            raise ValueError(f'Row order in case {row.sequence}')
        if previous and row.sequence == previous.sequence:
            if (row.step != previous.step+1 or row.visible != previous.visible+1
                    or row.category != previous.category):
                raise ValueError(f'Invalid step in case {row.sequence}')
        elif row.step:
            raise ValueError(f'Missing prefill in case {row.sequence}')
        previous = row
        yield INDEX.pack(*row)


@contextmanager
def install(path):
    """Publish a complete object without replacing another writer's result."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder)/'object'
        with staged.open('xb') as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _finite(x, keys):
    for start in range(0, len(x), BLOCK):
        valid = np.isfinite(x[start:start+BLOCK]).all(axis=1)
        if not valid.all():
            key = keys[start+int(np.argmin(valid))]
            raise ValueError(f'Nonfinite logits in case {key.sequence}')


def decode_sequence(data, role, hashes, keys, vocab):
    if len(keys) != 8 or keys[0].sequence != keys[-1].sequence or len(data) != byte_size(8, vocab):
        raise ValueError('Expected one complete sequence')
    prefix = _header(role, hashes, 8, vocab) + b''.join(_records(keys, vocab))
    if not data.startswith(prefix):
        raise ValueError(f'Wrong role, build or conditioning in case {keys[0].sequence}')
    matrix = np.frombuffer(data, '<f4', offset=len(prefix)).reshape(8, vocab)
    _finite(matrix, keys)
    return matrix


def write_rows(path, role, hashes, keys, logits, *, vocab):
    header = _header(role, hashes, len(keys), vocab)
    if logits.shape != (len(keys), vocab):
        raise ValueError('Expected unpadded scores for all rows')
    with install(path) as stream:
        stream.write(header)
        stream.writelines(_records(keys, vocab))
        for start in range(0, len(keys), BLOCK):
            with np.errstate(over='ignore'):
                data = np.asarray(logits[start:start+BLOCK], dtype='<f4')
            _finite(data, keys[start:start+BLOCK])
            stream.write(data.tobytes())


def read_rows(path, role, hashes, keys, *, vocab):
    header = _header(role, hashes, len(keys), vocab)
    with Path(path).open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != byte_size(len(keys), vocab):
            raise ValueError(f'Wrong size for cases {keys[0].sequence} through {keys[-1].sequence}')
        if stream.read(HEADER) != header:
            raise ValueError('KLDGT001 header, role or identity differs')
        for key, expected in zip(keys, _records(keys, vocab)):
            if stream.read(INDEX.size) != expected:
                raise ValueError(f'Conditioning or row mismatch in case {key.sequence}')
        x = np.memmap(stream, '<f4', mode='r', offset=stream.tell(), shape=(len(keys), vocab))
    _finite(x, keys)
    return x


def anchor_ids(categories):
    # The frozen sequence order is already seeded. Preserve first category occurrence.
    groups = dict.fromkeys(categories)
    chosen = [np.flatnonzero(np.asarray(categories) == name)[:ANCHORS] for name in groups]
    if len(groups) != 6 or any(len(part) != ANCHORS for part in chosen):
        raise ValueError('Need 16 anchors per category')
    return np.concatenate(chosen)


def compact_row(x):
    if len(x) <= K:
        raise ValueError('Expected a nonempty tail')
    ids = top(x[None, :], K)[0]
    logp = log_softmax(x)
    mask = np.ones(len(x), bool)
    mask[ids] = False
    r = log_softmax(x[mask])
    return ids, logp[ids], np.exp(logp[mask]).sum(), -np.sum(np.exp(r)*r)


def write_compact(root, native, fp32, categories):
    n, v = native.shape
    byte_size(n, v)
    if native.shape != fp32.shape or n != len(categories):
        raise ValueError('Matrix shape mismatch')
    selected = anchor_ids(categories)
    folder = Path(root)/'compact'
    folder.mkdir(exist_ok=True)
    for name, matrix in (('native', native), ('fp32', fp32)):
        with install(folder/f'{name}.top256') as out:
            for x in matrix:
                record = np.array(compact_row(np.asarray(x, '<f4')), dtype=COMPACT)
                out.write(record.tobytes())
    with install(folder/'anchors.f32') as out:
        for i in selected:
            out.write(native[i].astype('<f4').tobytes())
    return selected


def _matrix(path, dtype, shape):
    if path.stat().st_size != math.prod(shape)*np.dtype(dtype).itemsize:
        raise ValueError('Wrong compact file size')
    return np.memmap(path, mode='r', dtype=dtype, shape=shape)


def _validate_compact(records, vocab):
    for ids, scores, mass, entropy in records:
        # A large FP32 maximum can round distinct lower logits to identical
        # FP64 log probabilities. Check original tie order at the raw anchors.
        if (ids.max() >= vocab or len(np.unique(ids)) != K or not np.isfinite(scores).all()
                or np.any(np.diff(scores) > 0)
                or not 0 <= mass <= 1 or not 0 <= entropy <= math.log(vocab-K)+1e-10
                or abs(np.exp(scores).sum()+mass-1) > 1e-10
                or mass > (vocab-K)*np.exp(scores[-1])+1e-10):
            raise ValueError('Invalid top-256 record')


def read_compact(root, categories, vocab):
    byte_size(len(categories), vocab)
    if vocab <= K:
        raise ValueError('Missing tail')
    folder = Path(root)/'compact'
    selected = anchor_ids(categories)
    native, fp32 = (_matrix(folder/f'{name}.top256', COMPACT, (len(categories),)) for name in ('native', 'fp32'))
    for records in (native, fp32):
        _validate_compact(records, vocab)
    anchors = _matrix(folder/'anchors.f32', '<f4', (len(selected), vocab))
    for x, i in zip(anchors, selected):
        ids, scores, mass, entropy = compact_row(x)
        actual = native[i]
        if (not np.array_equal(ids, actual['ids'])
                or not np.allclose(scores, actual['logp'], rtol=0, atol=1e-12)
                or abs(mass-actual['tail_mass']) > 1e-12
                or abs(entropy-actual['tail_entropy_conditional']) > 1e-12):
            raise ValueError(f'Invalid native anchor {i}')
    return native, fp32, anchors
