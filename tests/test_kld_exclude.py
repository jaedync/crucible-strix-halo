# SPDX-License-Identifier: Apache-2.0
import hashlib
import struct

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tools.kld_reference import exclude as e
from tools.kld_reference.schema import canonical, sha


def record(start, n=40, text=None, images=()):
    return dict(ids=list(range(start, start+n)), text=text or str(start), images=list(images))


def test_rolling_property():
    expected = [hashlib.sha256(struct.pack('<32I', *range(i, i+32))).digest() for i in range(87)]
    for size in range(1, 45):
        blocks = [range(i, min(i+size, 118)) for i in range(0, 118, size)]
        assert list(e.windows(blocks)) == expected
    with pytest.raises(ValueError):
        list(e.windows([[1, 2, -1]]))


def test_unaligned_and_joined_records():
    query = [record(1, 32)]
    for source in ([record(0)], [record(0, 20), record(20, 13)]):
        with pytest.raises(ValueError, match='token'):
            e.compare(query, source)
    assert e.compare(query, [record(2)])['windows'] == 1
    with pytest.raises(ValueError, match='image'):
        e.compare([record(0, images=['a'*64])], [record(100, images=['a'*64])])
    with pytest.raises(ValueError, match='text'):
        e.compare([record(0, text='a  B')], [record(100, text='Ａ b')])
    with pytest.raises(ValueError, match='text'):
        e.compare([record(0, text='a '*40+'b')], [record(100, text='X '+'A '*40)])


def test_exclusion_requires_actual_evidence(tmp_path):
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw().hex()
    lock = tmp_path/'calibration.lock.json'
    data = tmp_path/'records.jsonl'
    corpus = [record(100)]
    inputs = dict(corpus_id='b'*64, tokenizer_sha256='a'*64, pack_sha256='c'*64)
    sources = [dict(path=data.name, sha256=sha(canonical(record(0))), records=1)]
    inventory = dict(schema=1, tokenizer_sha256='a'*64, pack_sha256='c'*64, sources=sources)
    lock.write_bytes(canonical(inventory))
    assert e.exclude(corpus, lock, key, **inputs)['status'] == e.UNVERIFIED
    data.write_bytes(canonical(record(0)))
    assert e.exclude(corpus, lock, None, **inputs)['status'] == e.UNVERIFIED
    receipt = e.exclude(corpus, lock, key, **inputs)
    assert receipt['status'] == 'verified'
    expected = dict(inputs, calibration_sha256=sha(lock.read_bytes()))
    e.verify_receipt(receipt, public, expected)
    for field in expected:
        with pytest.raises(ValueError):
            e.verify_receipt(receipt, public, dict(expected, **{field: 'f'*64}))
    with pytest.raises(ValueError):
        e.verify_receipt(dict(receipt, windows=1), public, expected)
    data.write_bytes(canonical(record(1)))
    assert e.exclude(corpus, lock, key, **inputs)['status'] == e.UNVERIFIED
