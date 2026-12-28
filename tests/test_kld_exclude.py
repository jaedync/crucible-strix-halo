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


@pytest.mark.parametrize('shared', ['Exact short prompt 123', 'Short tool response', 'Brief correction',
                                     'Item lookup', '{"code":"X12"}', 'Secret-free review'])
def test_exact_source_text_without_appended_continuation(shared, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from tools import crucible_ref as cli
    case = dict(messages=[dict(role='user', content='Exact short prompt 123'),
                          dict(role='assistant', content='', tool_calls=[dict(function=dict(arguments='{"code":"X12"}'))]),
                          dict(role='tool', content='Short tool response'),
                          dict(role='user', content=[dict(type='text', text='Brief correction')])],
                tools=[dict(function=dict(description='Item lookup'))], image_specs=[], continuation='Secret-free review')
    monkeypatch.setattr(cli.kld_inputs, 'read_cases', lambda *args: [(case, np.arange(50))])
    inputs = dict(pack_sha256='c'*64, tokenizer_sha256='a'*64)
    args = SimpleNamespace(corpus=tmp_path, calibration_index=tmp_path/'lock', **inputs)
    for name in ('cases.jsonl', 'ids.u32'):
        (tmp_path/name).write_bytes(b'fixture')
    info = dict(family='qwen4', mode='encoded', cases_sha256=sha(b'fixture'), ids_sha256=sha(b'fixture'))
    (tmp_path/'corpus.json').write_bytes(canonical(info))
    data = canonical(record(100, text=shared))
    (tmp_path/'records').write_bytes(data)
    inventory = dict(schema=1, sources=[dict(path='records', sha256=sha(data), records=1)], **inputs)
    args.calibration_index.write_bytes(canonical(inventory))
    monkeypatch.setenv('KLD_EXCLUSION_KEY_HEX', Ed25519PrivateKey.generate().private_bytes_raw().hex())
    with pytest.raises(ValueError, match='text collision'):
        cli.exclusion(args)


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
    for changes in (dict(schema=True), dict(schema=1.0), dict(hits=False), dict(hits=0.0)):
        body = dict(receipt, **changes)
        body.pop('signature')
        with pytest.raises(ValueError):
            e.verify_receipt(dict(body, signature=key.sign(canonical(body)).hex()), public, expected)
    for schema in (True, 1.0):
        lock.write_bytes(canonical(dict(inventory, schema=schema)))
        assert e.exclude(corpus, lock, key, **inputs)['status'] == e.UNVERIFIED
    lock.write_bytes(canonical(inventory))
    for field in expected:
        with pytest.raises(ValueError):
            e.verify_receipt(receipt, public, dict(expected, **{field: 'f'*64}))
    with pytest.raises(ValueError):
        e.verify_receipt(dict(receipt, windows=1), public, expected)
    data.write_bytes(canonical(record(1)))
    assert e.exclude(corpus, lock, key, **inputs)['status'] == e.UNVERIFIED
