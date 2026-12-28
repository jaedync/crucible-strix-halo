# SPDX-License-Identifier: Apache-2.0
"""Exact holdout checks against a pinned inventory of actual calibration records."""
import hashlib
import struct
import unicodedata
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .schema import MIB, bounded, canonical, contained, digest, keys, parse, require, sha

WINDOW = 32
UNVERIFIED = 'UNVERIFIED_CALIBRATION'
BINDINGS = ('corpus_id', 'tokenizer_sha256', 'pack_sha256', 'calibration_sha256')
MAX_CALIBRATION = 128*MIB


def windows(blocks):
    """Include all offsets and packed joins, even across consecutive short reads."""
    carry = b''
    for block in blocks:
        require(all(type(x) is int and 0 <= x < 2**32 for x in block), 'Invalid token ID')
        raw = carry + struct.pack(f'<{len(block)}I', *block)
        for i in range(0, len(raw)-4*WINDOW+1, 4):
            yield hashlib.sha256(raw[i:i+4*WINDOW]).digest()
        carry = raw[-4*(WINDOW-1):]


def source_texts(case):
    """Retain source boundaries as well as the concatenated teacher trace."""
    def payload(item):
        if isinstance(item, str) and item.strip():
            yield item
        elif isinstance(item, list):
            for part in item:
                yield from payload(part)
        elif isinstance(item, dict):
            yield canonical(item).decode()
            for name, value in item.items():
                if name not in ('role', 'type'):
                    yield from payload(value)

    for message in case['messages']:
        yield from payload(message)
    yield from payload(case['tools'])
    yield case['continuation']
    if case.get('category') == 'code_and_diffs':
        yield case['fixture']['patch']


def _text_digests(text):
    require(isinstance(text, str) and text.strip(), 'Missing source text')
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    yield sha(text.encode())
    yield sha(normalized.encode())
    words = normalized.split()
    for i in range(len(words)-WINDOW+1):
        yield sha(' '.join(words[i:i+WINDOW]).encode())


def _metadata(records):
    texts, images = set(), set()
    for record in records:
        keys(record, ('ids', 'text', 'images'))
        text = record['text']
        require(isinstance(text, str) and text.strip() and isinstance(record['ids'], list)
                and record['ids'] and isinstance(record['images'], list), 'Incomplete source record')
        texts.update(_text_digests(text))
        images.update(map(digest, record['images']))
    return texts, images


def compare(corpus, calibration, *, sources=()):
    require(corpus and calibration, 'Missing calibration evidence')
    texts, images = _metadata(corpus)
    other, assets = _metadata(calibration)
    for source in sources:
        require(other.isdisjoint(_text_digests(source)), 'Calibration text collision')
    require(texts.isdisjoint(other), 'Calibration text collision')
    require(images.isdisjoint(assets), 'Calibration image collision')
    held = set(windows(r['ids'] for r in corpus))
    count = 0
    for value in windows(r['ids'] for r in calibration):
        count += 1
        require(value not in held, 'Calibration token collision')
    require(count and held, 'Insufficient calibration evidence')
    return dict(windows=len(held), calibration_windows=count, records=len(calibration), hits=0)


def _load(lock, tokenizer_sha256, pack_sha256):
    raw = bounded(lock)
    data = keys(parse(raw), ('schema', 'tokenizer_sha256', 'pack_sha256', 'sources'))
    require(data['schema'] == 1 and data['tokenizer_sha256'] == digest(tokenizer_sha256)
            and data['pack_sha256'] == digest(pack_sha256), 'Calibration identity differs')
    sources = data['sources']
    require(isinstance(sources, list) and 1 <= len(sources) <= 1024, 'Missing inventory')
    records, seen = [], set()
    left = MAX_CALIBRATION
    for entry in sources:
        keys(entry, ('path', 'sha256', 'records'))
        path = contained(lock.parent, entry['path'])
        require(path not in seen, 'Duplicate source')
        seen.add(path)
        data = bounded(path, left)
        left -= len(data)
        require(sha(data) == entry['sha256'], 'Calibration digest differs')
        lines = data.splitlines()
        require(type(entry['records']) is int and len(lines) == entry['records'] > 0, 'Record count differs')
        records.extend(parse(line) for line in lines)
    return records, sha(raw)


def exclude(corpus, lock, signer, *, corpus_id, tokenizer_sha256, pack_sha256, sources=()):
    if signer is None:
        return dict(status=UNVERIFIED)
    try:
        records, inventory = _load(Path(lock), tokenizer_sha256, pack_sha256)
    except (OSError, ValueError, TypeError):
        return dict(status=UNVERIFIED)
    counts = compare(corpus, records, sources=sources)
    body = dict(status='verified', schema=1, corpus_id=digest(corpus_id), tokenizer_sha256=tokenizer_sha256,
                pack_sha256=pack_sha256, calibration_sha256=inventory, **counts)
    return dict(body, signature=signer.sign(canonical(body)).hex())


def verify_receipt(receipt, public, expected):
    keys(expected, BINDINGS)
    keys(receipt, (*BINDINGS, 'signature', 'schema', 'status', 'records', 'hits', 'windows', 'calibration_windows'))
    body = receipt.copy()
    signature = bytes.fromhex(digest(body.pop('signature'), 128))
    require(body['schema'] == 1 and body['status'] == 'verified' and body['hits'] == 0, UNVERIFIED)
    require(all(type(body[k]) is int and body[k] > 0 for k in ('windows', 'calibration_windows', 'records')),
            'Incomplete calibration counts')
    require(all(body[k] == digest(v) for k, v in expected.items()), 'Wrong calibration inventory')
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(digest(public))).verify(signature, canonical(body))
    except InvalidSignature as exc:
        raise ValueError('Invalid exclusion signature') from exc
