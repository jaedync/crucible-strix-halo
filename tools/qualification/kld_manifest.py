# SPDX-License-Identifier: Apache-2.0
"""Offline release inventory. Trust starts at a reviewed lock outside the data root."""
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from tools.kld_reference.schema import (MIB, bounded, canonical, contained, digest, file_sha,
                                        keys, parse, require, sha)
from . import kld_policy, kld_rows

LOCK = Path(__file__).with_name('reference.lock.json')
VOCAB = dict(qwen4=248320, nemochonk=262144, glm5next=154880, deepseekv41=129280,
             flashnext=248320, muse_glimmer=202048, inkling2=200058, hy4flash=120832)
UPSTREAM = dict(qwen4='Qwen/Qwen4-35B-A3B', nemochonk='mistralai/NemoChonk-Nano-95B-A7B-Preview',
                glm5next='zai-org/GLM-5.3-Flash', deepseekv41='deepseek-ai/DeepSeek-V4.1-Flash-1214',
                flashnext='Qwen/Qwen3.8-Flash-Next', muse_glimmer='meta-models/Muse-Glimmer-1.5-30B',
                inkling2='thinkingmachines/Inkling-2-Mini', hy4flash='tencent/Hy4.1-flash')
TOKENIZER_FILES = dict(qwen4='tiktoken.model', nemochonk='tekken.json')
# Published replays have no checkpoint. Pin the pilot text ranks locally too.
TEXT_RANKS = dict(qwen4=range(248044), nemochonk=range(1000, VOCAB['nemochonk']))
SOURCE_HASHES = ('config_sha256', 'tokenizer_sha256', 'template_sha256', 'processor_sha256',
                 'environment_sha256', 'vocabulary_sha256')
N = 1024


class Spec(NamedTuple):
    scope: str
    dtype: str
    shape: tuple
    size: int | None = None
    role: int | None = None


def layout(vocab):
    size = kld_rows.byte_size(N, vocab)
    top_bytes = N*kld_rows.COMPACT.itemsize
    return {
        'cases.jsonl': Spec('common', 'jsonl', (128,)),
        'positions.jsonl': Spec('common', 'jsonl', (N,)),
        'ids.u32': Spec('common', '<u4', (-1,)),
        'behavior.jsonl': Spec('common', 'jsonl', (24,)),
        'behavior.u32': Spec('common', '<u4', (-1,)),
        'controls/producer.json': Spec('common', 'json', ()),
        'controls/exclusion.json': Spec('common', 'json', ()),
        'controls/faults.json': Spec('common', 'json', ()),
        'controls/noise.jsonl': Spec('common', 'jsonl', (N,)),
        'compact/native.top256': Spec('compact', 'top256', (N,), top_bytes, kld_rows.NATIVE),
        'compact/fp32.top256': Spec('compact', 'top256', (N,), top_bytes, kld_rows.FP32),
        'compact/anchors.f32': Spec('compact', '<f4', (96, vocab), 96*4*vocab, kld_rows.NATIVE),
        'full/reference.kld': Spec('reference', '<f4', (N, vocab), size, kld_rows.NATIVE),
        'controls/baseline.json': Spec('reference', 'json', ()),
        'results/ship.kld': Spec('results', '<f4', (N, vocab), size, kld_rows.SHIP),
        'results/exact.kld': Spec('results', '<f4', (N, vocab), size, kld_rows.EXACT),
        'results/behavior.json': Spec('results', 'json', ()),
        'results/receipt.json': Spec('results', 'json', ()),
    }


def corpus_id(files):
    return sha(b''.join(bytes.fromhex(digest(files[k]['sha256'])) for k in ('cases.jsonl', 'ids.u32')))


def _source(data, entry):
    source = keys(data['source'], ('upstream', 'upstream_commit', 'code_commit', 'weights', 'licenses',
                                  *SOURCE_HASHES))
    require(source['upstream'] == UPSTREAM[data['family']] and source['upstream_commit'] == entry['upstream_commit'],
            'Upstream revision differs')
    digest(source['code_commit'], 40)
    for k in SOURCE_HASHES:
        digest(source[k])
    weights, licenses = source['weights'], source['licenses']
    require(type(weights) is dict and 1 <= len(weights) <= 4096 and isinstance(licenses, list) and licenses
            and all(isinstance(value, str) and value for value in licenses), 'Missing source inventory')
    for name, value in weights.items():
        require(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name), 'Invalid shard name')
        digest(value)


def _entry(raw, family, pack):
    lock = keys(parse(raw), ('schema', 'entries'))
    require(type(lock['schema']) is int and lock['schema'] == 1 and isinstance(lock['entries'], list),
            'Unknown lock schema')
    found = []
    for entry in lock['entries']:
        keys(entry, ('dataset_id', 'hf_commit', 'manifest_sha256', 'family', 'upstream_commit', 'corpus_id',
                     'protocol_version', 'pack_sha256', 'policy_sha256', 'policy', 'calibration_sha256', 'exclusion_key', 'producer_key'))
        dataset = entry['dataset_id']
        require(isinstance(dataset, str) and re.fullmatch(
            r'[A-Za-z0-9](?:[A-Za-z0-9_-]{0,94}[A-Za-z0-9])?/crucible-reference', dataset)
            and '--' not in dataset, 'Invalid reference dataset ID')
        require(entry['family'] in VOCAB and entry['protocol_version'] == '1', 'Unknown family or protocol')
        for field in ('manifest_sha256', 'corpus_id', 'pack_sha256', 'calibration_sha256', 'exclusion_key', 'producer_key'):
            digest(entry[field])
        for field in ('hf_commit', 'upstream_commit'):
            digest(entry[field], 40)
        require(sha(canonical(entry['policy'])) == entry['policy_sha256'], 'Policy digest differs')
        if family == entry['family'] and pack in (None, entry['pack_sha256']):
            found.append(entry)
    require(len(found) == 1, 'Specify one reviewed family and pack in the external lock')
    return found[0]


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns


def _check_files(root, data, scope, capture):
    specs = layout(data['V'])
    files = keys(data['files'], specs)
    required = {'common', 'compact'} if scope == 'compact_audit' else {'common', 'reference'}
    if not capture and scope != 'compact_audit':
        required.add('results')
    total, stamps = 0, []
    for name, spec in specs.items():
        item = keys(files[name], ('size', 'sha256', 'role', 'shape', 'dtype', 'scope'))
        digest(item['sha256'])
        size = item['size']
        require(type(size) is int and size > 0 and (size == spec.size if spec.size else size <= 16*MIB),
                'Invalid file size')
        expected = dict(shape=list(spec.shape), dtype=spec.dtype, scope=spec.scope, role=spec.role,
                        size=size, sha256=item['sha256'])
        require(canonical(expected) == canonical(item), 'Shape, role or file type differs')
        if not spec.size:
            total += size
        if spec.scope in required:
            path = contained(root, name)
            stamp = _stamp(path)
            require(stamp[2] == size and file_sha(path) == item['sha256'] and _stamp(path) == stamp,
                    'File digest or size differs')
            stamps.append((name, stamp))
    require(total <= 128*MIB, 'Metadata exceeds limit')
    # Reject undeclared payloads, including links hidden in optional scopes.
    allowed = set(files) | {'manifest.json'}
    parents = {str(Path(name).parent) for name in allowed}
    for directory, dirs, names in os.walk(root, onerror=_raise):
        for item in dirs+names:
            path = Path(directory)/item
            rel = path.relative_to(root).as_posix()
            require(not path.is_symlink() and (rel in parents if item in dirs else rel in allowed and path.is_file()),
                    'Unexpected file in reference bundle')
    return tuple(stamps)


def _raise(error):
    raise error


@dataclass(frozen=True)
class Bundle:
    root: Path
    vocab: int
    _entry_bytes: bytes
    _manifest_bytes: bytes
    _stamps: tuple
    approved: bool
    scope: str
    capture: bool

    # Do not let callers mutate nested policy or inventory fields after validation.
    @property
    def entry(self):
        return parse(self._entry_bytes)

    @property
    def manifest(self):
        return parse(self._manifest_bytes)

    @property
    def identity(self):
        return self.entry['policy']['identity']

    def check_snapshot(self):
        require(bounded(contained(self.root, 'manifest.json')) == self._manifest_bytes,
                'Manifest changed after verification')
        for name, stamp in self._stamps:
            require(_stamp(contained(self.root, name)) == stamp, 'Bundle changed after verification')

    def hashes(self, role):
        require(role in (kld_rows.NATIVE, kld_rows.FP32, kld_rows.SHIP, kld_rows.EXACT), 'Unknown role')
        data = self.manifest
        upstream = role in (kld_rows.NATIVE, kld_rows.FP32)
        producer = data['files']['controls/producer.json']['sha256'] if upstream else data['build_sha256']
        source = data['source']
        return tuple(map(bytes.fromhex, (sha(canonical(source)), self.entry['corpus_id'],
                                         source['vocabulary_sha256'], producer)))

    def payload(self, name):
        raw = bounded(contained(self.root, name), 16*MIB)
        require(sha(raw) == self.manifest['files'][name]['sha256'], 'Document changed after verification')
        return raw

    def document(self, name):
        return parse(self.payload(name), strict=True)


def load(root, lock, family, scope, pack=None, *, capture=False):
    root, lock = Path(root).resolve(strict=True), Path(lock).resolve(strict=True)
    require(scope in ('full', 'smoke_only', 'compact_audit'), 'Invalid scope')
    require(not lock.is_relative_to(root), 'Use a reviewed lock outside the data root')
    lock_bytes = bounded(lock)
    entry = _entry(lock_bytes, family, pack)
    raw = bounded(contained(root, 'manifest.json'))
    require(sha(raw) == entry['manifest_sha256'], 'Manifest differs from the reviewed lock')
    data = keys(parse(raw, strict=True), ('schema', 'family', 'N', 'V', 'source', 'corpus_id', 'files',
                                       'build_sha256', 'pack_sha256', 'trunk', 'tower', 'kv_profile'))
    require(type(data['schema']) is int and data['schema'] == 1 and data['family'] == family
            and data['N'] == N and data['V'] == VOCAB[family], 'Invalid reference geometry')
    kld_rows.byte_size(data['N'], data['V'])
    digest(data['build_sha256'])
    require(data['pack_sha256'] == entry['pack_sha256'], 'Pack digest differs')
    if data['trunk'] is not None:
        require(family == 'nemochonk', 'Unknown trunk')
        digest(data['trunk'])
    if family != 'inkling2':
        digest(data['tower'])
    else:
        require(data['tower'] is None, 'Unexpected tower')
    require(isinstance(data['kv_profile'], str) and re.fullmatch('[a-z0-9_.-]{1,64}', data['kv_profile']),
            'Unknown KV profile')
    _source(data, entry)
    identity = {k: data[k] if k in data else entry[k] for k in kld_policy.IDENTITY}
    kld_policy.validate_policy(entry['policy'], identity)
    stamps = _check_files(root, data, scope, capture)
    require(corpus_id(data['files']) == data['corpus_id'] == entry['corpus_id'], 'Corpus digest differs')
    return Bundle(root, data['V'], canonical(entry), raw, stamps, lock_bytes == bounded(LOCK), scope, capture)
