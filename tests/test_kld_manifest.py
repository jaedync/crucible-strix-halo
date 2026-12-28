# SPDX-License-Identifier: Apache-2.0
"""Small sealed fixture. The external lock, not the bundle, supplies trust."""
import copy
import json

import pytest

from tools.kld_reference.schema import canonical, sha
from tools.qualification import kld_manifest as manifest


def seal(root, lock, data, pack='2'*64):
    raw = canonical(data)
    (root/'manifest.json').write_bytes(raw)
    policy = dict(identity=dict(manifest_sha256=sha(raw), family=data['family'], upstream_commit='1'*40,
                                pack_sha256=pack, trunk=None, kv_profile=data['kv_profile'], tower=data['tower'],
                                protocol_version='1'), sealed=True, mean=.125, top1=.85, top5=.95, delta=.006)
    entry = dict(dataset_id='sample-user/crucible-reference', hf_commit='4'*40, manifest_sha256=sha(raw),
                 family=data['family'], upstream_commit='1'*40, corpus_id=data['corpus_id'], protocol_version='1',
                 pack_sha256=pack, policy_sha256=sha(canonical(policy)), policy=policy,
                 exclusion_key='5'*64, producer_key='7'*64, calibration_sha256='6'*64)
    lock.write_bytes(canonical(dict(schema=1, entries=[entry])))


def bundle(tmp_path, monkeypatch):
    root = tmp_path/'pack'
    root.mkdir()
    lock = tmp_path/'reference.lock.json'
    monkeypatch.setitem(manifest.VOCAB, 'qwen4', 260)
    monkeypatch.setitem(manifest.TEXT_RANKS, 'qwen4', range(2))
    source = dict(upstream='Qwen/Qwen4-35B-A3B', upstream_commit='1'*40, code_commit='4'*40,
                  weights={'part.safetensors': '7'*64}, licenses=['Apache-2.0'], **dict.fromkeys(
                     ['config_sha256', 'tokenizer_sha256', 'template_sha256', 'processor_sha256',
                      'environment_sha256', 'vocabulary_sha256'], '8'*64))
    files = {}
    for name, spec in manifest.layout(260).items():
        path = root/name
        path.parent.mkdir(exist_ok=True, parents=True)
        raw = bytes(spec.size or 16)
        path.write_bytes(raw)
        files[name] = dict(sha256=sha(raw), size=len(raw), role=spec.role, scope=spec.scope,
                           dtype=spec.dtype, shape=list(spec.shape))
    data = dict(schema=1, family='qwen4', N=1024, V=260, source=source, files=files,
                corpus_id=manifest.corpus_id(files), build_sha256='9'*64, pack_sha256='2'*64,
                trunk=None, tower='3'*64, kv_profile='pool-bf16.kv-fp16')
    seal(root, lock, data)
    return root, lock, data


def test_dataset_owner_comes_from_reviewed_lock(tmp_path, monkeypatch):
    root, lock, _ = bundle(tmp_path, monkeypatch)
    data = json.loads(lock.read_bytes())
    for owner in ('sample-user', 'otherOrg2'):
        name = owner+'/crucible-reference'
        data['entries'][0]['dataset_id'] = name
        lock.write_bytes(canonical(data))
        assert manifest.load(root, lock, 'qwen4', 'full').entry['dataset_id'] == name
    for bad in (None, 'user/other', 'crucible-reference', '../crucible-reference', 'user//crucible-reference',
                '-user/crucible-reference', 'a--b/crucible-reference', 'a/crucible-reference@main'):
        data['entries'][0]['dataset_id'] = bad
        lock.write_bytes(canonical(data))
        with pytest.raises(ValueError, match='dataset'):
            manifest.load(root, lock, 'qwen4', 'full')


def test_lock_and_byte_flip(tmp_path, monkeypatch):
    root, lock, data = bundle(tmp_path, monkeypatch)
    result = manifest.load(root, lock, 'qwen4', 'full')
    assert result.vocab == 260 and result.identity['manifest_sha256'] == sha(canonical(data))
    path = root/'full/reference.kld'
    raw = path.read_bytes()
    path.write_bytes(raw[:-1]+b'X')
    with pytest.raises(ValueError, match='digest'):
        manifest.load(root, lock, 'qwen4', 'full')
    data['files']['full/reference.kld']['sha256'] = sha(path.read_bytes())
    (root/'manifest.json').write_bytes(canonical(data))
    with pytest.raises(ValueError, match='lock'):
        manifest.load(root, lock, 'qwen4', 'full')
    seal(root, root/'reference.lock.json', data)
    with pytest.raises(ValueError, match='outside'):
        manifest.load(root, root/'reference.lock.json', 'qwen4', 'full')


def test_bundle_binds_the_original_lock_and_role_after_load(tmp_path, monkeypatch):
    root, lock, _ = bundle(tmp_path, monkeypatch)
    snapshot = manifest.load(root, lock, 'qwen4', 'full')
    assert snapshot.hashes(4) == snapshot.hashes(1)
    assert snapshot.hashes(4) != snapshot.hashes(2)
    snapshot.entry['policy']['mean'] = 100
    assert snapshot.entry['policy']['mean'] == .125
    snapshot.identity['kv_profile'] = 'other'
    assert snapshot.identity['kv_profile'] == 'pool-bf16.kv-fp16'
    snapshot.manifest['files'].clear()
    assert 'ids.u32' in snapshot.manifest['files']


@pytest.mark.parametrize('name', ['manifest.json', 'results/ship.kld'])
def test_file_changed_between_preflight_and_score(tmp_path, monkeypatch, name):
    from tools.qualification import kld_replay
    root, lock, _ = bundle(tmp_path, monkeypatch)
    snapshot = manifest.load(root, lock, 'qwen4', 'full')
    with (root/name).open('r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'X')
    with pytest.raises(ValueError, match='changed'):
        kld_replay.verify(snapshot, 'full')


def test_structural_faults_with_matching_file_hashes(tmp_path, monkeypatch):
    root, lock, original = bundle(tmp_path, monkeypatch)
    for path, value in [('schema', True), ('N', 2**35), ('V', 201024), ('extra', ''),
                        ('trunk', 'a'*64), ('source.upstream_commit', '2'*40), ('source.upstream', 'elsewhere'),
                        ('source.weights', {'../part': 'a'*64}), ('source.extra', 1), ('pack_sha256', 'b'*64),
                        ('files.full/reference.kld@role', 2), ('files.ids.u32@dtype', 'i32'),
                        ('files.cases.jsonl@size', 2**36), ('files.compact/anchors.f32@shape', [96, 261])]:
        data = copy.deepcopy(original)
        field, sep, rest = path.partition('.')
        if field == 'files':
            name, key = rest.split('@')
            data[field][name][key] = value
        elif sep:
            data[field][rest] = value
        else:
            data[field] = value
        seal(root, lock, data)
        with pytest.raises(ValueError):
            manifest.load(root, lock, 'qwen4', 'full')


def test_traversal_and_unlisted_files(tmp_path, monkeypatch):
    root, lock, data = bundle(tmp_path, monkeypatch)
    for name in ('../outside', './mask', '/absolute', 'C:/outside', 'nested//path', 'unknown'):
        bad = copy.deepcopy(data)
        bad['files'][name] = data['files']['cases.jsonl']
        seal(root, lock, bad)
        with pytest.raises(ValueError):
            manifest.load(root, lock, 'qwen4', 'full')
    seal(root, lock, data)
    extra = root/'extra'
    extra.touch()
    with pytest.raises(ValueError):
        manifest.load(root, lock, 'qwen4', 'full')
    extra.rename(tmp_path/'other')
    name = root/'ids.u32'
    name.rename(tmp_path/'payload')
    name.symlink_to(tmp_path/'payload')
    with pytest.raises(ValueError):
        manifest.load(root, lock, 'qwen4', 'full')


def test_tiny_fault_map_is_not_upstream_evidence(tmp_path, monkeypatch):
    from kld_test_pack import replay_pack
    from tools.kld_reference import freeze
    from tools.qualification import kld_replay
    root, lock = replay_pack(tmp_path, monkeypatch)
    snapshot = manifest.load(root, lock, 'qwen4', 'full')
    from tools.kld_reference.evidence import verify_fault_receipt
    payload = snapshot.document('controls/faults.json')
    verify_fault_receipt(snapshot.entry['producer_key'], payload, snapshot.manifest)
    for name in ('corpus_id', 'source_sha256', 'producer_sha256', 'reference_sha256', 'signature'):
        with pytest.raises(ValueError):
            verify_fault_receipt(snapshot.entry['producer_key'], dict(payload, **{name: 'e'*len(payload[name])}),
                                 snapshot.manifest)
    read = manifest.Bundle.document
    def synthetic(self, name):
        if name == 'controls/faults.json':
            return dict(schema=1, implementation='upstream', failures=freeze.verify_faults())
        return read(self, name)
    monkeypatch.setattr(manifest.Bundle, 'document', synthetic)
    with pytest.raises(ValueError):
        kld_replay._controls(snapshot)


def test_duplicate_json_policy_and_scope(tmp_path, monkeypatch):
    root, lock, data = bundle(tmp_path, monkeypatch)
    raw = lock.read_bytes()
    for mutant in (b'{"schema":1,'+raw[1:], b'x'*(2**21), raw.replace(b'0.125', b'0.5'),
                   raw.replace(b'"entries":', b'"extra":1,"entries":')):
        lock.write_bytes(mutant)
        with pytest.raises(ValueError):
            manifest.load(root, lock, 'qwen4', 'full')
    lock.write_bytes(raw)
    path = root/'manifest.json'
    path.write_bytes(b'{"schema":1,'+path.read_bytes()[1:])
    with pytest.raises(ValueError):
        manifest.load(root, lock, 'qwen4', 'full')
    seal(root, lock, data)
    (root/'full/reference.kld').rename(tmp_path/'held')
    manifest.load(root, lock, 'qwen4', 'compact_audit')
    with pytest.raises(ValueError):
        manifest.load(root, lock, 'qwen4', 'full')
    assert json.loads(lock.read_bytes())['entries'][0]['family'] == 'qwen4'
