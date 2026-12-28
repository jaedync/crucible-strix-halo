# SPDX-License-Identifier: Apache-2.0
"""Compare the C++ driver with the Python reader for forced IDs, cold cases and failures."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kld_test_pack import replay_pack
from test_kld_behavior import prompt_pins
from tools.kld_reference.schema import canonical, file_sha, parse, sha
from tools.qualification import kld_capture, kld_gt, kld_inputs, kld_manifest, kld_rows as rows
from tools.qualification.kld_behavior import validate_captures

REPO = Path(__file__).parents[1]
WORD = (1 << 64)-1


@pytest.fixture(scope='module')
def driver(tmp_path_factory):
    compiler = shutil.which('g++')
    if not compiler:
        pytest.skip('g++ is not installed')
    path = tmp_path_factory.mktemp('driver')/'crucible-kld-qwen4'
    subprocess.run([compiler, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-o', path,
                    REPO/'tests/qualification/kld_host_driver.cc'], check=True)
    return path


def write_tower(path, value):
    # Reverse the payload order so that hashing in file order would give a different result.
    values = {'model.visual.z': b'zz', 'model.text': b'xx', 'model.visual.a': value}
    items = {k: dict(shape=[1, 2], dtype='U8', data_offsets=[2*i, 2*i+2]) for i, k in enumerate(values)}
    header = canonical(items)
    header += b' ' * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, 'little') + header + b''.join(values.values()))
    return sha(b''.join(k.encode()+b'\0U8\0[1,2]\0'+values[k] for k in sorted(values) if k.startswith('model.visual.')))


@pytest.fixture(scope='module')
def frozen(tmp_path_factory, driver):
    folder = tmp_path_factory.mktemp('frozen')
    checkpoint = folder/'checkpoint'
    (checkpoint/'a').mkdir(parents=True)
    # 'a/z' sorts before 'a.b' by component and after it as one string.
    for name in ('a/z', 'a.b'):
        (checkpoint/name).write_bytes(name.encode())
    tokenizer = checkpoint/'tiktoken.model'
    tokenizer.write_bytes(b'YQ== 0\nYg== 1\n')
    tower = write_tower(checkpoint/'model.safetensors', b'aa')
    with pytest.MonkeyPatch.context() as patch:
        root, lock = replay_pack(folder, patch, pack=kld_gt.pack_digest(checkpoint), tower=tower,
                                 build=file_sha(driver), source=dict(tokenizer_sha256=file_sha(tokenizer)))
    return root, lock, checkpoint


class Arm:
    def __init__(self, tmp_path, monkeypatch, driver, frozen):
        root, lock, checkpoint = frozen
        monkeypatch.setitem(kld_manifest.VOCAB, 'qwen4', 260)
        self.tmp, self.driver = tmp_path, driver
        self.checkpoint = shutil.copytree(checkpoint, tmp_path/'checkpoint')
        self.root = shutil.copytree(root, tmp_path/'pack')
        self.bundle = kld_manifest.load(self.root, lock, 'qwen4', 'full', capture=True)
        self.cases = kld_inputs.read_cases(self.root, 'qwen4', self.bundle.vocab)

    def keys(self, picks):
        out = []
        for index in picks:
            case, ids = self.cases[index]
            out += [kld_inputs.row(case, ids, kld_inputs.position(case, ids, step)) for step in range(8)]
        return out

    def run(self, picks, role=rows.SHIP, scope='full', fault='', resume=None, **changes):
        exact = role == rows.EXACT
        context = dict(full=67584, smoke_only=18432)[scope]
        data = self.bundle.manifest
        expected = dict(role=role, family='qwen4', scope=scope, exact=exact, context=context, spec=0, full_head=True,
                        teacher_forced=True, cold=True, tokenizer_match=True, behavior_complete=True,
                        pack_sha256=data['pack_sha256'], build_sha256=data['build_sha256'], trunk=None,
                        kv_profile=data['kv_profile'], tower=data['tower'])
        command = [self.driver, '--root', self.root, '--checkpoint', self.checkpoint, '--scope', scope,
                   '--role', str(role), '--context', str(context)]
        env = dict(os.environ, CRUCIBLE_EXACT=str(int(exact)), KLD_HOST_FAULT=fault)
        return kld_capture.run_driver(command, keys=self.keys(picks), hashes=self.bundle.hashes(role), role=role,
                                      vocab=self.bundle.vocab, folder=self.tmp, timeout=60, env=env, resume=resume,
                                      expected=dict(expected, **changes))


@pytest.fixture
def arm(tmp_path, monkeypatch, driver, frozen):
    return Arm(tmp_path, monkeypatch, driver, frozen)


def history_rows(case, ids, vocab):
    """The host model in Python: each row depends on the frozen history alone."""
    state = 0x9e3779b97f4a7c15
    for image in case['image_specs']:
        state = (state ^ int(image['sha256'][:2], 16))*0x100000001b3 & WORD
    out = []
    for count, token in enumerate(ids[:-1].tolist(), 1):
        state = (state ^ token+1)*0x100000001b3 & WORD
        if count >= case['prefix_len']:
            x, row = state, []
            for _ in range(vocab):
                x = (x*6364136223846793005+1442695040888963407) & WORD
                row.append((x >> 48)/4096)
            out.append(row)
    return np.array(out, '<f4')


def picks_of(arm):
    image = next(i for i, (case, _) in enumerate(arm.cases) if case['image_specs'])
    return [0, 1, image, 127]


def test_wire_keys_and_forced_rows(arm):
    # run_driver compares all 64 index bytes of each row, so this covers the C++ row fingerprints and raster().
    picks = picks_of(arm)
    output, behavior = arm.run(picks)
    for i, pick in enumerate(picks):
        assert np.array_equal(output[8*i:8*i+8], history_rows(*arm.cases[pick], arm.bundle.vocab))
    assert [item['task_id'] for item in behavior] == list(range(24))
    assert [item['output']['prompt_sha256'] for item in behavior] == prompt_pins()
    decoded = validate_captures(behavior, 'full', prompt_pins())
    assert all(item['output'] == '<2>b' for item in decoded)
    assert all(item['output']['token_count'] == 3 for item in behavior)


def test_dedicated_tower_replaces_shard_tensors(arm):
    tower = write_tower(arm.checkpoint/'vision_k6.safetensors', b'bb')
    pack = kld_gt.pack_digest(arm.checkpoint)
    data = dict(arm.bundle.manifest, pack_sha256=pack)
    manifest = arm.root/'manifest.json'
    manifest.write_bytes(canonical(data))
    with pytest.raises(ValueError, match='EOF'):
        arm.run([0], pack_sha256=pack)
    manifest.write_bytes(canonical(dict(data, tower=tower)))
    arm.run([0], pack_sha256=pack, tower=tower)


def test_all_cases_match_both_roles(arm):
    ship, behavior = arm.run(range(128))
    exact, extra = arm.run(range(128), rows.EXACT)
    assert np.array_equal(ship, exact) and len(behavior) == 24 and extra == []


def test_full_resume_sends_an_empty_sequence_list(arm):
    cache = arm.tmp/'resume'
    cache.mkdir(mode=0o700)
    first, _ = arm.run([0, 1], resume=cache)
    again, behavior = arm.run([0, 1], resume=cache)
    assert np.array_equal(first, again) and len(behavior) == 24


def test_smoke_scope_runs_four_tasks(arm):
    assert [item['task_id'] for item in arm.run([0], scope='smoke_only')[1]] == [0, 1, 2, 3]


def test_full_unsigned_rotary_coordinate_range(arm):
    path = arm.root/'cases.jsonl'
    records = [parse(line) for line in path.read_bytes().splitlines()]
    index = next(i for i, item in enumerate(records) if item['axes'])
    records[index]['axes'][0] = [2**31-1, 2**31, 2**32-1]
    path.write_bytes(b''.join(canonical(item)+b'\n' for item in records))
    data = arm.bundle.manifest
    data['files'][path.name].update(size=path.stat().st_size, sha256=file_sha(path))
    data['corpus_id'] = kld_manifest.corpus_id(data['files'])
    (arm.root/'manifest.json').write_bytes(canonical(data))
    from dataclasses import replace
    arm.bundle = replace(arm.bundle, _manifest_bytes=canonical(data),
                         _entry_bytes=canonical(dict(arm.bundle.entry, corpus_id=data['corpus_id'])))
    arm.cases = kld_inputs.read_cases(arm.root, 'qwen4', arm.bundle.vocab)
    arm.run([index])


def test_driver_rejects_short_recall_with_matching_hashes(arm):
    path, ids = arm.root/'behavior.jsonl', arm.root/'behavior.u32'
    records = [parse(line) for line in path.read_bytes().splitlines()]
    last = records[-1]
    ids.write_bytes(ids.read_bytes()[:4*last['ids_offset']]+bytes(4))
    last.update(ids_count=1, prompt_sha256=sha(bytes(4)))
    path.write_bytes(b''.join(canonical(item)+b'\n' for item in records))
    data = arm.bundle.manifest
    for file in (path, ids):
        data['files'][file.name].update(size=file.stat().st_size, sha256=file_sha(file))
    (arm.root/'manifest.json').write_bytes(canonical(data))
    with pytest.raises(ValueError, match='EOF'):
        arm.run([0])


def test_bad_pixels_fail_before_the_receipt(arm):
    path = arm.root/'cases.jsonl'
    records = [parse(line) for line in path.read_bytes().splitlines()]
    case = next(item for item in records if item['image_specs'])
    case['image_specs'][0]['sha256'] = '0'*64
    path.write_bytes(b''.join(canonical(item)+b'\n' for item in records))
    data = arm.bundle.manifest
    data['files']['cases.jsonl']['sha256'] = file_sha(path)
    data['corpus_id'] = kld_manifest.corpus_id(data['files'])
    (arm.root/'manifest.json').write_bytes(canonical(data))
    with pytest.raises(ValueError, match='EOF'):
        arm.run([0])


@pytest.mark.parametrize('role', [rows.SHIP, rows.EXACT])
def test_both_receipts_require_frozen_tasks(arm, role):
    (arm.root/'behavior.u32').write_bytes(bytes(4))
    with pytest.raises(ValueError, match='EOF'):
        arm.run([0], role)


@pytest.mark.parametrize('changes', [dict(stop_ids=[260]), dict(stop_ids=[3, 3]), dict(cap=1),
                                     dict(specials=[[1, 'a'], [1, 'b']]), dict(specials=[[260, 'a']]),
                                     dict(specials=[[0, 'override']])])
def test_driver_rejects_invalid_task_even_if_rehashed(arm, changes):
    path = arm.root/'behavior.jsonl'
    records = [parse(line) for line in path.read_bytes().splitlines()]
    records[0].update(changes)
    path.write_bytes(b''.join(canonical(item)+b'\n' for item in records))
    data = arm.bundle.manifest
    data['files'][path.name].update(size=path.stat().st_size, sha256=file_sha(path))
    (arm.root/'manifest.json').write_bytes(canonical(data))
    with pytest.raises(ValueError, match='EOF'):
        arm.run([0])


@pytest.mark.parametrize('fault', ['argmax', 'stale'])
def test_feedback_and_warm_state_change_the_rows(arm, fault):
    try:
        output, _ = arm.run([0, 1], fault=fault)
    except ValueError:
        assert fault == 'stale'
        return
    clean, _ = arm.run([0, 1])
    assert not np.array_equal(output, clean)


@pytest.mark.parametrize('case', ['nan', 'behavior_nan', 'residue', 'build', 'pack', 'tokenizer', 'receipt', 'bundle'])
def test_a_bad_identity_or_row_fails_closed(arm, case):
    changes, fault = {}, ''
    if case in ('nan', 'behavior_nan', 'residue'):
        fault = case
    elif case == 'receipt':
        changes = dict(kv_profile='q8')
    elif case == 'build':
        copy = arm.tmp/'crucible-kld-qwen4'
        copy.write_bytes(arm.driver.read_bytes()+b'x')
        copy.chmod(0o700)
        arm.driver = copy
    elif case == 'bundle':
        path = arm.root/'ids.u32'
        path.write_bytes(bytes([1])+path.read_bytes()[1:])
    else:
        name = dict(pack='a.b', tokenizer='tiktoken.model')[case]
        (arm.checkpoint/name).write_bytes(b'changed')
        if case == 'tokenizer':
            changes['pack_sha256'] = kld_gt.pack_digest(arm.checkpoint)
            (arm.root/'manifest.json').write_bytes(canonical(dict(arm.bundle.manifest, **changes)))
    with pytest.raises(ValueError):
        arm.run([0], fault=fault, **changes)
