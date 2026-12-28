# SPDX-License-Identifier: Apache-2.0
import os
import random
import struct
import sys
from unittest.mock import patch

import numpy as np
import pytest

from tools.kld_reference.schema import canonical
from tools.qualification import kld_capture as capture, kld_rows as rows


HASHES = tuple(bytes([i])*32 for i in range(4))
KEYS = tuple(rows.Row(i, i//8, 16+i%8, i%8, 0, int(i%8 != 0), 1, i%8, bytes([i])*32) for i in range(24))
VALUES = np.arange(24*9, dtype='<f4').reshape(24, 9)


def blocks(tmp_path):
    result = []
    for i in range(3):
        path = tmp_path/str(i)
        part = slice(i*8, i*8+8)
        rows.write_rows(path, rows.SHIP, HASHES, KEYS[part], VALUES[part], vocab=9)
        result.append(path.read_bytes())
    return result


def test_reset_capture_fail_resume_property(tmp_path):
    pieces = blocks(tmp_path)
    root = tmp_path/'cache'
    cache = capture.Cache(root, rows.SHIP, HASHES, 9)
    rng = random.Random(20261227)
    expected = set()
    for _ in range(80):
        index = rng.randrange(3)
        part = KEYS[index*8:index*8+8]
        if index not in expected:
            if rng.randrange(2):
                with pytest.raises(ValueError):
                    cache.save(part, pieces[index][:rng.randrange(len(pieces[index]))])
            else:
                cache.save(part, pieces[index])
                expected.add(index)
        cache = capture.Cache(root, rows.SHIP, HASHES, 9)
        assert {i for i in range(3) if cache.get(KEYS[i*8:i*8+8]) is not None} == expected
    assert expected == {0, 1, 2}
    assert capture.Cache(root, rows.EXACT, HASHES, 9).get(KEYS[:8]) is None
    assert capture.Cache(root, rows.SHIP, HASHES[::-1], 9).get(KEYS[:8]) is None
    with pytest.raises(ValueError):
        cache.get((KEYS[0]._replace(conditioning=b'X'*32), *KEYS[1:8]))
    path = next(root.glob('*.block'))
    path.write_bytes(path.read_bytes()[:-1]+b'!')
    with pytest.raises(ValueError, match='digest'):
        for i in range(3):
            cache.get(KEYS[i*8:i*8+8])


def test_interrupt_atomic_boundaries(tmp_path):
    raw = blocks(tmp_path)[0]
    for i, target in enumerate(('os.fsync', 'os.link')):
        cache = capture.Cache(tmp_path/f'cache{i}', rows.SHIP, HASHES, 9)
        with patch(target, side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
            cache.save(KEYS[:8], raw)
        assert cache.get(KEYS[:8]) is None
    for size in (0, 1, 159, 4095, 4096, 4607, 4608, len(raw)-1):
        with pytest.raises(ValueError):
            cache.save(KEYS[:8], raw[:size])
    with patch('os.fsync', side_effect=[None, KeyboardInterrupt]), pytest.raises(KeyboardInterrupt):
        cache.save(KEYS[:8], raw)
    np.testing.assert_array_equal(cache.get(KEYS[:8]), VALUES[:8])


def frame(obj):
    raw = canonical(obj)
    return struct.pack('<I', len(raw)) + raw


def test_driver_resume_after_interrupt(tmp_path):
    parts = blocks(tmp_path)
    path = tmp_path/'wire'
    path.write_bytes(frame({'role': 2})+b''.join(parts)+frame([]))
    options = dict(keys=KEYS, role=rows.SHIP, hashes=HASHES, vocab=9, folder=tmp_path,
                   timeout=10, env={}, resume=tmp_path/'resume', expected={'role': 2})
    command = [sys.executable, '-ISc', 'import sys; sys.stdout.buffer.write(open(sys.argv[1],"rb").read())', path]
    original = capture.Cache.save
    def interrupt(cache, keys, data):
        if keys[0].sequence == 1:
            raise KeyboardInterrupt
        original(cache, keys, data)
    with patch.object(capture.Cache, 'save', interrupt), pytest.raises(KeyboardInterrupt):
        capture.run_driver(command, **options)
    path.write_bytes(frame({'role': 2})+b''.join(parts[1:])+frame([]))
    values, behavior = capture.run_driver(command, **options)
    np.testing.assert_array_equal(values, VALUES)
    assert behavior == []
    # Changing only the pack, with the same driver and corpus, must replay all blocks.
    second = dict(role=2, pack='other')
    path.write_bytes(frame(second)+b''.join(parts)+frame([]))
    np.testing.assert_array_equal(capture.run_driver(command, **dict(options, expected=second))[0], VALUES)
    # An already complete replay still requires a new receipt and successful shutdown.
    path.write_bytes(frame({'role': 2})+frame([]))
    np.testing.assert_array_equal(capture.run_driver(command, **options)[0], VALUES)


def test_deadlines_receipts_early_eof_and_exit(tmp_path):
    parts = blocks(tmp_path)
    good = frame({'role': 2})+b''.join(parts)+frame([])
    path = tmp_path/'wire'
    args = dict(keys=KEYS, role=rows.SHIP, hashes=HASHES, vocab=9, folder=tmp_path,
                timeout=10, env={}, resume=None, expected={'role': 2})
    program = 'import sys; sys.stdout.buffer.write(open(sys.argv[1],"rb").read()); sys.exit(int(sys.argv[2]))'
    for data, code in [(good[:-5], 0), (good+b'!', 0), (good, 2), (frame({'role': 3}), 0),
                       (bytes([255])*4, 0), (frame({'role': 2})+parts[1], 0)]:
        path.write_bytes(data)
        with pytest.raises(ValueError) as exc:
            capture.run_driver([sys.executable, '-ISc', program, path, str(code)], **args)
        assert os.fspath(tmp_path) not in str(exc.value)
    args['timeout'] = .01
    with pytest.raises(TimeoutError):
        capture.run_driver([sys.executable, '-ISc', 'import signal; signal.pause()'], **args)


def test_failed_driver_cannot_seed_resume(tmp_path):
    wire = tmp_path/'input'
    data = frame({'role': 2})+b''.join(blocks(tmp_path))+frame([])
    wire.write_bytes(data)
    options = dict(keys=KEYS, role=rows.SHIP, hashes=HASHES, vocab=9, folder=tmp_path,
                   timeout=10, env={}, resume=tmp_path/'resume', expected={'role': 2})
    driver = 'import sys; sys.stdout.buffer.write(open(sys.argv[1],"rb").read()); sys.exit(int(sys.argv[2]))'
    with pytest.raises(ValueError, match='failed'):
        capture.run_driver([sys.executable, '-ISc', driver, wire, '2'], **options)
    wire.write_bytes(frame({'role': 2})+frame([]))
    with pytest.raises(ValueError, match='EOF'):
        capture.run_driver([sys.executable, '-ISc', driver, wire, '0'], **options)
    assert not list(options['resume'].glob('*.block'))


def test_interrupt_after_unsuccessful_exit_cannot_publish(tmp_path):
    wire = tmp_path/'wire'
    wire.write_bytes(frame({'role': 2})+b''.join(blocks(tmp_path))+frame([]))
    options = dict(keys=KEYS, role=rows.SHIP, hashes=HASHES, vocab=9, folder=tmp_path,
                   timeout=10, env={}, resume=tmp_path/'resume', expected={'role': 2})
    driver = 'import sys; sys.stdout.buffer.write(open(sys.argv[1],"rb").read()); sys.exit(2)'
    wait = capture.subprocess.Popen.wait
    def interrupted_wait(proc, *args, **kwargs):
        assert wait(proc, *args, **kwargs) == 2
        raise KeyboardInterrupt
    with patch.object(capture.subprocess.Popen, 'wait', interrupted_wait), pytest.raises(KeyboardInterrupt):
        capture.run_driver([sys.executable, '-ISc', driver, wire], **options)
    assert not list(options['resume'].glob('*.block'))


def test_cache_requires_private_directory(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        capture.Cache(tmp_path, rows.SHIP, HASHES, 9)


def test_quick_fake_driver_and_report(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path
    from kld_test_pack import replay_pack
    from tools import family_qualification as suite
    from tools.kld_reference.schema import file_sha
    from tools.qualification import kld_gt, kld_replay
    driver = tmp_path/'crucible-kld-qwen4'
    shutil.copyfile(Path(__file__).with_name('kld_fake_driver.py'), driver)
    driver.chmod(0o700)
    checkpoint = tmp_path/'checkpoint'
    checkpoint.mkdir()
    (checkpoint/'weights.bin').write_bytes(bytes(8))
    root, lock = replay_pack(tmp_path, monkeypatch, pack=kld_gt.pack_digest(checkpoint), build=file_sha(driver))
    monkeypatch.setenv('CRUCIBLE_TEST_OVERRIDE', 'unexpected')
    monkeypatch.setenv('CRUCIBLE_EXACT', '1')
    monkeypatch.setattr(kld_replay, 'grade_suite', lambda records, scope: len(records))
    out = tmp_path/'result'
    args = ['--family', 'qwen4', '--mode', 'quick', '--batteries', 'kld_reference',
            '--kld-lock', str(lock), '--kld-reference-dir', str(root), '--checkpoint', str(checkpoint),
            '--kld-driver-dir', str(tmp_path), '--out-dir', str(out)]
    code = suite.main(args)
    report = json.loads((out/'report.json').read_bytes())
    row = report['families']['qwen4']
    assert code == 0, row['batteries']
    assert row['servers'] == [] and row['kld']['scope'] == 'smoke_only' and not row['kld']['release']
    assert row['kld']['rows'] == 512 and row['metrics']['kld.3p_ship.overall.mean_nats'] == 0
    assert '| smoke_only | 512 | 18432 |' in (out/'report.md').read_text()
    assert str(tmp_path) not in str(row)


def _mini_staging_bundle(tmp_path, monkeypatch, *, verified: bool = False):
    from dataclasses import replace
    from tools.kld_reference import corpus, freeze_real, stream
    from tools.kld_reference.schema import sha
    from tools.qualification import kld_behavior, kld_manifest

    vocab = 260
    monkeypatch.setitem(kld_manifest.VOCAB, 'qwen4', vocab)
    monkeypatch.setitem(kld_manifest.TEXT_RANKS, 'qwen4', range(2))
    cases = corpus.generate('qwen4', repo=None)
    tokens = []
    offset = 0
    for case in cases:
        length = case['target_len'] or 64
        ids = (np.arange(length + 8) % 250).astype('<u4')
        tokens.append(ids.tobytes())
        spans = [[i, i + 1] for i in range(len(case['image_specs']))]
        axes = [[i, i, i] for i in range(length + 7)] if spans else None
        case.update(prefix_len=length, ids_offset=offset, ids_count=len(ids),
                    expected_spans=spans, axes=axes)
        offset += len(ids)
    raw_ids = b''.join(tokens)

    native_logits = np.zeros((1024, vocab), dtype=np.float32)
    native_logits[::2, 0] = 20.0
    fp32_logits = native_logits.copy()
    fp32_logits[:, 1] += np.float32(1e-3)
    ids_arr = np.frombuffer(raw_ids, '<u4')
    keys = tuple(
        stream.Key(
            str(c['case_id']),
            c['prefix_len'] + step,
            int(ids_arr[c['ids_offset'] + c['prefix_len'] + step]),
            stream.position_digest(c['prefix_len'] + step, c['axes']),
        )
        for c in cases for step in range(8)
    )
    decisions = tuple(
        (stream.Route(tuple(range(8)), 7, 8, float((i % 8) / 10.0), visit=0),)
        for i in range(1024)
    )
    native = stream.Capture(keys, native_logits, decisions)
    fp32 = stream.Capture(keys, fp32_logits, decisions)
    noise = tuple(
        replace(stream.compare(a, b, ra, rb), repeatable=True)
        for a, b, ra, rb in zip(native_logits, fp32_logits, native.routes, fp32.routes, strict=True)
    )
    pair = stream.Pair(native, fp32, noise)

    beh_records, beh_bytes, beh_off = [], [], 0
    for i in range(24):
        if i < 16:
            ids = np.asarray([i + 1, 5, 6], dtype='<u4').tobytes()
        else:
            ids = np.asarray(kld_behavior.recall_ids(i - 16, lambda t: list(t.encode())), dtype='<u4').tobytes()
        count = len(ids) // 4
        beh_records.append(dict(
            index=i, ids_offset=beh_off, ids_count=count, prompt_sha256=sha(ids),
            cap=kld_behavior.TOKEN_CAPS[i // 8], stop_ids=[200], specials=[[2, '<2>']],
        ))
        beh_bytes.append(ids)
        beh_off += count

    source = dict(
        upstream='Qwen/Qwen4-35B-A3B', upstream_commit='1' * 40, code_commit='4' * 40,
        weights={'model.safetensors': '7' * 64}, licenses=['Apache-2.0'],
        config_sha256='8' * 64, tokenizer_sha256='8' * 64, template_sha256='8' * 64,
        processor_sha256='8' * 64, environment_sha256='8' * 64, vocabulary_sha256='8' * 64,
    )
    cid = sha(b''.join(bytes.fromhex(sha(x)) for x in (
        b''.join(canonical(c) + b'\n' for c in cases), raw_ids
    )))
    reasons = dict(
        scale='scale changed the logit distribution', expert='selected expert changed',
        position='position ID changed', image_span='image span missing',
        byte='reference SHA-256 mismatch',
    )

    if verified:
        ed25519 = pytest.importorskip('cryptography.hazmat.primitives.asymmetric.ed25519')
        cal_dir = tmp_path / 'cal'
        cal_dir.mkdir(exist_ok=True)
        cal_lines = [canonical(dict(ids=[250 + (i + j) % 9 for j in range(40)], text=f'cal {i}', images=[]))
                     for i in range(4)]
        cal_data = b'\n'.join(cal_lines) + b'\n'
        (cal_dir / 'cal.jsonl').write_bytes(cal_data)
        cal_lock = cal_dir / 'calibration.lock.json'
        cal_lock.write_bytes(canonical(dict(
            schema=1, tokenizer_sha256='8' * 64, pack_sha256='2' * 64,
            sources=[dict(path='cal.jsonl', sha256=sha(cal_data), records=4)],
        )))
        excl_key = ed25519.Ed25519PrivateKey.generate()
        prod_key = ed25519.Ed25519PrivateKey.generate()
        excl = freeze_real.build_exclusion_metadata(
            cases, raw_ids, corpus_id=cid, tokenizer_sha256='8' * 64, pack_sha256='2' * 64,
            calibration_index=cal_lock, exclusion_signer=excl_key,
        )
        cal_sha = excl['calibration_sha256']
        excl_pub = excl_key.public_key().public_bytes_raw().hex()
        prod_pub = prod_key.public_key().public_bytes_raw().hex()

        def faults_builder(*, corpus_id, producer_sha256, reference_sha256, reference_bytes=None, reference_path=None):
            body = dict(
                schema=1, implementation='upstream', family='qwen4', corpus_id=corpus_id,
                source_sha256=sha(canonical(source)), producer_sha256=producer_sha256,
                reference_sha256=reference_sha256,
                failures={k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()},
            )
            return dict(body, signature=prod_key.sign(canonical(body)).hex())
    else:
        excl = freeze_real.build_exclusion_metadata(
            cases, raw_ids, corpus_id=cid, tokenizer_sha256='8' * 64, pack_sha256='2' * 64,
        )
        cal_sha = '6' * 64
        excl_pub = '5' * 64
        prod_pub = '7' * 64

        def faults_builder(*, corpus_id, producer_sha256, reference_sha256, reference_bytes=None, reference_path=None):
            return dict(
                schema=1, implementation='upstream', family='qwen4', corpus_id=corpus_id,
                source_sha256=sha(canonical(source)), producer_sha256=producer_sha256,
                reference_sha256=reference_sha256,
                failures={k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()},
                signature='0' * 128,
            )

    bundle_dir = tmp_path / ('verified_bundle' if verified else 'bundle')
    pkg = freeze_real.package_bundle(
        bundle_dir, family='qwen4', vocab=vocab, source=source, case_records=cases,
        ids_bytes=raw_ids, behavior_records=beh_records, behavior_bytes=b''.join(beh_bytes),
        pair=pair, build_sha256='9' * 64, pack_sha256='2' * 64, tower='3' * 64,
        kv_profile='pool-bf16.kv-fp16', exclusion_receipt=excl, faults_builder=faults_builder,
    )
    lock_path = tmp_path / ('verified.lock.json' if verified else 'reference.lock.json')
    entry = freeze_real.build_lock_entry(
        dataset_id='sample-user/crucible-reference', hf_commit='4' * 40,
        manifest=pkg['manifest'], manifest_bytes=pkg['manifest_bytes'],
        calibration_sha256=cal_sha, exclusion_key_hex=excl_pub, producer_key_hex=prod_pub,
    )
    freeze_real.write_lock(lock_path, [entry], bundle_root=bundle_dir)
    return bundle_dir, lock_path, pkg


def test_sec22_plan_and_verify_require_digest_and_check_git_blob_sha1(tmp_path):
    import hashlib
    from tools.kld_reference import staging
    from tools.kld_reference.schema import sha

    rev = 'a' * 40
    dest = tmp_path / 'weights'
    # Missing both lfs and oid must fail closed during planning.
    with pytest.raises(ValueError, match='digest|oid'):
        staging.plan_weight_fetch(
            [dict(type='file', path='config.json', size=16)],
            dest, repo='Qwen/Qwen4-35B-A3B', revision=rev,
        )
    # _verify_file_digest must fail closed if a FetchItem has neither lfs_sha256 nor git_blob_sha1.
    payload = b'0123456789abcdef'
    part = tmp_path / 'config.json.part'
    part.write_bytes(payload)
    undigested = staging.FetchItem(
        rel_path='config.json', size=len(payload), lfs_sha256=None,
        url='https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/' + rev + '/config.json',
        command=('curl', '--globoff', '--limit-rate', '1000', '-o', str(part), '--', 'https://example.invalid'),
        git_blob_sha1=None,
    )
    with pytest.raises(ValueError, match='digest'):
        staging._verify_file_digest(part, undigested, unlink_on_error=False)
    assert part.exists()
    with pytest.raises(ValueError, match='digest'):
        staging._verify_file_digest(part, undigested, unlink_on_error=True)
    assert not part.exists()

    # Non-LFS 40-hex Git blob SHA-1 verifies `blob <len>\0<data>` and rejects same-size substitution.
    blob_oid = hashlib.sha1(f'blob {len(payload)}\0'.encode('ascii') + payload).hexdigest()
    plan = staging.plan_weight_fetch(
        [dict(type='file', path='config.json', size=len(payload), oid=blob_oid)],
        dest, repo='Qwen/Qwen4-35B-A3B', revision=rev, min_free_bytes=0,
    )
    with pytest.raises(ValueError, match='SHA-1|blob'):
        staging.fetch_source_weights(
            plan, dry_run=False, free_bytes_fn=lambda _: 10**9,
            runner=lambda cmd: (tmp_path / 'weights/config.json.part').write_bytes(b'X' * len(payload)),
        )
    ok = staging.fetch_source_weights(
        plan, dry_run=False, free_bytes_fn=lambda _: 10**9,
        runner=lambda cmd: (tmp_path / 'weights/config.json.part').write_bytes(payload),
    )
    assert ok['verified_sha256']['config.json'] == sha(payload)

    # LFS entry carrying both 64-hex lfs.oid and 40-hex pointer oid verifies binary against lfs.oid.
    lfs_dest = tmp_path / 'lfs_weights'
    pointer_oid = hashlib.sha1(b'blob 12\0lfs-pointer\n').hexdigest()
    lfs_plan = staging.plan_weight_fetch(
        [dict(type='file', path='model.safetensors', size=len(payload),
              oid=pointer_oid, lfs=dict(oid=sha(payload), size=len(payload)))],
        lfs_dest, repo='Qwen/Qwen4-35B-A3B', revision=rev, min_free_bytes=0,
    )
    lfs_ok = staging.fetch_source_weights(
        lfs_plan, dry_run=False, free_bytes_fn=lambda _: 10**9,
        runner=lambda cmd: (lfs_dest / 'model.safetensors.part').write_bytes(payload),
    )
    assert lfs_ok['verified_sha256']['model.safetensors'] == sha(payload)


def test_vtf06_staging_url_encoding_curl_flags_resolved_part_and_size_validation(tmp_path):
    from pathlib import Path
    from tools.kld_reference import staging
    from tools.kld_reference.schema import sha

    rev = 'b' * 40
    payload = b'special-name-payload'
    dest = tmp_path / 'dest'
    # Control bytes in paths must fail closed.
    for bad_path in ('bad\x00name.bin', 'bad\nname.bin', 'bad\rname.bin', 'bad\tname.bin', 'bad\x7fname.bin',
                     'dir//file.bin', 'dir/./file.bin', 'dir/file.bin/'):
        with pytest.raises(ValueError, match='path'):
            staging.plan_weight_fetch(
                [dict(type='file', path=bad_path, size=len(payload), lfs=dict(oid=sha(payload)))],
                dest, repo='Qwen/Qwen4-35B-A3B', revision=rev,
            )

    # Size and entry type validation must run before sorting (no TypeError/AttributeError).
    for bad_entries in (
        ['not-a-dict'],
        [dict(type='file', path='a.bin', size=None, lfs=dict(oid=sha(payload)))],
        [dict(type='file', path='a.bin', size='12', lfs=dict(oid=sha(payload)))],
        [dict(type='file', path='a.bin', size=True, lfs=dict(oid=sha(payload)))],
        [dict(type='file', path='a.bin', size=-5, lfs=dict(oid=sha(payload)))],
        [dict(type='file', path='a.bin', size=0, lfs=dict(oid=sha(payload)))],
        [dict(type='file', path='a.bin', size=[], lfs=dict(oid=sha(payload)))],
    ):
        with pytest.raises(ValueError):
            staging.plan_weight_fetch(bad_entries, dest, repo='Qwen/Qwen4-35B-A3B', revision=rev)

    # URL segments must be percent-encoded and curl command must pass --globoff and --.
    tricky = 'sub dir/file [1]{a}?q=1#frag%20.bin'
    real_parent = tmp_path / 'real_parent'
    real_parent.mkdir()
    link_parent = tmp_path / 'link_parent'
    link_parent.symlink_to(real_parent, target_is_directory=True)
    unresolved_dest = link_parent / 'weights'
    plan = staging.plan_weight_fetch(
        [dict(type='file', path=tricky, size=len(payload), lfs=dict(oid=sha(payload)))],
        unresolved_dest, repo='Qwen/Qwen4-35B-A3B', revision=rev, min_free_bytes=0,
    )
    item = plan.items[0]
    assert ' ' not in item.url and '?' not in item.url and '#' not in item.url
    assert '[' not in item.url and '{' not in item.url
    assert '%2520' in item.url and 'sub%20dir/' in item.url
    assert '--globoff' in item.command
    assert '--' in item.command
    assert item.command[item.command.index('--') + 1] == item.url

    # fetch_source_weights must build -o from resolved_dest, not unresolved_dest.
    seen_cmds = []

    def fake_curl(cmd):
        seen_cmds.append(cmd)
        out_path = Path(cmd[cmd.index('-o') + 1])
        out_path.write_bytes(payload)

    res = staging.fetch_source_weights(plan, dry_run=False, runner=fake_curl, free_bytes_fn=lambda _: 10**9)
    assert res['downloaded'] == 1 and len(seen_cmds) == 1
    out_arg = seen_cmds[0][seen_cmds[0].index('-o') + 1]
    expected_part = str((real_parent.resolve() / 'weights' / tricky).with_name(Path(tricky).name + '.part'))
    assert out_arg == expected_part

    # _assert_throttled_command must reject commands missing --globoff or --.
    with pytest.raises(ValueError, match='globoff'):
        staging._assert_throttled_command(('curl', '--limit-rate', '1000', '--', 'https://example.invalid'))
    with pytest.raises(ValueError, match='--'):
        staging._assert_throttled_command(('curl', '--globoff', '--limit-rate', '1000', 'https://example.invalid'))


def test_sec23_stage_hf_release_rejects_symlinks_post_load_swap_and_checks_snapshot(tmp_path, monkeypatch):
    import stat
    from tools.kld_reference import staging
    from tools.qualification import kld_manifest

    bundle_dir, lock_path, pkg = _mini_staging_bundle(tmp_path, monkeypatch, verified=False)

    # 1. Symlink staging_dir/dataset pointing to an empty external dir must fail closed.
    outside = tmp_path / 'outside'
    outside.mkdir()
    stage_link_ds = tmp_path / 'stage_link_ds'
    stage_link_ds.mkdir()
    (stage_link_ds / 'dataset').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        staging.stage_hf_release(
            bundle_dir, lock_path, stage_link_ds,
            dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
        )
    assert list(outside.iterdir()) == []
    assert not (stage_link_ds / 'upload_manifest.json').exists()

    # 2. Dangling symlink at staging_dir/dataset must fail closed.
    stage_dangling = tmp_path / 'stage_dangling'
    stage_dangling.mkdir()
    (stage_dangling / 'dataset').symlink_to(tmp_path / 'missing_target', target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        staging.stage_hf_release(
            bundle_dir, lock_path, stage_dangling,
            dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
        )

    # 3. Symlink intermediate directory (`controls`) raced into dataset/ must fail closed.
    orig_load = kld_manifest.load
    real_mkdir = os.mkdir

    def race_controls_symlink(path, mode=0o777, *, dir_fd=None):
        if path == 'controls' and dir_fd is not None:
            os.symlink(str(outside), 'controls', dir_fd=dir_fd)
            raise FileExistsError('simulated race')
        return real_mkdir(path, mode, dir_fd=dir_fd)

    with monkeypatch.context() as mp:
        mp.setattr(os, 'mkdir', race_controls_symlink)
        with pytest.raises(ValueError, match='symlink|directory'):
            staging.stage_hf_release(
                bundle_dir, lock_path, tmp_path / 'stage_race_mid',
                dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
            )
    assert list(outside.iterdir()) == []

    # 4. Post-load swap of a public bundle file between kld_manifest.load() and copy must fail closed.
    anchors = bundle_dir / 'compact/anchors.f32'
    orig_anchors = anchors.read_bytes()

    def load_then_swap(*args, **kwargs):
        loaded = orig_load(*args, **kwargs)
        mutated = bytearray(orig_anchors)
        mutated[0] ^= 0xFF
        anchors.write_bytes(bytes(mutated))
        return loaded

    stage_swap = tmp_path / 'stage_swap'
    with monkeypatch.context() as mp:
        mp.setattr(kld_manifest, 'load', load_then_swap)
        with pytest.raises(ValueError, match='digest|changed|mismatch'):
            staging.stage_hf_release(
                bundle_dir, lock_path, stage_swap,
                dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
            )
    assert not (stage_swap / 'upload_manifest.json').exists()
    anchors.write_bytes(orig_anchors)

    # 5. check_snapshot() must be invoked before stamping upload_manifest.json.
    snap_checks = []
    orig_check = kld_manifest.Bundle.check_snapshot

    def track_check(self):
        snap_checks.append(True)
        return orig_check(self)

    stage_ok = tmp_path / 'stage_ok'
    with monkeypatch.context() as mp:
        mp.setattr(kld_manifest.Bundle, 'check_snapshot', track_check)
        staged = staging.stage_hf_release(
            bundle_dir, lock_path, stage_ok,
            dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
        )
    assert len(snap_checks) >= 1
    assert (stage_ok / 'upload_manifest.json').is_file()
    for rel in staging.PUBLIC_COMPACT_FILES:
        st = (stage_ok / 'dataset' / rel).lstat()
        assert stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600
    assert staged['compact_total_bytes'] == sum(
        (stage_ok / 'dataset' / rel).stat().st_size for rel in staging.PUBLIC_COMPACT_FILES
    )


def test_sec23_stage_hf_release_verified_bundle_blocks_post_load_swap(tmp_path, monkeypatch):
    pytest.importorskip('cryptography')
    from tools.kld_reference import staging
    from tools.qualification import kld_replay

    bundle_dir, lock_path, pkg = _mini_staging_bundle(tmp_path, monkeypatch, verified=True)
    anchors = bundle_dir / 'compact/anchors.f32'
    orig_anchors = anchors.read_bytes()
    orig_verify = kld_replay.verify

    def verify_then_swap(*args, **kwargs):
        result = orig_verify(*args, **kwargs)
        mutated = bytearray(orig_anchors)
        mutated[0] ^= 0xAA
        anchors.write_bytes(bytes(mutated))
        return result

    stage_bad = tmp_path / 'stage_verified_swap'
    with monkeypatch.context() as mp:
        mp.setattr(kld_replay, 'verify', verify_then_swap)
        with pytest.raises(ValueError, match='digest|changed|mismatch'):
            staging.stage_hf_release(
                bundle_dir, lock_path, stage_bad,
                dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
            )
    assert not (stage_bad / 'upload_manifest.json').exists()


def _run_with_alarm(seconds: int, fn):
    import signal

    class _AlarmExpired(RuntimeError):
        pass

    def _on_alarm(signum, frame):
        raise _AlarmExpired('blocking open(2) deadlock detected')

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def test_r1_h1_staging_fifo_no_deadlock(tmp_path):
    from tools.kld_reference import staging
    from tools.kld_reference.schema import sha

    rev = 'c' * 40
    payload = b'0123456789abcdef'
    fifo = tmp_path / 'pipe.bin'
    os.mkfifo(fifo)
    item = staging.FetchItem(
        rel_path='pipe.bin', size=len(payload), lfs_sha256=sha(payload),
        url='https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/' + rev + '/pipe.bin',
        command=('curl', '--globoff', '--limit-rate', '1000', '-o', str(fifo), '--',
                 'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/' + rev + '/pipe.bin'),
    )
    with pytest.raises(ValueError, match='regular'):
        _run_with_alarm(2, lambda: staging._verify_file_digest(fifo, item, unlink_on_error=False))

    src_dir = tmp_path / 'copy_src'
    dst_dir = tmp_path / 'copy_dst'
    src_dir.mkdir()
    dst_dir.mkdir()
    os.mkfifo(src_dir / 'pipe.bin')
    src_fd = os.open(src_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    dst_fd = os.open(dst_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        with pytest.raises(ValueError, match='regular'):
            _run_with_alarm(
                2,
                lambda: staging._copy_verified_regular_file(
                    src_fd, dst_fd, 'pipe.bin',
                    expected_size=len(payload), expected_sha256=sha(payload), rel='pipe.bin',
                ),
            )
    finally:
        os.close(src_fd)
        os.close(dst_fd)


def test_r1_m2_staging_unlink_and_fetch_reject_non_regular(tmp_path):
    from tools.kld_reference import staging
    from tools.kld_reference.schema import sha

    rev = 'c' * 40
    payload = b'0123456789abcdef'
    fifo = tmp_path / 'keep_fifo'
    os.mkfifo(fifo)
    keep_dir = tmp_path / 'keep_dir'
    keep_dir.mkdir()
    staging._unlink_if_regular(keep_dir)
    assert keep_dir.is_dir()
    staging._unlink_if_regular(fifo)
    assert os.path.lexists(fifo)

    for kind in ('dir_target', 'fifo_target', 'dir_part', 'fifo_part'):
        dest = tmp_path / f'dest_{kind}'
        dest.mkdir()
        if kind == 'dir_target':
            (dest / 'weights.bin').mkdir()
        elif kind == 'fifo_target':
            os.mkfifo(dest / 'weights.bin')
        elif kind == 'dir_part':
            (dest / 'weights.bin.part').mkdir()
        elif kind == 'fifo_part':
            os.mkfifo(dest / 'weights.bin.part')
        plan = staging.plan_weight_fetch(
            [dict(type='file', path='weights.bin', size=len(payload), lfs=dict(oid=sha(payload)))],
            dest, repo='Qwen/Qwen4-35B-A3B', revision=rev, min_free_bytes=0,
        )
        called = []
        with pytest.raises(ValueError, match='regular'):
            _run_with_alarm(
                2,
                lambda p=plan, c=called: staging.fetch_source_weights(
                    p, dry_run=False, runner=lambda cmd: c.append(cmd), free_bytes_fn=lambda _: 10**9
                ),
            )
        assert called == []


def test_r1_m3_copy_verified_regular_file_caps_before_write(tmp_path, monkeypatch):
    from tools.kld_reference import staging
    from tools.kld_reference.schema import sha

    payload = b'0123456789abcdef'
    grow_src = tmp_path / 'grow_src'
    grow_dst = tmp_path / 'grow_dst'
    grow_src.mkdir()
    grow_dst.mkdir()
    grow_file = grow_src / 'data.bin'
    grow_file.write_bytes(payload)
    orig_read = os.read
    orig_write_all = staging._write_all_fd
    written_total = [0]
    grew = [False]

    def growing_read(fd, n):
        if not grew[0]:
            grew[0] = True
            with grow_file.open('ab') as fh:
                fh.write(b'Z' * 64)
        return orig_read(fd, n)

    def count_write_all(fd, data):
        written_total[0] += len(data)
        return orig_write_all(fd, data)

    s_fd = os.open(grow_src, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    d_fd = os.open(grow_dst, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(os, 'read', growing_read)
            mp.setattr(staging, '_write_all_fd', count_write_all)
            with pytest.raises(ValueError, match='size'):
                staging._copy_verified_regular_file(
                    s_fd, d_fd, 'data.bin',
                    expected_size=len(payload), expected_sha256=sha(payload), rel='data.bin',
                )
    finally:
        os.close(s_fd)
        os.close(d_fd)
    assert written_total[0] <= len(payload)
    assert not (grow_dst / 'data.bin').exists()


def test_r1_l2_stage_hf_release_prechecks_bundle_separation_before_mkdir(tmp_path, monkeypatch):
    from tools.kld_reference import staging

    bundle_dir, lock_path, pkg = _mini_staging_bundle(tmp_path / 'l2', monkeypatch, verified=False)
    nested_stage = bundle_dir / 'inside_bundle_stage'
    with pytest.raises(ValueError, match='separate'):
        staging.stage_hf_release(
            bundle_dir, lock_path, nested_stage,
            dataset_id='sample-user/crucible-reference', regime_summary=pkg['regime_summary'],
        )
    assert not nested_stage.exists()
