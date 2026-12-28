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
    args = ['--family', 'qwen4', '--mode', 'quick', '--batteries', 'kld_ground_truth',
            '--kld-lock', str(lock), '--kld-ground-truth-dir', str(root), '--checkpoint', str(checkpoint),
            '--kld-driver-dir', str(tmp_path), '--out-dir', str(out)]
    code = suite.main(args)
    report = json.loads((out/'report.json').read_bytes())
    row = report['families']['qwen4']
    assert code == 0, row['batteries']
    assert row['servers'] == [] and row['kld']['scope'] == 'smoke_only' and not row['kld']['release']
    assert row['kld']['rows'] == 512 and row['metrics']['kld.3p_ship.overall.mean_nats'] == 0
    assert '| smoke_only | 512 | 18432 |' in (out/'report.md').read_text()
    assert str(tmp_path) not in str(row)
