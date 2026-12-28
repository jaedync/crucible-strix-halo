# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import crucible_ref as cli
from tools.qualification import kld_openai as external


CLI = Path(__file__).resolve().parents[1]/'tools/crucible_ref.py'


def test_offline_plan_and_fault_controls(tmp_path):
    plan = subprocess.check_output([sys.executable, CLI, 'plan', '--family', 'all'], cwd=tmp_path, timeout=30)
    assert len(json.loads(plan)['families']) == 8
    receipt = subprocess.check_output([sys.executable, CLI, 'verify-faults', '--require-all-red'],
                                      cwd=tmp_path, timeout=30)
    assert set(json.loads(receipt)['failures']) == {'scale', 'expert', 'position', 'image_span', 'byte'}
    assert cli.main(['verify-faults', '--require-all-red', '--reference', str(tmp_path)]) == 1


def test_reference_directory_help_and_compatibility(tmp_path, capsys):
    from tools import family_qualification as suite
    for flag in ('--kld-reference-dir', '--kld-ground-truth-dir'):
        args = [flag, str(tmp_path)]
        assert cli.parser().parse_args(['verify', '--family', 'qwen4', '--full', *args]).root == tmp_path
        assert suite.options(['--mode', 'quick', '--bin-dir', str(tmp_path), *args]).kld_reference_dir == tmp_path
    with pytest.raises(SystemExit) as exc:
        cli.parser().parse_args(['verify', '--help'])
    assert exc.value.code == 0
    for usage in (capsys.readouterr().out, suite.parser().format_help()):
        assert '--kld-reference-dir' in usage and '--kld-ground-truth-dir' not in usage


def test_corpus_and_missing_calibration(tmp_path, capsys):
    output = tmp_path/'corpus'
    assert cli.main(['corpus', '--family', 'inkling2', '--out', str(output), '--seed', '20261227']) == 0
    assert json.loads(capsys.readouterr().out)['cases'] == 128
    assert cli.main(['exclude', '--corpus', str(output), '--calibration-index', str(tmp_path/'missing')]) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'UNVERIFIED_CALIBRATION'


def test_public_scope_requires_complete_local_bundle(tmp_path, capsys):
    args = ['verify', '--family', 'qwen4', '--root', str(tmp_path)]
    for scope in ('--full', '--compact'):
        assert cli.main([*args, scope]) == 1
        assert str(tmp_path) not in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, '--full', '--compact'])
    assert exc.value.code == 2


@pytest.mark.parametrize('width', [1, 20, 256])
def test_common_lists_are_never_full(width):
    known = {i: np.log(.5/width) for i in range(width)}
    result = external.compare_lists(known, known)
    assert result['scope'] == 'grouped' and result['common'] == width and result['kl'] == 0
    assert external.compare_lists(known, {500: -1.})['scope'] == 'unsupported'
    assert external.compare_lists({0: 0.}, {0: 0.})['scope'] == 'indeterminate'
    with pytest.raises(ValueError):
        external.map_tokens([(b'x', 1), (b'x', 2)])
    assert external.map_tokens([(b'x', 1)]) == {b'x': 1}


@pytest.mark.parametrize('bad', ['kl_native_fp32', 'kl_fp32_native', 'max_error'])
def test_per_row_precision_proof_even_when_mean_passes(monkeypatch, bad):
    from types import SimpleNamespace
    from tools.qualification import kld_replay as replay, kld_rows, kld_metrics as m
    a = np.linspace(1, 0, 260)
    b = a[::-1]
    native = np.array([kld_rows.compact_row(a)]*2, dtype=kld_rows.COMPACT)
    promoted = np.array([kld_rows.compact_row(b), kld_rows.compact_row(a)], dtype=kld_rows.COMPACT)
    item = dict(native_top1=0, fp32_top1=259, top1_flip=True, repeatable=True, max_error=1.,
                route_changes=0, kl_native_fp32=.5, kl_fp32_native=.5, row_id=0)
    records = [item, dict(item, row_id=1, fp32_top1=0, top1_flip=False)]
    item[bad] = 0.
    monkeypatch.setattr(replay.rows, 'read_compact', lambda *args: (native, promoted, native))
    monkeypatch.setattr(replay.inputs, 'lines', lambda *args: records)
    logp = m.log_softmax(a)
    meta = dict(categories=['prose_factual']*2, gaps=None)
    positions = [dict(regime_bits=2, H_nats=float(-np.sum(np.exp(logp)*logp)))]*2
    with pytest.raises(ValueError, match='precision'):
        replay._compact(SimpleNamespace(vocab=260, root=None), meta, positions)


def test_public_compact_and_full_replay(tmp_path, monkeypatch, capsys):
    from kld_test_pack import replay_pack
    from tools.qualification import kld_replay
    root, lock = replay_pack(tmp_path, monkeypatch)
    args = ['verify', '--family', 'qwen4', '--root', str(root), '--lock', str(lock)]
    assert cli.main([*args, '--compact']) == 0
    compact = json.loads(capsys.readouterr().out)
    assert compact['scope'] == 'compact_audit' and compact['anchors'] == 96
    assert compact['dataset_id'] == json.loads(lock.read_bytes())['entries'][0]['dataset_id']
    assert compact['rows'] == 1024 and compact['release'] is False
    assert compact['precision_lower_bound'] == 0
    from tools.qualification import kld_manifest
    compact_only = kld_manifest.load(root, lock, 'qwen4', 'compact_audit')
    with pytest.raises(ValueError, match='scope'):
        kld_replay.verify(compact_only, 'full')
    assert cli.main([*args, '--full', '--published']) == 1
    # CI can disable namespaces. The behavior suite separately checks the real sandbox.
    seen = []
    def grade(records, scope):
        seen.append(scope)
        return len(records)
    monkeypatch.setattr(kld_replay, 'grade_suite', grade)
    assert cli.main([*args, '--full']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['scope'] == 'full' and result['passed'] and not result['release']
    assert seen == ['full'] and result['draws'] == 10000
    assert result['summary']['overall']['3p_exact']['mean'] == 0
    assert result['summary']['overall']['3p_ship']['count'] == 1024
    ship = root/'results/ship.kld'
    ship.write_bytes((root/'results/exact.kld').read_bytes())
    assert cli.main([*args, '--full']) == 1
