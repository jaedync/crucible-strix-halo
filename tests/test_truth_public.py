# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import crucible_truth as cli
from tools.qualification import kld_openai as external


CLI = Path(__file__).resolve().parents[1]/'tools/crucible_truth.py'


def test_offline_plan_and_fault_controls(tmp_path):
    plan = subprocess.check_output([sys.executable, CLI, 'plan', '--family', 'all'], cwd=tmp_path, timeout=30)
    assert len(json.loads(plan)['families']) == 8
    receipt = subprocess.check_output([sys.executable, CLI, 'verify-faults', '--require-all-red'],
                                      cwd=tmp_path, timeout=30)
    assert set(json.loads(receipt)['failures']) == {'scale', 'expert', 'position', 'image_span', 'byte'}
    assert cli.main(['verify-faults', '--require-all-red', '--reference', str(tmp_path)]) == 1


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


def test_public_compact_and_full_replay(tmp_path, monkeypatch, capsys):
    from kld_test_pack import replay_pack
    from tools.qualification import kld_replay
    root, lock = replay_pack(tmp_path, monkeypatch)
    args = ['verify', '--family', 'qwen4', '--root', str(root), '--lock', str(lock)]
    assert cli.main([*args, '--compact']) == 0
    compact = json.loads(capsys.readouterr().out)
    assert compact['scope'] == 'compact_audit' and compact['anchors'] == 96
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
