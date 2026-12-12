"""The absolute spill gate covers each model, including shared kernel names."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


REGS = Path(__file__).resolve().parents[1] / 'tools' / 'kernel_regs.py'


def check(*paths):
    return subprocess.run([sys.executable, '-I', REGS, 'check-spills', *paths],
                          text=True, capture_output=True, timeout=15)


def record(path, **values):
    path.write_text(json.dumps({'kernels': {'shared': {'vgpr': 128, **values}}}))
    return path


def test_zero_spills(tmp_path):
    result = check(record(tmp_path / 'model.json'))
    assert result.returncode == 0, result.stderr
    assert 'kernels: 1, with scratch or spills: 0' in result.stdout


@pytest.mark.parametrize('field', ['scratch', 'vgpr_spill', 'sgpr_spill'])
def test_each_model_checked_separately(tmp_path, field):
    clean = record(tmp_path / 'one.json')
    other = record(tmp_path / 'two.json', **{field: 1})
    result = check(clean, other)
    assert result.returncode == 1, result.stderr
    assert 'two.json' in result.stdout
    assert 'shared' in result.stdout
    assert f'{field}=1' in result.stdout


def test_empty_input_is_not_a_pass(tmp_path):
    empty = tmp_path / 'empty.json'
    empty.write_text('{"kernels": {}}')
    result = check(empty)
    assert result.returncode == 2
    assert 'no kernels to check' in result.stderr


def test_directory_cannot_mask_a_second_model(tmp_path):
    record(tmp_path / 'first.json')
    record(tmp_path / 'second.json', sgpr_spill=1)
    result = check(tmp_path)
    assert result.returncode == 2
    assert 'individual build files' in result.stderr


@pytest.mark.parametrize('counts', [(2, 0), (0, 2)])
def test_repeated_symbol_in_split_build(tmp_path, counts):
    asm = tmp_path / 'split.s'
    asm.write_text(''.join(
        '.amdgpu_metadata\namdhsa.kernels:\n  - .symbol: shared.kd\n'
        f'    .sgpr_spill_count: {count}\n.end_amdgpu_metadata\n' for count in counts))
    result = check(asm)
    assert result.returncode == 1, result.stderr
    assert 'sgpr_spill=2' in result.stdout
    assert 'kernels: 2, with scratch or spills: 1' in result.stdout
