"""Replay the at-sync model against the Python promotion and recovery code."""
from pathlib import Path
import runpy


SUITE = Path(__file__).parent / 'formal' / 'torchspec-promote-watchdog'


def test_torchspec_promote_watchdog_conformance(tmp_path):
    suite = runpy.run_path(str(SUITE / 'replay.py'))
    traces = suite['load_traces']()
    assert len(traces) >= 100
    with suite['production']() as code:
        for index, trace in enumerate(traces):
            suite['replay'](code, trace, tmp_path / str(index))
