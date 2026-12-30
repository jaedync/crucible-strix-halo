import pytest

from bench.rabitq.check import summary


def test_fixed_length_pairs_and_telemetry():
    lines = [f'preset=sampled pair={i} arm={arm} tokens=64 seconds={sec} W=100 MHz=2400 s0=100 s2=20 calls=64 bad=0 uncertified=0'
             for i in range(1, 6) for arm, sec in [('v1', '1.5'), ('v2', '1.25')]]
    assert summary(lines, 'sampled') == pytest.approx(.2)
    for broken in (lines[:-2], lines[::-1], lines[:-1] + [lines[-1].replace('64', '63')],
                   lines[:-1] + [lines[-1].replace('100', 'nan')],
                   [lines[0].replace('calls=64', 'calls=0')] + lines[1:],
                   lines[:-1] + [lines[-1].replace('uncertified=0', 'uncertified=64')],
                   lines + ['v1 differs from dense decode']):
        with pytest.raises(ValueError):
            summary(broken, 'sampled')
