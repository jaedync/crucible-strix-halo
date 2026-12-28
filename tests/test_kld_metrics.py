# SPDX-License-Identifier: Apache-2.0
from decimal import Decimal, localcontext

import numpy as np
import pytest

from tools.qualification import kld_metrics as m


@pytest.mark.parametrize('draws', [0, -1, True, 1.0])
def test_positive_integer_draws(draws):
    with pytest.raises(ValueError, match='draw'):
        m.bootstrap([0], [0], draws)


def test_empty_interval_fails_cleanly():
    from tools.qualification.kld_intervals import Paired, interval
    paired = Paired([0, 1], ['s', 's'], 1)
    paired.counts = np.array([[2, 0]])
    with pytest.raises(ValueError, match='draw'):
        interval(paired.means([np.arange(2)], np.array([False, True]))[0])


def test_full_and_reverse_with_decimal():
    p, q = [[1, 3, 3, -9, 4, 1]], [[2, 2, -1, 4, 6, 0]]
    with localcontext() as ctx:
        ctx.prec = 55
        def probabilities(values):
            raw = [Decimal(x).exp() for x in values[0]]
            return [x/sum(raw) for x in raw]
        a, b = probabilities(p), probabilities(q)
        expected = sum(x*(x/y).ln() for x, y in zip(a, b))
    result = m.score(np.array(p), np.array(q), np.array(q)+10, [0])
    assert result['3p_ship'][0] == pytest.approx(float(expected), abs=1e-14)
    assert result['3p_ship'][0] != result['ship_3p'][0]
    assert result['3p_exact'][0] == result['3p_ship'][0]
    assert result['ship_exact'][0] == result['exact_ship'][0] == 0
    assert result['exact_3p'][0] == result['ship_3p'][0]
    assert result['3p_nll'][0] == pytest.approx(-float(a[0].ln()))
    assert result['ship_top1'][0]
    assert result['ship_top5'][0]
    with pytest.raises(ValueError):
        m.score(np.array(p), np.array(q), np.array(q), [-1])


def test_ties_uniform_extremes():
    huge = np.finfo(np.float32).max
    p = np.array([[0]*6, [huge, 0, 0, 0, 0, -huge]], dtype=np.float32)
    assert m.top(p, 5).tolist() == [[0, 1, 2, 3, 4]] * 2
    result = m.score(p, -p, p, [1, 0])
    assert result['3p_ship'][1] == pytest.approx(2*float(huge))
    assert result['entropy'].tolist() == pytest.approx([np.log(6), 0])
    assert result['ship_overlap'][1] == .8
    assert result['ship_equal5'].tolist() == [True, False]
    assert not result['ship_top5'][1]
    with pytest.raises(ValueError):
        m.log_softmax([[np.nan, 1]])


def test_common_partition_21_ids_and_tail():
    p = np.array([.05]*19 + [.0255, .0245])
    q = np.array([.05]*19 + [.0245, .0255])
    bucket, gap, bound = m.grouped(np.log(p), np.log(q), range(19))
    assert bucket == pytest.approx(0, abs=1e-15)
    assert bucket+gap == pytest.approx(.0000400053, abs=1e-10)
    assert gap <= bound
    # Different top lists with a missing-token floor can exceed the true divergence.
    from tools.rival.kld import kl as legacy
    top_p = {i: np.log(x) for i, x in enumerate(p) if i != 20}
    top_q = {i: np.log(x) for i, x in enumerate(q) if i != 19}
    assert legacy(top_p, top_q) == pytest.approx(.0010201360, abs=1e-10)
    assert legacy(top_p, top_q) > 25*(bucket+gap)
    for epsilon in (1e-5, 1e-12, 1e-30):
        bucket, gap, bound = m.grouped(np.log([.9, .09, .01]), np.log([.9, epsilon, .1-epsilon]), [0])
        assert bucket < 1e-14 and .79 < gap <= bound
    rng = np.random.default_rng(1)
    for size in (4, 21, 257, 513):
        p, q = rng.uniform(-15, 15, (2, size))
        bucket, gap, bound = m.grouped(p, q, range(min(size-1, 256)))
        assert bucket + gap == pytest.approx(m.kl(m.log_softmax(p), m.log_softmax(q)), abs=1e-13)
        assert 0 <= gap <= bound + 1e-14


def test_compact_grouping_uses_one_common_partition():
    from tools.qualification import kld_rows as rows
    p = np.linspace(-1, 1, 320)
    q = np.roll(p, 32)
    native, candidate = (np.array([rows.compact_row(x)], dtype=rows.COMPACT)[0] for x in (p, q))
    common = np.intersect1d(native['ids'], candidate['ids'])
    result = m.compact_grouped(native, candidate)
    assert result['scope'] == 'compact_audit' and result['common'] == len(common)
    assert result['lower_bound'] == pytest.approx(m.grouped(p, q, common)[0], abs=1e-14)
    candidate['tail_mass'] = 0
    with pytest.raises(ValueError):
        m.compact_grouped(native, candidate)


def test_tail_only_shift_bounds_logit_drift():
    from tools.qualification import kld_rows as rows
    native = np.zeros(260)
    promoted = native.copy()
    promoted[256:] = -.1
    records = [np.array([rows.compact_row(x)], dtype=rows.COMPACT)[0] for x in (native, promoted)]
    result = m.compact_grouped(*records)
    assert result['min_max_error'] == pytest.approx(.05, abs=1e-14)
    assert result['min_max_error'] > .04


def test_regimes_ties_and_fork():
    entropy = [.1, 1.5, 0, 2] * 5
    flags = m.regimes(entropy, ['one']*20, [0]*20)
    assert np.flatnonzero(flags['router']).tolist() == [0, 1]
    assert np.flatnonzero(flags['syntax']).tolist() == [2, 6, 10, 14, 18]
    assert np.flatnonzero(flags['fork']).tolist() == [3, 7, 11, 15, 19]
    assert m.regimes(entropy, ['one']*20, None)['router'] is None
    assert m.route_gap([[0., 2., 4., 3.], [-10., 4., 2., 2.]], 2) == (0., 1, 2, 3)
    assert m.forks(np.ones(1024)).tolist() == list(range(103))
    assert m.high_confidence([.9, .9001]).tolist() == [False, True]


def test_fractional_tail_and_paired_cluster_draws():
    x = np.arange(1024.)
    assert m.summary(x)['cvar99'] == pytest.approx((x[-10:].sum()+.24*x[-11])/10.24)
    assert m.summary(x)['p99'] == pytest.approx(1023*.99)
    assert m.summary([42.])['cvar99'] == 42
    groups = ['a', 'b', 'a', 'b', 'c']
    draws = m.bootstrap(groups, [0]*4+[1], draws=100)
    np.testing.assert_array_equal(draws, m.bootstrap(groups, [0]*4+[1], draws=100))
    np.testing.assert_array_equal(draws[:, 0], draws[:, 2])
    assert (draws[:, 4] == 1).all()
    assert set(draws[:, 0]) == {0, 1, 2}
    with pytest.raises(ValueError):
        m.bootstrap(groups, [0, 0, 1, 0, 1])
