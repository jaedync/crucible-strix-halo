# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np
import pytest

from tools.qualification import kld_metrics as m, kld_policy as p


def cohort(scope='full'):
    full = scope == 'full'
    n = 1024 if full else 512
    categories = np.repeat(p.categories('qwen4'), np.array([16, 16, 24, 24, 24, 24]) * (8 if full else 4))
    lengths = np.full(n, 64)
    lengths[categories == 'long_context_64k'] = np.repeat(p.LENGTHS[:4 if full else 2], 48)
    meta = dict(categories=categories, lengths=lengths, clusters=np.arange(n)//8, steps=np.arange(n)%8,
                gaps=(np.arange(n)%8)/10, row_ids=np.arange(n))
    arm = np.zeros((n, 6))
    arm[::2, 0] = 10
    scores = m.score(arm, arm, arm, np.zeros(n, dtype=int))
    identity = dict(family='qwen4', manifest_sha256='a'*64, upstream_commit='a'*40, pack_sha256='b'*64,
                    trunk=None, kv_profile='bf16', tower='c'*64, protocol_version='1')
    policy = dict(identity=identity.copy(), sealed=True, mean=.125, top1=.85, top5=.95, delta=.006)
    evidence = dict(exclusion='verified', producer='upstream', faults=True, behavior=24 if full else 4)
    return dict(scores=scores, baseline=copy.deepcopy(scores), meta=meta, policy=policy,
                identity=identity, scope=scope, evidence=evidence, draws=64)


def test_verified_scopes():
    for scope in ('full', 'smoke_only'):
        result = p.evaluate(**cohort(scope))
        assert result['passed'] and result['scope'] == scope
        assert result['release'] is (scope == 'full')
        assert len(result['coverage']) == 18
        assert result['summary']['overall']['3p_ship']['count'] == (1024 if scope == 'full' else 512)
        assert result['summary']['overall']['ship_flips']['denominator'] > 0
        assert result['intervals']['3p_ship']['mean'] == [0, 0]


def test_identity_and_incomplete_evidence():
    data = cohort()
    for field in data['identity']:
        with pytest.raises(ValueError):
            p.evaluate(**dict(data, identity=dict(data['identity'], **{field: 'unknown'})))
    for delta in (dict(extra=True), dict(sealed=False), dict(top1=1.1), dict(mean=float('nan'))):
        with pytest.raises(ValueError):
            p.evaluate(**dict(data, policy=dict(data['policy'], **delta)))
    for field, value in [('exclusion', 'UNVERIFIED_CALIBRATION'), ('producer', 'synthetic'),
                         ('behavior', 23), ('faults', False)]:
        with pytest.raises(ValueError):
            p.evaluate(**dict(data, evidence=dict(data['evidence'], **{field: value})))
    for delta in (dict(baseline=None), dict(scores={}), dict(scope='compact_audit'), dict(scope='smoke_only')):
        with pytest.raises(ValueError):
            p.evaluate(**dict(data, **delta))
    data['meta']['categories'][:128] = 'unknown'
    with pytest.raises(ValueError):
        p.evaluate(**data)
    with pytest.raises(ValueError):
        p.evaluate(**dict(cohort('smoke_only'), scope='full'))


def test_unknown_modes_and_wrong_role_metrics():
    data = cohort()
    for field, value in [('family', 'unknown'), ('protocol_version', '2'), ('trunk', 'b'*64),
                         ('tower', None), ('kv_profile', ''), ('upstream_commit', 'main')]:
        identity = dict(data['identity'], **{field: value})
        with pytest.raises(ValueError):
            p.validate_policy(dict(data['policy'], identity=identity), identity)
    for field in m.DIRECTIONS:
        bad = data['scores'].copy()
        del bad[field]
        with pytest.raises(ValueError):
            p.evaluate(**dict(data, scores=bad))


def test_bad_control_and_p99_only_regression():
    data = cohort()
    for name in ('3p_ship', '3p_exact'):
        data['scores'][name][:] = .125
        data['baseline'][name][:] = .125
    assert p.evaluate(**data)['passed']
    data['scores']['3p_ship'][:] = np.nextafter(.125, 1)
    assert '3p_ship:mean' in p.evaluate(**data)['errors']
    data = cohort()
    # Every draw has ten unchanged outliers (four prose, six long) and three
    # changed rows immediately below them. Only the p99 check must fail.
    data['meta']['clusters'][:128] = np.repeat(np.arange(4), 32)
    data['meta']['clusters'][256:448] = np.repeat(np.arange(32, 35), 64)
    for values in (data['scores'], data['baseline']):
        values['3p_ship'][1:128:32] = .2
        values['3p_ship'][641:688:8] = .2
    data['scores']['3p_ship'][259:448:64] = .08
    result = p.evaluate(**data)
    assert result['errors'] == ['3p_ship:p99']
    assert result['intervals']['3p_ship']['p99'][1] > .06


def test_inclusive_nonbinary_limits_and_one_ulp_failure():
    data = cohort()
    for name in ('3p_ship', '3p_exact'):
        data['scores'][name][:] = .2
        data['baseline'][name][:] = .2
    data['policy']['mean'] = .2
    data['scores']['ship_3p'][:] = .006
    for key in ('ship_top1', 'ship_top5'):
        for arm in ('scores', 'baseline'):
            data[arm][key][1::16] = False
    data['policy'].update(top1=.9375, top5=.9375)
    result = p.evaluate(**data)
    assert result['errors'] == []
    assert result['intervals']['ship_3p']['mean'] == [.006, .006]
    data['scores']['ship_3p'][:] = np.nextafter(.006, 1.)
    data['scores']['3p_ship'][:] = np.nextafter(.2, 1.)
    data['policy'].update(top1=float(np.nextafter(.9375, 1.)), top5=float(np.nextafter(.9375, 1.)))
    assert set(p.evaluate(**data)['errors']) == {'ship_3p:paired_mean', '3p_ship:mean', 'ship:top1', 'ship:top5'}


def test_both_diagnostic_directions_have_paired_limits():
    data = cohort()
    for name in ('ship_exact', 'exact_ship'):
        data['scores'][name][:] = .017545
    result = p.evaluate(**data)
    assert set(m.DIRECTIONS) == set(result['intervals'])
    assert {'ship_exact:paired_mean', 'exact_ship:paired_mean'} <= set(result['errors'])


def test_missing_router_and_sparse_cell():
    data = cohort()
    data['meta']['gaps'] = None
    with pytest.raises(ValueError):
        p.evaluate(**data)
    data = cohort()
    data['meta']['clusters'][:128] = 0
    assert any('coverage' in error for error in p.evaluate(**data)['errors'])


def test_identically_wrong_arms_and_new_flip():
    data = cohort()
    for name in ('3p_ship', '3p_exact'):
        data['scores'][name][:] = 2
    data['scores']['ship_top1'][0] = False
    result = p.evaluate(**data)
    assert {'3p_ship:mean', '3p_exact:mean', 'ship:syntax_flip'} <= set(result['errors'])


def test_bootstrap_matches_expanded_draws():
    from tools.qualification.kld_intervals import tail_statistics
    rng = np.random.default_rng(19)
    x = rng.random(123)
    peak = rng.random(len(x))
    weights = rng.integers(0, 4, (33, len(x)))
    actual = tail_statistics(x, weights, peak)
    for i, draw in enumerate(weights):
        values = np.repeat(x, draw)
        assert actual['p99'][i] == pytest.approx(np.quantile(values, .99))
        assert actual['cvar99'][i] == pytest.approx(m.summary(values)['cvar99'])
        assert actual['fork'][i] == pytest.approx(values[m.forks(np.repeat(peak, draw))].mean())
