# SPDX-License-Identifier: Apache-2.0
"""Evaluate only a sealed policy against the pinned cohort and control build."""
import math
import re
from collections import Counter

import numpy as np

from tools.kld_reference.schema import digest, keys, require
from . import kld_metrics as m
from .kld_intervals import Paired, interval

LENGTHS = (4096, 16384, 32768, 65536)
LONG = 'long_context_64k'
IDENTITY = ('manifest_sha256', 'family', 'upstream_commit', 'pack_sha256', 'trunk', 'kv_profile',
            'tower', 'protocol_version')
RATES = tuple(arm+'_'+stat for arm in ('ship', 'exact') for stat in ('top1', 'top5', 'overlap', 'equal5'))
NLL = tuple(arm+'_nll' for arm in m.ARMS)
METRICS = (*m.DIRECTIONS, *RATES, *NLL, 'peak', 'entropy', *(k+'_roundoff' for k in m.DIRECTIONS))
UPSTREAM = ('3p_ship', '3p_exact', 'ship_3p', 'exact_3p')


def categories(family):
    return ('prose_factual', 'math_and_reasoning_cot', 'code_and_diffs', 'tool_calling_and_json', LONG,
            'structured_text' if family == 'inkling2' else 'multimodal_vision')


def validate_policy(policy, identity):
    from tools.kld_reference.corpus import VOCAB
    keys(policy, ('identity', 'sealed', 'mean', 'top1', 'top5', 'delta'))
    keys(identity, IDENTITY)
    require(policy['identity'] == identity and policy['sealed'] is True, 'Unapproved KLD policy')
    family = identity['family']
    require(family in VOCAB and identity['protocol_version'] == '1', 'Unsupported family or protocol')
    require(isinstance(identity['kv_profile'], str) and re.fullmatch('[a-z0-9_.-]{1,64}', identity['kv_profile']),
            'Invalid KV profile')
    if identity['trunk'] is not None:
        require(family == 'nemochonk', 'Unknown trunk')
        digest(identity['trunk'])
    if family == 'inkling2':
        require(identity['tower'] is None, 'Unexpected tower')
    else:
        digest(identity['tower'])
    for name in ('manifest_sha256', 'pack_sha256', 'upstream_commit'):
        digest(identity[name], 40 if name == 'upstream_commit' else 64)
    for name in ('mean', 'top1', 'top5', 'delta'):
        value = policy[name]
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0, 'Invalid limit')
    require(max(policy['top1'], policy['top5']) <= 1, 'Use fractional top rates')


def _validate_scores(scores, n):
    keys(scores, METRICS)
    for key, vector in scores.items():
        require(isinstance(vector, np.ndarray) and vector.shape == (n,) and vector.dtype.kind in 'biuf'
                and np.isfinite(vector).all() and (vector >= 0).all(), 'Incomplete or invalid metrics')
        if key in RATES or key == 'peak':
            require((vector <= 1).all(), 'Invalid rate')
        if key.endswith(('top1', 'top5', 'equal5', 'roundoff')):
            require(vector.dtype.kind == 'b', 'Invalid indicator')


def _validate_cohort(meta, family, full):
    keys(meta, ('categories', 'lengths', 'steps', 'clusters', 'gaps', 'row_ids'))
    n = 1024 if full else 512
    for key in ('categories', 'lengths', 'steps', 'clusters', 'row_ids'):
        require(np.shape(meta[key]) == (n,), 'Missing cohort')
    expected = dict(zip(categories(family), (128, 128, 192, 192, 192, 192)))
    cats, lengths = meta['categories'], meta['lengths']
    require(Counter(cats) == {k: v if full else v//2 for k, v in expected.items()}, 'Wrong category counts')
    require(Counter(lengths[cats == LONG]) == dict.fromkeys(LENGTHS[:4 if full else 2], 48),
            'Missing context length')
    require(np.array_equal(meta['steps'], np.arange(n)%8) and np.all(np.diff(meta['row_ids']) > 0),
            'Missing or reordered rows')
    require((meta['gaps'] is None) == (family == 'muse_glimmer'), 'Wrong routing evidence')
    return n


def _cohorts(meta, scores, full, errors):
    cats = meta['categories']
    lengths = meta['lengths']
    flags = m.regimes(scores['entropy'], cats, meta['gaps'])
    groups = {'overall': np.ones(len(cats), bool), 'prefill': meta['steps'] == 0, 'decode': meta['steps'] > 0}
    coverage = {}
    for cat in np.unique(cats):
        groups[str(cat)] = cats == cat
        for name, mask in flags.items():
            key = f'{cat}.{name}'
            if mask is None:
                coverage[key] = None
                continue
            subset = mask & (cats == cat)
            groups[key] = subset
            count = int(subset.sum())
            clusters = len(set(meta['clusters'][subset]))
            coverage[key] = dict(rows=count, clusters=clusters)
            if full and (count < 8 or clusters < 3):
                errors.append('coverage:'+key)
    for length in np.unique(lengths[cats == LONG]):
        groups[f'length.{length}'] = (cats == LONG) & (lengths == length)
    return groups, coverage, flags['syntax']


def _describe(scores, mask, meta):
    result = {name: m.summary(scores[name][mask]) for name in m.DIRECTIONS}
    result['clusters'] = len(set(meta['clusters'][mask]))
    for name in (*RATES, *NLL):
        result[name] = float(scores[name][mask].mean()) if mask.any() else None
    for name in m.DIRECTIONS:
        result[name]['roundoff'] = int(scores[name+'_roundoff'][mask].sum())
    return result


def _rates(scores, baseline, paired, syntax, policy, overall, errors):
    high = m.high_confidence(scores['peak'])
    for arm in ('ship', 'exact'):
        for rate in ('top1', 'top5'):
            key = arm+'_'+rate
            delta = scores[key].astype(float)-baseline[key]
            ci = interval(paired.means([delta], np.ones(len(high), bool))[0])
            overall[key+'_change'] = ci
            if overall[key] < policy[rate] or ci[0] < -.01:
                errors.append(arm+':'+rate)
        key = arm+'_top1'
        flips = ~scores[key]
        new = flips & baseline[key]
        if (new & high & syntax).any():
            errors.append(arm+':syntax_flip')
        growth = baseline[key].astype(float)-scores[key]
        rates, changes = paired.means([flips, growth], high)
        n, count = int(high.sum()), int(flips[high].sum())
        overall[arm+'_flips'] = dict(denominator=n, numerator=count, rate=count/n if n else None,
                                     valid_draws=len(rates), interval=interval(rates) if n else None,
                                     change=interval(changes) if n else None)
        if n and (growth[high].mean() > .005 or interval(changes)[1] > .005):
            errors.append(arm+':flip_growth')


def _paired_checks(scores, baseline, groups, paired, policy, errors):
    changes = [scores[k]-baseline[k] for k in UPSTREAM]
    result = {k: {} for k in UPSTREAM}
    for name, mask in groups.items():
        if not mask.any():
            continue
        draws = paired.means(changes, mask)
        for key, values in zip(UPSTREAM, draws):
            ci = interval(values)
            overall = name == 'overall'
            result[key]['mean' if overall else name] = ci
            if ci[1] > policy['delta']*(1 if overall else 2):
                errors.append(key+(':paired_mean' if overall else ':'+name))
    for key in UPSTREAM:
        tails = paired.tails(scores[key], baseline[key], scores['peak'])
        result[key].update(tails)
        for stat, factor in [('p99', 10), ('cvar99', 10), ('fork', 3)]:
            if tails[stat][1] > factor*policy['delta']:
                errors.append(key+':'+stat)
    return result


def evaluate(scores, baseline, meta, policy, identity, scope, evidence, *, draws=m.DRAWS):
    validate_policy(policy, identity)
    require(scope in ('full', 'smoke_only'), 'Expected full rows or a smoke cohort')
    full = scope == 'full'
    keys(evidence, ('producer', 'faults', 'exclusion', 'behavior'))
    require(evidence == dict(producer='upstream', faults=True, exclusion='verified', behavior=24 if full else 4)
            and evidence['faults'] is True, 'Incomplete independent evidence')
    n = _validate_cohort(meta, identity['family'], full)
    for data in (scores, baseline):
        _validate_scores(data, n)
    require(all(np.array_equal(scores[k], baseline[k]) for k in ('entropy', 'peak', '3p_nll')),
            'Control used a different reference')
    errors = []
    groups, coverage, syntax = _cohorts(meta, scores, full, errors)
    strata = [(cat, length if cat == LONG else 0) for cat, length in zip(meta['categories'], meta['lengths'])]
    paired = Paired(meta['clusters'], strata, draws)
    summaries = {k: _describe(scores, mask, meta) for k, mask in groups.items()}
    overall = summaries['overall']
    fork = m.forks(scores['peak'])
    for arm in ('ship', 'exact'):
        key = '3p_'+arm
        overall[arm+'_nll_change'] = float((scores[arm+'_nll']-scores['3p_nll']).mean())
        overall[key]['fork_mean'] = float(scores[key][fork].mean())
        if overall[key]['mean'] > policy['mean']:
            errors.append(key+':mean')
        if overall[key]['fork_mean'] > 3*policy['mean']:
            errors.append(key+':fork_mean')
        for name in categories(identity['family']):
            if summaries[name][key]['mean'] > 2*policy['mean']:
                errors.append(key+':slice:'+name)
    _rates(scores, baseline, paired, syntax, policy, overall, errors)
    intervals = _paired_checks(scores, baseline, groups, paired, policy, errors)
    return dict(scope=scope, passed=not errors, release=full and not errors, errors=errors, coverage=coverage,
                summary=summaries, intervals=intervals, draws=draws, seed=m.SEED, evidence=evidence)
