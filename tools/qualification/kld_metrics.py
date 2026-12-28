# SPDX-License-Identifier: Apache-2.0
"""Full-head, unit-temperature arithmetic. Only the upstream arm defines cohorts."""
import math
from itertools import permutations

import numpy as np

SEED = 20261227
DRAWS = 10_000
BLOCK = 8
ARMS = ('3p', 'ship', 'exact')
DIRECTIONS = tuple(f'{a}_{b}' for a, b in permutations(ARMS, 2))
ROUND_OFF = 1e-10


def log_softmax(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError('Expected finite logits')
    centered = x - x.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def nonnegative(value):
    if not np.isfinite(value).all() or np.any(value < -ROUND_OFF):
        raise ValueError('Invalid KL divergence')
    return np.maximum(value, 0.)


def kl(log_p, log_q):
    if log_p.shape != log_q.shape:
        raise ValueError('Vocabulary mismatch')
    return nonnegative(np.sum(np.exp(log_p) * (log_p - log_q), axis=-1))


def top(values, k):
    # Partition on the cutoff, not the IDs: include the lowest IDs at a boundary tie.
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not 0 < k <= x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Invalid rank inputs')
    cutoffs = np.partition(x, -k, axis=1)[:, -k]
    result = []
    for row, cutoff in zip(x, cutoffs):
        above = np.flatnonzero(row > cutoff)
        tied = np.flatnonzero(row == cutoff)[:k-len(above)]
        result.append(np.r_[above[np.argsort(-row[above], kind='stable')], tied])
    return np.asarray(result)


def score(reference, ship, exact, labels):
    labels = np.asarray(labels)
    n, v = reference.shape
    if (not n or ship.shape != exact.shape or ship.shape != reference.shape or labels.shape != (n,)
            or labels.dtype.kind not in 'iu' or np.any(labels < 0) or np.any(labels >= v)):
        raise ValueError('Unaligned logits or labels')
    parts = []
    for start in range(0, n, BLOCK):
        window = slice(start, start+BLOCK)
        arms = dict(zip(ARMS, (x[window] for x in (reference, ship, exact))))
        parts.append(_scores(arms, labels[window]))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def _scores(arms, labels):
    logs = {key: log_softmax(x) for key, x in arms.items()}
    ranks = {key: top(x, 5) for key, x in arms.items()}
    ref = logs['3p']
    result = dict(entropy=-np.sum(np.exp(ref)*ref, axis=1), peak=np.exp(ref.max(axis=1)))
    for arm, x in logs.items():
        result[arm+'_nll'] = -x[np.arange(len(labels)), labels]
    for a, b in permutations(ARMS, 2):
        value = np.sum(np.exp(logs[a]) * (logs[a]-logs[b]), axis=1)
        result[f'{a}_{b}'] = nonnegative(value)
        result[f'{a}_{b}_roundoff'] = value < 0
    for arm in ('ship', 'exact'):
        common = (ranks['3p'][:, :, None] == ranks[arm][:, None, :]).any(axis=2)
        result[arm+'_top1'] = ranks[arm][:, 0] == ranks['3p'][:, 0]
        result[arm+'_top5'] = common[:, 0]
        result[arm+'_overlap'] = common.mean(axis=1)
        result[arm+'_equal5'] = common.all(axis=1)
    return result


def grouped(p, q, ids):
    """Common-support lower bound, exact conditional gap and range-based gap bound."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    ids = np.asarray(list(ids))
    if (p.ndim != 1 or p.shape != q.shape or ids.dtype.kind not in 'iu' or ids.ndim != 1
            or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= p.size)):
        raise ValueError('Invalid common support')
    a, b = log_softmax(p), log_softmax(q)
    tail = np.ones(p.size, bool)
    tail[ids] = False
    if not tail.any():
        return kl(a, b), 0., 0.
    # Separate log-sum-exp avoids subtracting two probabilities rounded to one.
    lp, lq = (np.logaddexp.reduce(x[tail]) for x in (a, b))
    bucket = kl(np.r_[a[ids], lp], np.r_[b[ids], lq])
    r, s = log_softmax(p[tail]), log_softmax(q[tail])
    h = -np.sum(np.exp(r)*r)
    return bucket, np.exp(lp)*kl(r, s), np.exp(lp)*max(0., np.ptp(q[tail])+math.log(r.size)-h)


def compact_grouped(native, candidate):
    """Bound KL using only IDs for which *both* files give probabilities."""
    ids, left, right = np.intersect1d(native['ids'], candidate['ids'], return_indices=True)

    def collapse(record, common):
        mass = float(record['tail_mass'])
        logp = record['logp']
        if not 0 < mass <= 1 or abs(np.exp(logp).sum()+mass-1) > ROUND_OFF:
            raise ValueError('Indeterminate compact tail')
        mask = np.ones(len(logp), bool)
        mask[common] = False
        tail = mass + math.fsum(np.exp(logp[mask]))
        return np.r_[logp[common], math.log(tail)]

    p, q = collapse(native, left), collapse(candidate, right)
    # Removing a shared normalizer only translates the logit differences.
    # The largest absolute logit change is at least half their observed range.
    # The tail log ratio lies between the smallest and largest omitted
    # log ratios. It can expose a shift that is constant across the head.
    shift = p-q
    drift = max(np.ptp(shift), np.max(np.abs(shift)))/2
    return dict(scope='compact_audit', common=len(ids), lower_bound=float(kl(p, q)),
                reverse_lower_bound=float(kl(q, p)), min_max_error=float(drift))


def route_gap(visits, k):
    """The caller supplies biased ranking scores for routed experts only."""
    scores = np.asarray(visits, float)
    ranks = top(scores, k+1)
    left, right = ranks[:, k-1], ranks[:, k]
    indices = np.arange(len(scores))
    gap = (scores[indices, left]-scores[indices, right])/np.maximum(1e-12, np.abs(scores).max(axis=1))
    i = int(np.argmin(gap))
    return float(gap[i]), i, int(left[i]), int(right[i])


def regimes(entropy, categories, gaps):
    h, group = np.asarray(entropy), np.asarray(categories)
    if h.ndim != 1 or group.shape != h.shape or not np.isfinite(h).all() or np.any(h < 0):
        raise ValueError('Invalid reference entropy')
    flags = dict(syntax=h < .1, fork=h > 1.5, router=None)
    if gaps is not None:
        gaps = np.asarray(gaps, float)
        if gaps.shape != h.shape or not np.isfinite(gaps).all() or np.any((gaps < 0) | (gaps > 2)):
            raise ValueError('Invalid router gaps')
        flags['router'] = np.zeros(len(h), bool)
        for name in np.unique(group):
            indices = np.flatnonzero(group == name)
            flags['router'][indices[forks(gaps[indices])]] = True
    return flags


def forks(peak):
    return np.argsort(peak, kind='stable')[:math.ceil(len(peak)/10)]


def high_confidence(peak):
    return np.asarray(peak) > .9


def mean(x):
    # Preserve the exact constant when an entire cohort lies on a policy limit.
    return float(x[0]) if np.all(x == x[0]) else math.fsum(x)/len(x)


def summary(values):
    x = np.sort(np.asarray(values, float))
    if not len(x):
        return dict(count=0, mean=None)
    median, p95, p99, p999 = np.quantile(x, [.5, .95, .99, .999])
    tail = np.clip(len(x)/100 - np.arange(math.ceil(len(x)/100)), 0, 1)
    return dict(count=len(x), mean=mean(x), median=float(median), p95=float(p95),
                p99=float(p99), p999=float(p999), maximum=float(x[-1]),
                cvar99=float(np.average(x[::-1][:len(tail)], weights=tail)))


def bootstrap(clusters, strata, draws=DRAWS):
    """Integer row multiplicities. Reuse these for all arms and both builds."""
    if type(draws) is not int or draws < 1:
        raise ValueError('Use a positive integer for bootstrap draws')
    if not len(clusters) or len(clusters) != len(strata):
        raise ValueError('Missing source groups')
    rng = np.random.Generator(np.random.PCG64(SEED))
    owners, groups = {}, {}
    for i, (cluster, stratum) in enumerate(zip(clusters, strata)):
        if owners.setdefault(cluster, stratum) != stratum:
            raise ValueError('Cluster spans multiple strata')
        groups.setdefault(stratum, {}).setdefault(cluster, []).append(i)
    weights = np.empty((draws, len(clusters)), dtype=np.int32)
    for group in groups.values():
        counts = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=draws)
        for j, positions in enumerate(group.values()):
            weights[:, positions] = counts[:, j, None]
    return weights
