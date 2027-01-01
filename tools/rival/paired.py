#!/usr/bin/env python3
"""Compare two matched engine receipts without loading historical scoreboard arms.

Usage: python3 tools/rival/paired.py left.json right.json
Each file has a label, family, reference_sha256 and three nonempty lists:
  quality: id, cluster, nats, top1 (boolean); cluster dependent prefixes together.
  tasks: id, kind, passed (boolean).
  speed: metric, block (integer), prompt_sha256, tokens, rate (tokens per second).
Use one reference digest for the same prefix set, oracle, estimator and width.
Use a task ID that identifies the input and grading protocol. For speed, hash
all input texts in request order and record the generated token budget.
Differences use left minus right. Ratios use left divided by right.
"""
import argparse
import collections
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

if __package__:
    from . import receipts
else:
    # The offline replay also runs as an isolated script with python -I.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import receipts

DRAWS = 5000
SEED = 1729
MIN_CLUSTERS = 8
BOOTSTRAP_MIN = 64
FIELDS = {'label', 'family', 'reference_sha256', 'quality', 'tasks', 'speed'}
# Student t 97.5th percentiles, df 7..62, rounded up at eight decimals.
# Tabulation keeps offline analysis independent of numerical packages.
T975 = (
    2.36462426, 2.30600414, 2.26215717, 2.22813886, 2.20098517, 2.17881283, 2.16036866,
    2.14478669, 2.13144955, 2.11990530, 2.10981558, 2.10092205, 2.09302406, 2.08596345,
    2.07961385, 2.07387307, 2.06865762, 2.06389857, 2.05953856, 2.05552944, 2.05183052,
    2.04840715, 2.04522965, 2.04227246, 2.03951345, 2.03693335, 2.03451530, 2.03224451,
    2.03010793, 2.02809401, 2.02619247, 2.02439417, 2.02269093, 2.02107540, 2.01954098,
    2.01808171, 2.01669220, 2.01536758, 2.01410339, 2.01289560, 2.01174052, 2.01063476,
    2.00957524, 2.00855912, 2.00758378, 2.00664681, 2.00574600, 2.00487929, 2.00404479,
    2.00324072, 2.00246546, 2.00171749, 2.00099538, 2.00029783, 1.99962359, 1.99897152,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def digest(value):
    return text(value) and re.fullmatch('[0-9a-f]{64}', value)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def index(arm, section):
    rows = arm.get(section)
    require(isinstance(rows, list) and rows, f'Expected a nonempty {section} list')
    result = {}
    for row in rows:
        require(isinstance(row, dict), f'Invalid {section} record')
        if section == 'speed':
            key = row.get('metric'), row.get('block')
            require(text(key[0]) and type(key[1]) is int and key[1] >= 0, 'Invalid metric or block')
            require(digest(row.get('prompt_sha256')), 'Invalid prompt digest')
            require(type(row.get('tokens')) is int and row['tokens'] > 0, 'Invalid token budget')
            require(number(row.get('rate')) and row['rate'] > 0, 'Invalid rate')
        else:
            key = row.get('id')
            require(text(key), 'Invalid case ID')
            if section == 'quality':
                require(text(row.get('cluster')) and type(row.get('top1')) is bool, 'Invalid quality row')
                require(number(row.get('nats')) and row['nats'] >= 0, 'Invalid KLD')
            else:
                require(text(row.get('kind')) and type(row.get('passed')) is bool, 'Invalid task')
        require(key not in result, f'Duplicate {section} key')
        result[key] = row
    return result


def pairs(left, right, section, fields):
    a, b = index(left, section), index(right, section)
    require(a.keys() == b.keys(), f'Different {section} keys')
    rows = [(a[key], b[key]) for key in sorted(a)]
    for x, y in rows:
        require(all(x[k] == y[k] for k in fields), f'Unmatched {section} observations')
    return rows


def bootstrap(groups):
    # Resample a whole prompt together. Keep the per-position mean for unequal cluster sizes.
    rng = random.Random(SEED)
    samples = []
    for _ in range(DRAWS):
        draw = rng.choices(groups, k=len(groups))
        samples.append(math.fsum(x for x, _ in draw) / sum(n for _, n in draw))
    samples.sort()
    return [samples[DRAWS // 40], samples[-1 - DRAWS // 40]]


def unavailable(reason):
    return dict(ci95=None, ci95_reason=reason)


def difference(rows, field, cluster):
    groups = collections.defaultdict(list)
    for x, y in rows:
        groups[x[cluster]].append(x[field] - y[field])
    n, g = len(rows), len(groups)
    means = [statistics.fmean(pair[i][field] for pair in rows) for i in (0, 1)]
    delta = statistics.fmean(x[field] - y[field] for x, y in rows)
    result = dict(count=n, clusters=g, means=means, delta=delta)
    if g < MIN_CLUSTERS:
        return result | unavailable(f'Need at least {MIN_CLUSTERS} independent clusters')
    if g < BOOTSTRAP_MIN:
        # Cluster sandwich variance of the row mean, with g/(g-1) correction.
        # For equal cluster sizes this is exactly a t interval on the cluster means.
        residuals = [math.fsum(v)/n - delta*(len(v)/n) for v in groups.values()]
        se = math.hypot(*residuals) * math.sqrt(g/(g-1))
        margin = T975[g-MIN_CLUSTERS] * se
        bounds = [delta-margin, delta+margin]
        method = 'cluster_t'
    else:
        bounds = bootstrap([(math.fsum(v), len(v)) for v in groups.values()])
        method = 'cluster_bootstrap'
    # Unequal group sizes can separate identical means by a few rounding units.
    if bounds[1] - bounds[0] <= 4 * math.ulp(max(means)):
        return result | unavailable('No measurable variation between clusters')
    return result | dict(ci95=bounds, ci95_method=method)


def mcnemar(wins, losses):
    # Same two-sided exact test as tools/prime_eval.py, without its grading dependencies.
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def upper(k, n):
    """Clopper-Pearson upper bound with one quarter of the 5% error budget."""
    if k == n:
        return 1.0
    lo, hi = k/n, 1.0
    log_coeff = math.lgamma(n+1) - math.lgamma(k+1) - math.lgamma(n-k+1)
    # At p >= k/n the mass decreases toward zero successes. Sum in that direction.
    for _ in range(54):
        p = (lo+hi)/2
        if not lo < p < hi:
            break
        term = math.exp(log_coeff + k*math.log(p) + (n-k)*math.log1p(-p))
        cdf = term
        for j in range(k, 0, -1):
            term *= (j/(n-j+1)) * ((1-p)/p)
            cdf += term
            if term == 0 or cdf > .05/4:
                break
        if cdf > .05/4:
            lo = p
        else:
            hi = p
    return hi


def accuracy(rows):
    n = len(rows)
    wins = sum(x['passed'] and not y['passed'] for x, y in rows)
    losses = sum(y['passed'] and not x['passed'] for x, y in rows)
    means = [statistics.fmean(pair[i]['passed'] for pair in rows) for i in (0, 1)]
    result = dict(count=n, clusters=n, means=means, delta=(wins-losses)/n,
                  left_only=wins, right_only=losses, mcnemar_p=mcnemar(wins, losses))
    if n < MIN_CLUSTERS:
        return result | unavailable(f'Need at least {MIN_CLUSTERS} matched tasks')
    if not wins + losses:
        return result | unavailable('No task disagreements')
    # The paired difference is P(left only) - P(right only). A union bound on the
    # four binomial tails needs no independence between those two outcomes.
    low = 1 - upper(n-wins, n) - upper(losses, n)
    high = upper(wins, n) - (1 - upper(n-losses, n))
    return result | dict(ci95=[low, high], ci95_method='bonferroni_clopper_pearson')


def speed(rows):
    groups = collections.defaultdict(list)
    for x, y in rows:
        ratio = x['rate'] / y['rate']
        require(math.isfinite(ratio) and ratio > 0, 'Unrepresentable rate ratio')
        groups[x['metric']].append(ratio)
    return {k: dict(pairs=len(v), paired_ratio=math.exp(statistics.median(map(math.log, v))),
                    left_faster=sum(r > 1 for r in v), min_ratio=min(v), max_ratio=max(v))
            for k, v in groups.items()}


def compare(left, right):
    require(isinstance(left, dict) and isinstance(right, dict), 'Expected two receipt objects')
    require(set(left) == set(right) == FIELDS, 'Unexpected or missing receipt fields')
    labels = [x.get('label') for x in (left, right)]
    require(all(map(text, labels)) and labels[0] != labels[1], 'Expected distinct arm labels')
    require(text(left.get('family')) and left['family'] == right.get('family'), 'Different model families')
    ref = left.get('reference_sha256')
    require(digest(ref) and ref == right.get('reference_sha256'), 'Different references')
    trials = pairs(left, right, 'speed', ('prompt_sha256', 'tokens'))
    scores = pairs(left, right, 'quality', ('cluster',))
    tasks = pairs(left, right, 'tasks', ('kind',))
    quality = difference(scores, 'nats', 'cluster')
    quality['top1'] = [statistics.fmean(pair[i]['top1'] for pair in scores) for i in (0, 1)]
    total = accuracy(tasks)
    kinds = sorted({x['kind'] for x, _ in tasks})
    by_kind = {k: accuracy([r for r in tasks if r[0]['kind'] == k]) for k in kinds}
    # Lower KLD and higher accuracy favor the same arm. Require both signs to be resolved.
    a, d = total['delta'], quality['delta']
    resolved = all(r['ci95'] and not r['ci95'][0] <= 0 <= r['ci95'][1] for r in (total, quality))
    agree = (a > 0) != (d > 0) if a and d and resolved and total['mcnemar_p'] <= .05 else None
    return dict(labels=labels, family=left['family'], reference_sha256=ref, speed=speed(trials),
                quality=quality, accuracy=total, by_kind=by_kind, same_direction=agree)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(receipts.read(args.left), receipts.read(args.right))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, TypeError, OSError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
