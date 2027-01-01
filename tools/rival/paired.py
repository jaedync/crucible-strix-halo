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
from pathlib import Path

DRAWS = 5000
SEED = 1729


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


def difference(rows, field, cluster):
    groups = collections.defaultdict(list)
    for x, y in rows:
        groups[x[cluster]].append(x[field] - y[field])
    means = [statistics.fmean(pair[i][field] for pair in rows) for i in (0, 1)]
    bounds = bootstrap([(math.fsum(v), len(v)) for v in groups.values()])
    return dict(count=len(rows), clusters=len(groups), means=means, delta=means[0]-means[1], ci95=bounds)


def accuracy(rows):
    return dict(**difference(rows, 'passed', 'id'),
                left_only=sum(x['passed'] and not y['passed'] for x, y in rows),
                right_only=sum(y['passed'] and not x['passed'] for x, y in rows))


def speed(rows):
    groups = collections.defaultdict(list)
    for x, y in rows:
        ratio = x['rate'] / y['rate']
        require(math.isfinite(ratio) and ratio > 0, 'Unrepresentable rate ratio')
        groups[x['metric']].append(ratio)
    return {k: dict(pairs=len(v), paired_ratio=statistics.median(v), left_faster=sum(r > 1 for r in v))
            for k, v in groups.items()}


def compare(left, right):
    require(isinstance(left, dict) and isinstance(right, dict), 'Expected two receipt objects')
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
    # Lower KLD and higher accuracy favor the same arm. Two equal scores have no direction.
    a, d = total['delta'], quality['delta']
    agree = (a > 0) != (d > 0) if a and d else None
    return dict(labels=labels, family=left['family'], reference_sha256=ref, speed=speed(trials),
                quality=quality, accuracy=total, by_kind=by_kind, same_direction=agree)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(json.loads(args.left.read_bytes()), json.loads(args.right.read_bytes()))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
