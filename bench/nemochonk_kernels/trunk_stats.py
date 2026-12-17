#!/usr/bin/env python3
"""Summarize complete cold ABBA runs. Never extrapolate from partial shards."""
import argparse
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Timing:
    native: float
    packed: float
    percent: float
    wins: int
    rows: int


def original_gate(n, k):
    """Whole-row rule from the earlier 2048/6144-wide BF16 study."""
    if n <= 0 or k < 2048 or k % 256 or not k % 4096:
        return False
    size = n*k*2
    return size >= 128 << 20 or (k > 2048 and k % 2048 == 0 and size >= 24 << 20)


@dataclass(frozen=True)
class Matrix:
    name: str
    n: int
    k: int
    raw: int
    packed: int
    fallback: int

    def validate(self):
        groups, tail = divmod(self.raw,6144)
        if self.raw != self.n*self.k*2 or tail or not 0 <= self.fallback <= groups:
            raise ValueError(f'bad dimensions or fallback count: {self.name}')
        # The table, escape length, final vector pad and group offsets are
        # not payload bytes. Even a one-bit code costs 192 B per group.
        payload = self.packed - (4096+4+16+144*groups)
        minimum = self.fallback*6144 + (groups-self.fallback)*3264
        if payload%16 or not minimum <= payload <= self.raw:
            raise ValueError(f'invalid packed size: {self.name}')

    def large(self):
        return self.k == 3072 and self.raw >= 24 << 20

    def candidate(self, timings):
        # This is a model-specific experiment, separate from original_gate.
        return (self.large() and self.raw > self.packed and len(timings) == 4
                and all(t.wins >= 7 and t.percent > 0 for t in timings))


def fields(words):
    result = dict(word.split('=', 1) for word in words)
    if len(result) != len(words):
        raise ValueError('duplicate fields')
    return result


def pairs(lines):
    samples = defaultdict(list)
    checked = {}
    for line in lines:
        if not line.startswith(('parity layers.', 'sample layers.')):
            continue
        kind, name, *args = line.split()
        if kind == 'parity':
            info = fields(args)
            if name in checked or int(info['ulp']) or int(info['rows']) <= 0:
                raise ValueError(f'invalid parity: {name}')
            checked[name] = int(info['rows'])
            continue
        row = samples[name]
        i = len(row)
        if name not in checked or int(args[0]) != i//2 or args[1] != 'ABBA'[i % 4]:
            raise ValueError(f'invalid arm order: {name}')
        data = fields(args[2:])
        for key in ('ms','MHz','W'):
            if not isfinite(float(data[key])) or float(data[key]) <= 0:
                raise ValueError(f'invalid {key}: {name}')
        row.append(float(data['ms']))
    if not samples or checked.keys() != samples.keys():
        raise ValueError('missing samples')
    result = {}
    for name, row in samples.items():
        if len(row) != 16:
            raise ValueError(f'incomplete ABBA: {name}')
        a = [row[i] for i in range(16) if i % 4 in (0, 3)]
        b = [row[i] for i in range(16) if i % 4 in (1, 2)]
        deltas = [100*(1-y/x) for x,y in zip(a,b)]
        result[name] = Timing(median(a),median(b),median(deltas),sum(d>0 for d in deltas),checked[name])
    return result


def inventory(matrices, shards):
    if sorted(shards) != [(1,153),(2,144),(3,123)]:
        raise ValueError('missing or duplicate shard completion records')
    # Sorted name, output count and input count from snapshot 9cd610c3.
    keys = sorted(f'{m.name} {m.n} {m.k}' for m in matrices)
    digest = hashlib.sha256('\n'.join(keys).encode()).hexdigest()
    if digest != '747853e0c0e6042e9f5669d79776aac5ef0a0e82828c4c8d2d53737f436f5c2f':
        raise ValueError('unexpected matrix identity or shape')


def summarize(lines, all_widths=False):
    results = pairs(lines)
    matrices = {}
    shards = []
    for line in lines:
        if line.startswith('complete shard='):
            done = fields(line.split()[1:])
            shards.append((int(done['shard']), int(done['matrices'])))
        if not line.startswith('matrix layers.'):
            continue
        _, name, *args = line.split()
        m = Matrix(name, **{k:int(v) for k,v in fields(args).items()})
        m.validate()
        if name in matrices:
            raise ValueError(f'bad matrix: {name}')
        matrices[name] = m
    inventory(matrices.values(), shards)
    if (Counter(m.k for m in matrices.values()) != {3072:264,1536:32,768:28,4:96}
            or sum(m.raw for m in matrices.values()) != 4307877888):
        raise ValueError('expected all 420 unscaled trunk matrices')
    totals = Counter()
    by_shape = defaultdict(list)
    for m in matrices.values():
        times = []
        for r in range(1, 5 if (m.large() or (all_widths and m.k==3072)) else 2):
            name = f'{m.name}/{r}'
            if name not in results or results[name].rows != m.n*r:
                raise ValueError(f'incomplete output check: {name}')
            t = results.pop(name)
            times.append(t)
            by_shape[m.n,m.k,r].append(t)
        accept = m.candidate(times)
        expanded = (len(times)==4 and m.raw > m.packed and all(t.wins>=7 and t.percent>0 for t in times))
        totals.update(raw=m.raw, packed=m.packed, original=int(original_gate(m.n,m.k)),
                      expanded=int(expanded), expanded_saved=(m.raw-m.packed) if expanded else 0,
                      wins=int(times[0].percent>0), candidates=int(accept),
                      saved=(m.raw-m.packed) if accept else 0, rows=m.n,
                      ar_ms=times[0].native, gated_ms=times[0].packed if accept else times[0].native)
    if results:
        raise ValueError('unexpected benchmark cases')
    for (n,k,r), items in sorted(by_shape.items()):
        print(f'{n}x{k} R={r} count={len(items)} native_ms={median(t.native for t in items):.6f} '
              f'packed_ms={median(t.packed for t in items):.6f} paired_pct={median(t.percent for t in items):.3f}')
    print(dict(totals))
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs',nargs='+',type=Path)
    parser.add_argument('--all-widths',action='store_true')
    args = parser.parse_args()
    summarize([line for p in args.logs for line in p.read_text().splitlines()],args.all_widths)
