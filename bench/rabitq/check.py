"""Summarize the paired decode rows of the resident GPU driver."""
import argparse
import math
from pathlib import Path
import statistics as stats


def summary(lines, preset):
    if any('differs from dense decode' in line for line in lines):
        raise ValueError('unequal token sequences')
    rows = [dict(word.split('=', 1) for word in line.split()) for line in lines
            if line.startswith(f'preset={preset} ')]
    if len(rows) < 10 or len(rows) % 2:
        raise ValueError('at least five complete pairs required')
    before, after = rows[::2], rows[1::2]
    for i, (a, b) in enumerate(zip(before, after), 1):
        if (a['arm'], b['arm'], a['pair'], b['pair']) != ('v1', 'v2', str(i), str(i)):
            raise ValueError('invalid arm order')
        if a['tokens'] != b['tokens'] or int(a['tokens']) < 1:
            raise ValueError('unequal lengths')
        if any(r.get('calls') != r['tokens'] for r in (a, b)):
            raise ValueError('incomplete screen coverage')
        if any(int(b.get(k, -1)) != 0 for k in ('bad', 'uncertified')):
            raise ValueError('timed arm includes dense fallback')
        if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0
               for r in (a, b) for k in ('seconds', 'W', 'MHz')):
            raise ValueError('invalid timing or telemetry')
    gain = [float(a['seconds']) / float(b['seconds']) - 1 for a, b in zip(before, after)]
    for group in (before, after):
        rate = stats.median(int(r['tokens']) / float(r['seconds']) for r in group)
        metrics = ' '.join(f'{key}={stats.median(float(r[key]) for r in group):g}'
                           for key in ('W', 'MHz', 's0', 's2'))
        print(f"{preset} {group[0]['arm']} median={rate:.3f} {metrics}")
    print(f'{preset} pairs={len(gain)} wins={sum(x > 0 for x in gain)} paired={stats.median(gain):+.3%}')
    return stats.median(gain)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    lines = args.log.read_text().splitlines()
    sampled = summary(lines, 'sampled')
    summary(lines, 'greedy')
    raise SystemExit(int(sampled <= 0))
