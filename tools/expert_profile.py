#!/usr/bin/env python3
"""Build a scheduler profile from synthetic NemoChonk CRTD v1 prefill traces.

    python3 tools/expert_profile.py calibration.crtd > CHECKPOINT/expert_locality.tsv

Use traces from the same checkpoint. Only batch serve with CRUCIBLE_EXACT=1 reads this file.
The table changes queue order, not model weights or routing. Keep calibration separate from evaluation.
"""
import argparse
from collections import Counter, defaultdict

from route_bias_fit import read_route_dump

MAX_ROUTES = 32
MAX_BYTES = 16 << 20


def profile(dumps):
    counts = defaultdict(Counter)
    for path in dumps:
        for record in read_route_dump(path):
            if record.prefill:
                for row, experts in zip(record.rows, record.expert_ids, strict=True):
                    if row.token_id >= 0:
                        counts[row.token_id].update((record.moe_layer, expert) for expert in experts)
    if not counts:
        raise ValueError('Supply a trace with prefill rows.')
    # Keep the most observed tokens if the profile exceeds the scheduler read limit.
    size = 0
    for token in sorted(counts, key=lambda t: (-counts[t].total(), t)):
        routes = counts[token]
        peak = max(routes.values())
        lines = []
        for layer, expert in sorted(routes, key=lambda r: (-routes[r], r))[:MAX_ROUTES]:
            weight = max(1, round(255 * routes[layer, expert] / peak))
            lines.append(f'{token}\t{layer}\t{expert}\t{weight}\n')
        block = ''.join(lines)
        size += len(block)
        if size > MAX_BYTES:
            break
        yield block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dumps', nargs='+')
    args = parser.parse_args()
    try:
        for block in profile(args.dumps):
            print(block, end='')
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
