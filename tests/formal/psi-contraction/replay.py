#!/usr/bin/env python3
"""Replay the committed Quint ITF traces on both CPU controllers under ASan and UBSan."""
import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARGS = {'init': (), 'advance': ('delta',), 'tick': ('signal',), 'closePage': ('pid', 'cache'),
        'release': ('requested',), 'expand': (), 'spill': (), 'complete': ('ticket', 'success'),
        'loseCheckpoint': ('page',)}


def unwrap(obj):
    return int(obj['#bigint']) if '#bigint' in obj else obj


def encode(state, label, step):
    action = state['mbt::actionTaken']
    picks = {k: p['value'] for k, p in state['mbt::nondetPicks'].items() if p['tag'] == 'Some'}
    if action not in ARGS or set(picks) != set(ARGS[action]) or (step == 0) != (action == 'init'):
        raise ValueError(f'{label}:{step} unexpected action or arguments: {action} {picks}')
    p = state['st']
    if not all(state['audit'].values()) or state['since'] != p['psiAge']:
        raise ValueError(f'{label}:{step} violated a model postcondition')
    fields = [label, step, action, *(picks[key] for key in ARGS[action]),
              len(p['pages']), *p['pages'],
              len(p['leaves']), *(leaf[key] for leaf in p['leaves'] for key in ('pid', 'id', 'age')),
              p['pending'], p['arm'], p['psiAge'], p['idleAge'], p['scanned']]
    return ' '.join(str(int(x)) if isinstance(x, bool) else str(x) for x in fields)


def encode_traces(path):
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    settings = record['traces']
    labels = [f'random_{i}' for i in range(settings['n'])] + settings['witnesses']
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for label, line in zip(labels, stream, strict=True):
            states = json.loads(line, object_hook=unwrap)['states']
            if len(states) < 2:
                raise ValueError(f'Empty run: {label}')
            rows.extend(encode(state, label, i) for i, state in enumerate(states))
    return '\n'.join(rows) + '\n'


def build(root, program, sanitize=True):
    # Read the two clocks, cause bit and scan ages without changing a production header.
    flags = ['-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-pthread', '-UNDEBUG', '-fno-access-control']
    if sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    subprocess.run([os.environ.get('CXX', 'g++'), *flags, '-I', root, '-I', root / 'engine',
                    HERE / 'conformance.cpp', '-o', program], check=True)


def run(program, wire):
    with tempfile.TemporaryDirectory(prefix='guards-', dir=program.parent) as scratch:
        return subprocess.run([program, scratch], input=wire, text=True, capture_output=True,
                              timeout=180, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=REPO / 'engine')
    parser.add_argument('--traces', type=Path, default=HERE / 'traces.itf.jsonl.gz')
    parser.add_argument('--build', type=Path, help='Keep the executable in this folder.')
    parser.add_argument('--no-sanitize', action='store_true')
    args = parser.parse_args()
    if args.engine.resolve().name != 'engine':
        parser.error('--engine must name the engine folder in a source tree.')
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='psi-replay-') as folder:
        output = args.build or Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        program = output.resolve() / 'conformance'
        build(args.engine.resolve().parent, program, sanitize=not args.no_sanitize)
        result = run(program, wire)
    sys.stdout.write(result.stdout)
    if result.returncode:
        sys.stderr.write(result.stderr[-5000:])
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
