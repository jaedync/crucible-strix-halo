#!/usr/bin/env python3
"""Replay the ITF corpus against the production sampling, penalty and constraint headers."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TRACES = HERE / 'traces.itf.jsonl.gz'
# The order of these lists is the wire format of replay_driver.cpp.
FAMILIES = ('plain', 'long', 'armed', 'reason', 'optional', 'calls', 'first', 'answer', 'both', 'object')
ACTIONS = ('init', 'propose', 'verify', 'emit', 'closeThought')
MODES = ('idle', 'verify', 'emit', 'done')
PHASES = ('thinking', 'output', 'call')
STATES = ('pending', 'think', 'armed', 'call')
DONE = 9  # the terminated state of a grammar in the specification


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#set' in obj:
        return sorted(obj['#set'])
    if '#tup' in obj:
        return obj['#tup']
    return obj


def listed(items):
    return [len(items), *items]


def bits(tokens):
    return sum(1 << t for t in tokens)


def encode_state(state, label, step):
    action = state['mbt::actionTaken']
    picks = {name: pick['value'] for name, pick in state['mbt::nondetPicks'].items() if pick['tag'] == 'Some'}
    if (step == 0) != (action == 'init') or (step == 0 and picks['scenario'] != state['family']):
        raise ValueError(f'{label}:{step}: unexpected action {action}')
    asked = [picks['first'], picks['second']][:picks['n']] if action == 'propose' else []
    planner = int(action == 'propose' and picks['planner'])
    want = picks['want'] if action == 'verify' else 0
    counted = int(action == 'closeThought' and picks['counted'])
    grammar, span = state['c'], state['pass']
    parser = grammar['calls'][-1] if grammar['ph'] == 'call' else grammar['g'] if grammar['ph'] == 'armed' else [0]
    fields = [label, step, ACTIONS.index(action), FAMILIES.index(state['family']), *listed(asked), planner, want]
    fields += [counted, MODES.index(span['mode']), *listed(state['said']), *listed(state['out'])]
    fields += [PHASES.index(state['cursor']['p']), state['cursor']['m']]
    fields += [bits(state['history']['prompt']), *listed(state['history']['seq'])]
    fields += [STATES.index(grammar['ph']), len(grammar['hist']), grammar['tokens'], int(parser[-1] == DONE), int(grammar['dead'])]
    fields += [bits(state['legal']), *listed(span['drafts']), *listed([bits(mask) for mask in span['masks']])]
    fields += listed(span['verified'])
    return ' '.join(map(str, fields))


def encode_traces(path=TRACES):
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    spec = record['traces']
    labels = [dict(index=i) for i in range(spec['n'])] + [dict(witness=w) for w in spec['witnesses']]
    lines = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for meta, line in zip(labels, stream, strict=True):
            trace = json.loads(line, object_hook=unwrap)
            label = meta.get('witness') or f"walk_{meta['index']}"
            expected = dict(format='ITF', source=record['spec'], check=spec['check'], seed=spec['seed'], **meta)
            if trace['#meta'] != expected or len(trace['states']) < 2:
                raise ValueError(f'{label}: unexpected trace metadata or length')
            lines += [encode_state(state, label, i) for i, state in enumerate(trace['states'])]
    return '\n'.join(lines) + '\n'


def build(root, program, sanitizer='asan', strict=True):
    # Some compilers turn the checks of the standard library on by default, and others do not.
    flags = ['-std=c++20', '-O0', '-g1', '-pthread', '-UNDEBUG', '-D_GLIBCXX_ASSERTIONS']
    flags += ['-Wall', '-Wextra', '-Werror'] if strict else ['-w']
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer', '-no-pie']
    elif sanitizer != 'none':
        raise ValueError(sanitizer)
    subprocess.run([os.environ.get('CXX', 'g++'), *flags, '-I', str(root), str(HERE / 'replay_driver.cpp'),
                    '-o', str(program)], check=True)


def run(program, wire):
    env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    env.pop('CRUCIBLE_HEAD_SCREEN', None)
    return subprocess.run([str(program)], input=wire, text=True, capture_output=True, env=env,
                          check=False, timeout=600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=TRACES)
    parser.add_argument('--sanitizer', choices=('asan', 'none'), default='asan')
    args = parser.parse_args()
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='sampling-replay-') as scratch:
        program = Path(scratch) / 'driver'
        build(REPO, program, args.sanitizer)
        result = run(program, wire)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
