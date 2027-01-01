#!/usr/bin/env python3
"""Replay the model's ITF traces on the real BatchSession and BatchDiskTier of engine/serve."""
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
FLAGS = ('held', 'due', 'tail', 'ckpt', 'fcopy', 'grid', 'core', 'live', 'bulk', 'twin', 'tried', 'cold', 'endRes')


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#map' in obj:
        return dict(obj['#map'])
    if '#set' in obj:
        return sorted(obj['#set'])
    return obj


def words(fields):
    return ' '.join(str(int(x)) if isinstance(x, bool) else '-' if x == '' else str(x) for x in fields)


def slot_fields(slot):
    for rows in (slot['rows'], slot['res']):
        yield from (rows['k'], rows['n'])
    request = slot['req']
    yield from (request[key] for key in ('on', 'kind', 'cursor', 'cached', 'count', *FLAGS, 'endOut'))
    yield slot['did']['gave']
    for index in range(3):
        yield from (slot['pts'][index][key] for key in ('n', 'k', 'kind', 'mine', 'cold', 'out'))


def session_start(state):
    return [state['mode']]


def session_step(state):
    world, command = state['world'], state['last']['c']
    fields = [command['op'], command['slot'], command['kind'], command['arg'], state['last']['out'], state['last']['n'],
              world['poisoned'], world['tails'], 'A' in world['fronts'], 'T' in world['fronts'], world['recent']]
    for slot in range(2):
        fields.extend(slot_fields(world['slots'][slot]))
    return fields


def stage_start(state):
    return [state['kind'], *state['disk']['files']]


def stage_step(state):
    command, status, disk = state['last']['c'], state['last']['s'], state['disk']
    fields = [command['op'], command['n'], command['arg'], status['state'], status['tokens'], status['reason'],
              state['last']['admits']]
    for rows in (32, 48):
        fields.extend((rows in disk['files'], disk['jobs'][rows], disk['reads'][rows]))
    return fields


# The check record, the driver and the line of a start state and of a step.
PARTS = {
    'session': ('walks.fv.json', 'replay_driver.cpp', session_start, session_step),
    'stage': ('stage.fv.json', 'stage_driver.cpp', stage_start, stage_step),
}


def encode_traces(part):
    record, _, start, step = PARTS[part]
    spec = json.loads((HERE / record).read_text(encoding='utf-8'))['traces']
    labels = [f'walk_{i}' for i in range(spec['n'])] + list(spec['witnesses'])
    lines = []
    with gzip.open(HERE / spec['out'], 'rt', encoding='utf-8') as stream:
        for label, line in zip(labels, stream, strict=True):
            states = json.loads(line, object_hook=unwrap)['states']
            lines.append(words(['TRACE', label, *start(states[0])]))
            for index, state in enumerate(states[1:], 1):
                picks = state['mbt::nondetPicks']['c']
                if picks['tag'] != 'Some' or picks['value'] != state['last']['c']:
                    raise ValueError(f'{label}:{index}: the trace and its command differ')
                lines.append(words([index, *step(state)]))
    return '\n'.join(lines) + '\n'


def build(part, root, program, sanitizer='asan'):
    flags = ['-std=c++20', '-O0', '-g1', '-UNDEBUG', '-pthread']
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    subprocess.run([os.environ.get('CXX', 'g++'), *flags, '-I', str(root), str(HERE / PARTS[part][1]),
                    str(root / 'engine/runtime/addon_pipeline.cc'), '-o', str(program)], check=True)


def run(program, wire):
    # The model describes the default numerics, whatever the caller's environment sets.
    env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1', CRUCIBLE_EXACT='0')
    return subprocess.run([str(program)], input=wire, text=True, capture_output=True, env=env, check=False, timeout=600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=tuple(PARTS), action='append')
    parser.add_argument('--sanitizer', choices=('asan', 'none'), default='asan')
    args = parser.parse_args()
    failed = 0
    for part in args.part or PARTS:
        wire = encode_traces(part)
        with tempfile.TemporaryDirectory(prefix=f'batch-session-{part}-') as scratch:
            program = Path(scratch) / 'driver'
            build(part, REPO, program, args.sanitizer)
            result = run(program, wire)
        sys.stdout.write(f'{part}: {result.stdout}')
        sys.stderr.write(result.stderr)
        failed |= result.returncode
    return failed


if __name__ == '__main__':
    sys.exit(main())
