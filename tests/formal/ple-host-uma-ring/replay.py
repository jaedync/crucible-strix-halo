#!/usr/bin/env python3
"""Replay Quint ITF traces against engine/gfx1151/uma_ring.h and engine/model/flashnext/ple_host.h."""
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


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#set' in obj:
        return list(obj['#set'])
    if '#map' in obj:
        return {k: v for k, v in obj['#map']}
    return obj


def encode_state(state, label, step):
    action = state['mbt::actionTaken']
    picks = {k: p['value'] for k, p in state['mbt::nondetPicks'].items() if p['tag'] == 'Some'}
    part_pick = int(picks['part']) if action == 'copyPart' else -1
    f_st, g_st, h_st = state['f'], state['g'], state['h']
    parts_mask = sum(1 << int(p) for p in f_st['parts'])
    ready = g_st['ready']
    fields = [
        label,
        step,
        action,
        part_pick,
        f_st['pc'],
        f_st['jobs'],
        parts_mask,
        f_st['closing'],
        f_st['duplicate'],
        g_st['pc'],
        g_st['old'],
        ready[0],
        ready[1],
        g_st['sample'],
        g_st['err'],
        g_st['result'],
        int(bool(g_st['raced'])),
        h_st['pc'],
        h_st['batch'],
        h_st['left'],
        h_st['sent'],
        h_st['out'],
        int(bool(h_st['conflict'])),
        state['pool'],
    ]
    return ' '.join(str(x) for x in fields)


def encode_traces(path):
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    settings = record['traces']
    labels = [f'random_{i}' for i in range(settings['n'])] + settings['witnesses']
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for label, line in zip(labels, stream, strict=True):
            states = json.loads(line, object_hook=unwrap)['states']
            if len(states) < 2:
                raise ValueError(f'Empty trace: {label}')
            rows.extend(encode_state(state, label, idx) for idx, state in enumerate(states))
    return '\n'.join(rows) + '\n'


def build(root, program, sanitizer='asan'):
    # -fno-access-control lets the harness inspect internal mutex, CV, and counter state without header edits.
    flags = [
        '-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-Werror',
        '-pthread', '-UNDEBUG', '-fno-access-control', '-finstrument-functions', '-rdynamic',
    ]
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    elif sanitizer == 'tsan':
        flags += ['-fsanitize=thread']
    elif sanitizer != 'none':
        raise ValueError(f'Unknown sanitizer mode: {sanitizer}')
    subprocess.run(
        [os.environ.get('CXX', 'g++'), *flags, '-I', str(root), str(HERE / 'replay_driver.cpp'), '-ldl', '-o', str(program)],
        check=True,
    )


def run(program, wire):
    with tempfile.TemporaryDirectory(prefix='ple-ring-data-', dir=program.parent) as scratch:
        return subprocess.run(
            [str(program), scratch],
            input=wire,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )


def run_live_uaf_repro(program):
    result = subprocess.run(
        [str(program), '--repro-uaf'],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    ok = result.returncode != 0 and 'heap-use-after-free' in result.stderr
    return ok, result.returncode, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=REPO / 'engine')
    parser.add_argument('--traces', type=Path, default=HERE / 'traces.itf.jsonl.gz')
    parser.add_argument('--build', type=Path, help='Keep the compiled executable in this folder.')
    parser.add_argument('--sanitizer', choices=('asan', 'tsan', 'none'), default='asan')
    parser.add_argument('--repro-uaf', action='store_true', help='Also run live ASan UAF repro for GatherPool::Run.')
    args = parser.parse_args()
    if args.engine.resolve().name != 'engine':
        parser.error('--engine must name the engine folder in a source tree.')
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='ple-ring-replay-') as folder:
        output = args.build or Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        program = output.resolve() / f'replay_driver_{args.sanitizer}'
        build(args.engine.resolve().parent, program, sanitizer=args.sanitizer)
        result = run(program, wire)
        sys.stdout.write(result.stdout)
        if result.returncode:
            sys.stderr.write(result.stderr[-5000:])
            return result.returncode
        if args.repro_uaf:
            if args.sanitizer != 'asan':
                parser.error('--repro-uaf requires --sanitizer=asan')
            ok, rc, err = run_live_uaf_repro(program)
            if not ok:
                sys.stderr.write(f'FAIL live UAF repro did not trigger ASan heap-use-after-free (rc={rc})\n{err[-2000:]}\n')
                return 1
            print('PASS live_uaf_repro: GatherPool::Run triggered AddressSanitizer heap-use-after-free', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
