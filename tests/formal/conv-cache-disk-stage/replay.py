#!/usr/bin/env python3
"""Replay the at-sync ITF corpus against unmodified batch_conversation_cache.h and batch_state_disk.h."""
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


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#map' in obj:
        return dict(obj['#map'])
    if '#set' in obj:
        return sorted(obj['#set'])
    return obj


def esc(text):
    return '-' if not text else text


def encode_state(state, label, step, family, previous):
    picks = state['mbt::nondetPicks']
    action = state['mbt::actionTaken']
    if step == 0:
        event = dict(op='begin', k=0, a=0, b=0)
        if action != 'init' or picks['scenario'] != dict(tag='Some', value=family):
            raise ValueError(f'{label}: invalid initialization')
    else:
        if action != 'step' or picks['req']['tag'] != 'Some' or state['prior'] != previous:
            raise ValueError(f'{label}:{step}: invalid transition or prior state')
        event = picks['req']['value']
    if state['family'] != family or state['event'] != event:
        raise ValueError(f'{label}:{step}: inconsistent input')
    result = state['result']
    w = result['w']
    compat = w['compat']
    fields = [
        label, step, family, event['op'], event['k'], event['a'], event['b'],
        esc(result['status']), result['valOut'],
        w['avail'], w['ledgerNet'], w['evictions'], w['supersededEvictions'], w['spilledCount'],
        esc(w['lastRefusal']), esc(w['lastStageState']), esc(w['lastStageReason']),
        esc(w['lastWaitCause']), esc(w['lastReadRoom']),
        w['lastDirectRoom'], w['lastFoundKey'], w['directSaveCalls'], esc(w['directLastResult']),
        len(w['entries']),
    ]
    for e in w['entries']:
        fields.extend([
            e['key'], e['bytes'], int(e['shared']), int(e['promptOnly']), int(e['speculative']),
            int(e['confirmed']), int(e['proven']), int(e['superseded']), int(e['stale']), int(e['haveCarry']),
        ])
    fields.append(len(w['writerQueue']))
    for q in w['writerQueue']:
        fields.extend([q['key'], q['bytes']])
    fields.append(len(w['stagedReads']))
    for r in w['stagedReads']:
        fields.extend([r['key'], r['bytes'], int(r['allocated']), int(r['ready'])])
    on_disk = sorted(w['onDisk'])
    fields.append(len(on_disk))
    fields.extend(on_disk)
    fields.append(len(w['takenTags']))
    for t in w['takenTags']:
        fields.extend([t['key'], t['tag']])
    frontiers = compat['frontiers']
    fields.extend([
        int(compat['ok']), esc(compat['word']), int(compat['fits']), esc(compat['waitCause']), len(frontiers),
    ])
    for i, pos in enumerate(frontiers):
        fields.extend([pos, int(compat['frontierShared'][i]), int(compat['frontierSpec'][i])])
    return ' '.join(str(x) for x in fields)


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
            states = trace['states']
            if trace['#meta'] != expected or len(states) < 2:
                raise ValueError(f'{label}: unexpected trace metadata or length')
            previous = None
            for i, state in enumerate(states):
                lines.append(encode_state(state, label, i, states[0]['family'], previous))
                previous = state['result']['w']
    return '\n'.join(lines) + '\n'


def build(root, program, sanitizer='asan'):
    flags = ['-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-Wno-missing-field-initializers',
             '-Werror', '-pthread', '-UNDEBUG']
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer']
    elif sanitizer != 'none':
        raise ValueError(sanitizer)
    subprocess.run([os.environ.get('CXX', 'g++'), *flags, '-I', str(root),
                    str(HERE / 'replay_driver.cpp'), '-o', str(program)], check=True)


def run(program, wire, scratch_dir):
    env = dict(os.environ,
               ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    return subprocess.run([str(program), str(scratch_dir)], input=wire, text=True,
                          capture_output=True, env=env, check=False, timeout=240)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=TRACES)
    parser.add_argument('--sanitizer', choices=('asan', 'none'), default='asan')
    args = parser.parse_args()
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='conv-cache-replay-') as scratch:
        scratch_path = Path(scratch)
        os.chmod(scratch_path, 0o700)
        program = scratch_path / 'driver'
        build(REPO, program, args.sanitizer)
        result = run(program, wire, scratch_path / 'disk')
    sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
