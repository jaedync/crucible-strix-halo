#!/usr/bin/env python3
"""Replays the committed traces of the three models against the real header.

Usage: python3 tests/formal/tap-segment-writer/replay.py [--model NAME] [--sanitizer asan|tsan|none] [--build FOLDER]

It runs on the CPU only. Each program compares the state of the real code with the model after each step. The bytes of each
record and spool come from tools/spec_train, and at the end of each trace tools/spec_train/segment.py reads the store.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402  (the path of the repository comes first)

from tools.spec_train import dct, segment  # noqa: E402

MODELS = ('writers', 'durability', 'spool')
SANITIZERS = {
    'asan': ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'],
    'tsan': ['-fsanitize=thread'],
    'none': [],
}


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#set' in obj:
        return sorted(obj['#set'])
    if '#map' in obj:
        return {key: value for key, value in obj['#map']}
    return obj


def comma(values):
    return ''.join(f'{value},' for value in values)


def writers_state(state, _bounds):
    def rows(entries):
        return ''.join(f"{e['seg']}:{e['off']}+{e['size']}#{e['tag']};" for e in entries)

    def writer(me):
        if not me['up']:
            return 'down'
        file = 'none' if me['fd'] < 0 else f"{me['fd']}{'' if me['named'] else ' without a name'}"
        return (f"group={me['group']} cap={me['cap']} committed={rows(me['committed'])} pending={rows(me['pending'])} "
                f"file={file} stuck={int(me['stuck'])}")

    disk = state['disk']
    text = ''.join(f"{name}{{{writer(state['w'][name])}}} " for name in sorted(state['w']))
    text += f"index={rows(disk['rows'])}" if disk['index'] else 'no index'
    text += ' staging' if disk['staging'] else ' clean'
    for number in sorted(disk['there']):
        chunks = ''.join(f"{c['size']}#{c['tag']}.{c['pos']};" for c in disk['data'][number])
        text += f' {number:08d}.tsv2={chunks}'
    return text


def records(rows):
    """The records of these rows, without the slots that a rollover has skipped."""
    return comma(row for row in rows if row)


def durability_state(state, bounds):
    pc, me, live, disk = state['pc'], state['m'], state['live'], state['disk']
    text = f'pc={pc}'
    opening = pc == 'parentSync' or not me['pending'] and pc in ('openSync', 'stage', 'stageSync', 'rename', 'nameSync')
    if pc not in ('down', 'refused') and not opening:
        text += f" committed=[{records(me['committed'])}] pending=[{records(me['pending'])}]"
        if pc in ('idle', 'clean'):
            text += f" stuck={int(me['stuck'])}"
    known = {*live['segments'], *disk['segments']}
    for name, store in (('live', live), ('disk', disk)):
        slots = [store['slot'][s] if s // bounds['PER_SEGMENT'] in known else 0 for s in sorted(store['slot'])]
        index = f"[{records(store['index']['rows'])}]" if store['index']['there'] else 'none'
        text += (f" | {name} folder={int(store['folder'])} segments={comma(store['segments'])} slots={comma(slots)} "
                 f"index={index} staging={int(store['staging'])}")
    return f"{text} | dirty={comma(state['dirty'])}"


def spool_state(state, _bounds):
    programs = state['p']
    text = ''.join(f"{name}={programs[name]['pc']} " for name in sorted(programs))
    reader = 'open' if state['reader']['open'] else comma(state['reader']['seen']).rstrip(',') or '0'
    staging = sum(program['staging'] for program in programs.values())
    return f"{text}staging={staging} target={state['target']} disk={state['disk']} reader={reader}"


STATES = {'writers': writers_state, 'durability': durability_state, 'spool': spool_state}


def pick_words(name, value):
    if isinstance(value, dict) and 'rows' in value:
        return [f"{name}=[{records(value['rows'])}]" if value['there'] else f'{name}=none']
    if isinstance(value, dict):
        return [word for key, part in sorted(value.items()) for word in pick_words(f'{name}.{key}', part)]
    if isinstance(value, bool):
        return [f'{name}={str(value).lower()}']
    if isinstance(value, list):
        return [f"{name}={','.join(map(str, value)) or 'none'}"]
    return [f'{name}={value}']


def record(size, tag):
    """The bytes of one record. Size 2 has 256 bytes and size 3 has 384 bytes."""
    trace = dct.Trace((1,), (2,), bytes([0, 1]), vocab_size=4, session=tag, public=True)
    if size == 0:
        return dct.encode(trace)
    channels = {2: 20, 3: 50}[size]
    taps = (tag * 1000 + np.arange(2 * channels)).astype('<u2').reshape(1, 1, 1, 2, channels)
    head, body, tail, _ = segment._parts(trace, taps, 2, segment.CAP)
    return head + body + tail


def load(model):
    """The settings, the bounds of the traces variant, and the documents."""
    settings = json.loads((HERE / f'{model}.fv.json').read_text(encoding='utf-8'))
    text = (HERE / settings['spec']).read_text(encoding='utf-8')
    base = next(check for check in settings['checks'] if check['name'] == settings['traces']['check'])
    for change in base['replace']:
        text = text.replace(change['from'], change['to'])
    bounds = {name: int(value) for name, value in re.findall(r'pure val ([A-Z_]+) = (\d+)\b', text)}
    names = [f"trace_{i}" for i in range(settings['traces']['n'])] + settings['traces']['witnesses']
    with gzip.open(HERE / settings['traces']['out'], 'rt', encoding='utf-8') as stream:
        return bounds, [(name, json.loads(line, object_hook=unwrap)['states']) for name, line in zip(names, stream, strict=True)]


def encode(model):
    """The input of a replay program as lines of text (hooks.h)."""
    bounds, traces = load(model)
    keys = {'writers': [(size, tag) for size in (2, 3) for tag in (1, 2)],
            'durability': [(2, tag) for tag in range(1, bounds.get('MAX_WRITES', 0) + 1)],
            'spool': [(0, tag) for tag in range(1, bounds.get('MAX_WRITES', 0) + 1)]}[model]
    lines = [f'record\t{size}\t{tag}\t{record(size, tag).hex()}' for size, tag in keys]
    lines += [f'bound\t{name}\t{value}' for name, value in bounds.items()]
    for name, states in traces:
        for number, state in enumerate(states):
            picks = {key: pick['value'] for key, pick in state['mbt::nondetPicks'].items() if pick['tag'] == 'Some'}
            words = ' '.join(word for key, value in sorted(picks.items()) for word in pick_words(key, value))
            lines.append('\t'.join(('step', name, str(number), state['mbt::actionTaken'], words, STATES[model](state, bounds))))
    return '\n'.join(lines) + '\n'


def build(model, repo, program, sanitizer):
    # -fno-access-control: the replay reads the private state of the writer.
    command = [os.environ.get('CXX', 'g++'), '-std=c++20', '-O1', '-g1', '-Wall', '-Wextra', '-pthread', '-UNDEBUG',
               '-fno-access-control', *SANITIZERS[sanitizer], '-I', str(repo), '-I', str(HERE), str(HERE / f'{model}_replay.cpp'),
               '-o', str(program)]
    subprocess.run(command, check=True)


def scratch_parent():
    parent = Path(os.environ.get('TAP_WRITER_TEST_DIR') or Path.home() / '.cache')
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def read_stores(model, folder):
    """Reads the store of each trace with the Python codec: the index, each record with its checksum, and the file lengths."""
    records = 0
    for path in sorted(folder.iterdir()):
        store = segment.Store(path / 'store' if model == 'durability' else path)
        store.snapshot()
        for number, entry in enumerate(store.entries):
            frame = store[number]
            size = {256: 2, 384: 3}[entry.size]
            with open(store.folder / f'{entry.number:08d}.tsv2', 'rb') as stream:
                stream.seek(entry.offset)
                if stream.read(entry.size) != record(size, frame.trace.session):
                    raise ValueError(f'{path.name}: record {number} has other bytes')
            records += 1
    return records


def run(program, wire, model, python_reader=False):
    with tempfile.TemporaryDirectory(prefix='tap-writer.', dir=scratch_parent()) as folder:
        result = subprocess.run([str(program), folder], input=wire, text=True, capture_output=True, timeout=900, check=False)
        if python_reader and result.returncode == 0 and model != 'spool':
            print(f'{model}: tools/spec_train read {read_stores(model, Path(folder))} records of {len(list(Path(folder).iterdir()))} stores')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=MODELS, action='append')
    parser.add_argument('--sanitizer', choices=tuple(SANITIZERS), default='asan')
    parser.add_argument('--build', type=Path, help='keep the programs in this folder')
    options = parser.parse_args()
    failed = False
    with tempfile.TemporaryDirectory(prefix='tap-writer-build.', dir=scratch_parent()) as folder:
        output = options.build or Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        for model in options.model or MODELS:
            program = output.resolve() / f'{model}_{options.sanitizer}'
            build(model, REPO, program, options.sanitizer)
            result = run(program, encode(model), model, python_reader=True)
            sys.stdout.write(result.stdout)
            sys.stdout.flush()
            sys.stderr.write(result.stderr[-6000:])
            failed |= result.returncode != 0
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
