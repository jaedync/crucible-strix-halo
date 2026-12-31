#!/usr/bin/env python3
"""Replays the committed traces of the four models against the real headers.

Usage: python3 tests/formal/storage-reload/replay.py [--model NAME] [--sanitizer asan|tsan|none] [--build FOLDER]

It runs on the CPU only. Each program compares the state of the real code with the model after each step.
"""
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
MODELS = ('charges', 'sibling_counts', 'kv_reload', 'cold_pages')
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


def charges_state(state):
    file, engine = state['file'], state['e']
    text = f"file={file['day']}:{file['total']}"
    if state['closed']:
        return text + ' closed'
    group = state['groups'][state['open']]['bytes'] if state['open'] else 0
    text += f" e={engine['day']}:{engine['written']}:{engine['mine']}:{engine['owed']} busy={int(state['busy'])} open={group}"
    return text + ''.join(f" {name}={state['t'][name]['pc']}" for name in sorted(state['t']))


def sibling_counts_state(state):
    folder, kept = state['f'], state['kept']
    mark = f"{kept['mtime']}:{kept['files']}" if kept['valid'] else 'none'
    return (f"at={state['s']['pc']} now={state['now']} folder={int(folder['there'])}:{int(folder['held'])}:{folder['files']}:"
            f"{folder['mtime']} bytes={state['bytes']} kept={mark}")


def kv_reload_state(state):
    caller = state['c']
    if caller['pc'] == 'closed':
        text = 'caller=closed'
    else:
        slots = ''.join({'Read': 'R', 'Reading': '.', 'NotRead': '-'}[state['slots'][i]['state']] for i in sorted(state['slots']))
        text = f"claimed={state['claimed']} head={state['taken']} stop={int(state['stop'])} slots={slots}"
        for name in sorted(state['w']):
            worker = state['w'][name]
            item = f":{worker['item']}" if worker['pc'] in ('reading', 'read') else ''
            text += f" {name}={worker['pc']}{item}"
        pc = caller['pc']
        source = f":{caller['source']}" if pc == 'use' else ''
        text += f" caller={pc}" + (f":{caller['item']}{source}" if pc in ('asleep', 'awake', 'got', 'use') else '')
    pages = [''.join(f'{page},' for page in state['lru'][part]) for part in ('prob', 'prot')]
    return f"{text} prob={pages[0]} prot={pages[1]} reloaded={state['reloaded']}"


def cold_pages_state(state):
    pool = state['pool']
    text = f"now={state['now']} expired={pool['expired']}"
    size = len(pool['pages']) // 3
    for i, seg in enumerate(pool['segs']):
        free = ''.join(f'{pid},' for pid in seg['free'])
        text += f" | {'retiring ' if seg['retiring'] else ''}cold={seg['cold']} expired={seg['expired']} free={free}"
        for pid in range(i * size, (i + 1) * size):
            page = pool['pages'][pid]
            text += ' ' + page['state']
            if page['state'] in ('active', 'cold'):
                text += f"{page['key']}:{page['age']}{'x' if page['expired'] else ''}"
    return text


STATES = {'charges': charges_state, 'sibling_counts': sibling_counts_state, 'kv_reload': kv_reload_state,
          'cold_pages': cold_pages_state}


def pick_text(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return ','.join(map(str, value)) or 'none'
    return str(value)


def encode(model):
    """The traces as lines of text (wire.h)."""
    settings = json.loads((HERE / f'{model}.fv.json').read_text(encoding='utf-8'))['traces']
    names = [f'trace_{i}' for i in range(settings['n'])] + settings['witnesses']
    lines = []
    with gzip.open(HERE / settings['out'], 'rt', encoding='utf-8') as stream:
        for name, line in zip(names, stream, strict=True):
            for number, state in enumerate(json.loads(line, object_hook=unwrap)['states']):
                picks = {key: pick['value'] for key, pick in state['mbt::nondetPicks'].items() if pick['tag'] == 'Some'}
                words = ' '.join(f'{key}={pick_text(value)}' for key, value in sorted(picks.items()))
                lines.append('\t'.join((name, str(number), state['mbt::actionTaken'], words, STATES[model](state))))
    return '\n'.join(lines) + '\n'


def build(model, repo, program, sanitizer):
    # -fno-access-control: the replay reads the private state of the code.
    command = [os.environ.get('CXX', 'g++'), '-std=c++20', '-O1', '-g1', '-Wall', '-Wextra', '-pthread', '-UNDEBUG',
               '-fno-access-control', *SANITIZERS[sanitizer], '-I', str(repo), '-I', str(HERE), str(HERE / f'{model}_replay.cpp'),
               '-ldl', '-o', str(program)]
    subprocess.run(command, check=True)


def scratch_parent():
    """A folder that the state-root rules accept: every parent belongs to this user or to root."""
    parent = Path(os.environ.get('STATE_DISK_TEST_DIR') or Path.home() / '.cache')
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def run(program, wire):
    with tempfile.TemporaryDirectory(prefix='storage-reload.', dir=scratch_parent()) as folder:
        return subprocess.run([str(program), folder], input=wire, text=True, capture_output=True, timeout=900, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=MODELS, action='append')
    parser.add_argument('--sanitizer', choices=tuple(SANITIZERS), default='asan')
    parser.add_argument('--build', type=Path, help='keep the programs in this folder')
    options = parser.parse_args()
    failed = False
    with tempfile.TemporaryDirectory(prefix='storage-reload-build.', dir=scratch_parent()) as folder:
        output = options.build or Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        for model in options.model or MODELS:
            program = output.resolve() / f'{model}_{options.sanitizer}'
            build(model, REPO, program, options.sanitizer)
            result = run(program, encode(model))
            sys.stdout.write(result.stdout)
            sys.stdout.flush()
            sys.stderr.write(result.stderr[-6000:])
            failed |= result.returncode != 0
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
