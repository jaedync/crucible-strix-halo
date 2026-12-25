#!/usr/bin/env python3
"""Replays the committed traces of pdLease.qnt against the real PD code of the engine.

Usage: python3 tests/formal/pd-usb4-lease/replay.py [--root FOLDER] [--build FOLDER] [--only TRACE] [--repro]

--root is a folder with engine/ and tests/ (code_mutants.py gives a changed copy). The run uses the CPU only.
"""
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
TRACES = HERE / 'traces' / 'pdLease.itf.jsonl.gz'
FLAGS = ['-std=c++20', '-O2', '-g1', '-Wall', '-Wextra', '-Wno-missing-field-initializers', '-pthread', '-fno-access-control']
SANITIZE = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
RECEIVER = {'idle': 1, 'lookup': 2, 'credit': 3, 'ready': 4, 'move': 9, 'hash': 10, 'commit': 11, 'ack': 12}
ACTIVE = {'geo', 'bindW', 'bindR', 'move', 'await'}
TICKETS = ('t1', 't2')


def plain(value):
    """An ITF value as a Python value."""
    if isinstance(value, dict):
        if '#bigint' in value:
            return int(value['#bigint'])
        if '#map' in value:
            return {plain(k): plain(v) for k, v in value['#map']}
        if '#set' in value or '#tup' in value:
            return [plain(v) for v in value.get('#set', value.get('#tup'))]
        return {k: plain(v) for k, v in value.items()}
    return [plain(v) for v in value] if isinstance(value, list) else value


def lost(s, link):
    return link in s['n']['cut']


def receiver_left(s):
    return s['n']['acc'] >= s['p']['x'] and not (s['q']['pc'] != 'idle' and s['q']['x'] == s['p']['x'])


def producer_left(s):
    return not (s['p']['pc'] in ACTIVE and s['p']['x'] == s['q']['x'])


def used(s):
    r, q = s['r'], s['q']
    alive = {q['next'], q['held'], r['base']['a'], *(r['staged'][t]['a'] for t in TICKETS), *(r['reader'][t] for t in TICKETS)} - {0}
    return sum(r['promised'][t]['charge'] for t in TICKETS) + len(set(r['credits']) & alive)


def bind_label(side, pc):
    done = side['w'] if pc == 'bindW' else side['rd']
    return (5 if pc == 'bindW' else 7) + min(done, 1)


def receiver_label(s):
    pc = s['q']['pc']
    return RECEIVER.get(pc) or bind_label(s['q'], pc)


def producer_label(s):
    """0: no transfer runs, or it waits for the accept."""
    p = s['p']
    if p['pc'] == 'geo':
        return 13 if s['n']['acc'] >= p['x'] else 0
    if p['pc'] in ('bindW', 'bindR'):
        return bind_label(p, p['pc'])
    return {'move': 9, 'await': 14}.get(p['pc'], 0)


def sweep_entry(before, now):
    """The entry whose expiry the sweep passes: 1 and 2 reservation, 3 and 4 staged, 5 and 6 seen, 7 base."""
    r = before['r']
    for first, times in ((1, [r['promised'][t]['exp'] if r['promised'][t]['gen'] else -1 for t in TICKETS]),
                         (3, [r['staged'][t]['exp'] if r['staged'][t]['a'] else -1 for t in TICKETS]),
                         (5, [r['seen'][t] or -1 for t in TICKETS])):
        if now in times:
            return first + times.index(now)
    return 7


def reserve_result(before, after, ticket):
    if before['r']['poisoned']:
        return 4
    if before['r']['seen'][ticket] or before['r']['promised'][ticket]['gen']:
        return 3
    return 1 if after['r']['gen'] > before['r']['gen'] else 2


def outcome(before, after, action):
    """What the producer reports: 1 ready, 2 refused, 3 fenced, 0 nothing."""
    if action == 'exchange':
        return 3 if after['p']['pc'] == 'idle' else 0
    if before['p']['pc'] not in ACTIVE or after['p']['pc'] in ACTIVE:
        return 0
    if action == 'pDone':
        return 1 if before['n']['f7']['v'] == 'ok' else 2
    return 3 if after['p']['poisoned'] else 2


def line(before, s):
    action = s['mbt::actionTaken']
    picks = {k: v['value'] for k, v in s['mbt::nondetPicks'].items() if v['tag'] == 'Some'}
    r, n = s['r'], s['n']
    ticket = TICKETS.index(picks['t']) if 't' in picks else 0
    command = before['d']['ctl'][0] if before and action == 'control' else None
    out = [action, ticket, picks.get('l', 0), int(picks.get('damaged', action == 'rData' and s['g']['faults'] > before['g']['faults'])),
           int(picks.get('sent', False)), receiver_label(s), producer_label(s), int(r['poisoned']), int(s['p']['poisoned']),
           r['gen'], used(s), r['base']['a']]
    for t in TICKETS:
        out += [r['promised'][t]['gen'], r['promised'][t]['charge'], r['staged'][t]['a'], int(r['seen'][t] != 0)]
    for lane in (0, 1):
        out += [sum(u['k'] == kind for u in n['toR'][lane]) for kind in ('proof', 'data')]
    out += [len(n['toP'][lane]) for lane in (0, 1)]
    out += [int(producer_left(s) or lost(s, s['q']['x'])), int(receiver_left(s) or lost(s, s['p']['x'])),
            int(lost(s, s['q']['x'])), int(lost(s, s['p']['x']))]
    out += [0, 0, 0] if command is None else [
        1 if command['op'] == 'reserve' else 2, TICKETS.index(command['t']),
        reserve_result(before, s, command['t']) if command['op'] == 'reserve' else 0]
    out.append(outcome(before, s, action) if before else 0)
    out.append(int(action in ('open', 'reopen') and before['r']['staged'][TICKETS[ticket]]['a'] != 0))
    out.append(sweep_entry(before, picks['now']) if action == 'sweep' else 0)
    return ' '.join(map(str, out))


def steps(only=None):
    """All traces as text for the C++ program. The steps of a trace after the last change are not in the text."""
    text = []
    for document in map(json.loads, gzip.open(TRACES, 'rt')):
        meta = document['#meta']
        name = meta.get('witness') or f"random-{meta['index']}"
        if only and name != only:
            continue
        states = [plain({k: v for k, v in s.items() if k != '#meta'}) for s in document['states']]
        while len(states) > 1 and states[-1]['mbt::actionTaken'] == 'rest':
            states.pop()
        text.append(f'trace {name} {len(states)}')
        text += [line(states[i - 1] if i else None, s) for i, s in enumerate(states)]
    return '\n'.join(text) + '\n'


def build(root, program, flags=SANITIZE, name='conformance.cpp'):
    compiler = os.environ.get('CXX', 'g++')
    source = root / HERE.relative_to(REPO) / name
    subprocess.run([compiler, *FLAGS, *flags, str(source), str(root / 'engine/runtime/addon_pipeline.cc'), '-o', str(program)],
                   check=True)


def run(program, folder, only=None):
    """The result, and the engine log for the case of a failure."""
    (folder / 'steps.txt').write_text(steps(only))
    with open(folder / 'engine.log', 'w+') as log:
        result = subprocess.run([str(program), str(folder / 'steps.txt')], stdout=subprocess.PIPE, stderr=log, text=True,
                                timeout=1800, check=False)
        log.seek(0)
        return result.returncode, result.stdout, log.read()


def scratch_parent():
    parent = Path(os.environ.get('PD_LEASE_BUILD_DIR') or Path.home() / '.cache')
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=REPO)
    parser.add_argument('--build', type=Path, help='keep the program in this folder')
    parser.add_argument('--only', help='one trace, for example wRefusedCommit')
    parser.add_argument('--repro', action='store_true', help='run the events of findings F1 and F3 with no gate (repro.cpp)')
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='pd-usb4-lease.', dir=scratch_parent()) as name:
        folder = options.build or Path(name)
        folder.mkdir(parents=True, exist_ok=True)
        if options.repro:
            build(options.root.resolve(), folder / 'repro', name='repro.cpp')
            # F3 needs a network with a delay: 2 ms on the loopback of a private network namespace.
            delay = 'ip link set lo up && tc qdisc add dev lo root netem delay 2ms && exec "$0"'
            return subprocess.run(['unshare', '-Urn', 'sh', '-c', delay, str(folder / 'repro')], stderr=subprocess.DEVNULL,
                                  check=False).returncode
        build(options.root.resolve(), folder / 'conformance')
        code, out, log = run(folder / 'conformance', folder, options.only)
    sys.stdout.write(out)
    if code:
        sys.stderr.write(log[-4000:])
    return code


if __name__ == '__main__':
    sys.exit(main())
