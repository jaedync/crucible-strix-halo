#!/usr/bin/env python3
"""Builds the probe plugin and the driver and replays the traces of pluginShutdownPass.qnt against them. CPU only.

Usage: python3 replay.py [--root FOLDER] [--traces FILE] [--build FOLDER] [--limit N]

--root is a folder with engine/, tests/ and rust/ (code_mutants.py passes a changed copy).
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
FLAGS = ['-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-pthread', '-fno-omit-frame-pointer',
         '-fsanitize=address,undefined', '-fno-sanitize-recover=all']

# The texts that the probe compiles: (file, first line, the line after the last one, output).
TEXTS = [
    ('engine/runtime/prefill_engine.inc', '  RunActiveTrunk(R, bulk_H, ldh,',
     '  // x4-tail: every cut copy ran once', 'trunk_text.inc'),
    ('engine/serve/batched_serve.h', '  ~BatchedServeLoop() {', '  }', 'teardown_text.inc'),
]

# The steps of the Rust link and of the C ABI that the driver and the model copy, in their order in each file.
ANCHORS = {
    'rust/crucible-ffi/src/plugin.rs': [
        'raw: ServeHandle,', 'state: Option<NonNull<LineState>>,', 'plugin: Arc<EnginePlugin>,',
    ],
    'rust/crucible-server/src/cli/plugin_link.rs': [
        'UNJOINED_OWNER_THREADS.fetch_add(1, Ordering::SeqCst);',
        'let _ = self.0.join();', 'UNJOINED_OWNER_THREADS.fetch_sub(1, Ordering::SeqCst);',
        'if UNJOINED_OWNER_THREADS.load(Ordering::SeqCst) == 0 {', 'return code;', 'libc::_exit(code)',
        '*code = Some(1);', 'self.observer.set_fatal_if_unset(ENGINE_STOPPED);', 'self.thread_done.set();',
        'let _guard =', 'obs_cb.note_event();', 'while !obs_cb.is_closed() {', 'events_cb.put_timeout(val, 0.1)',
        'PluginServeLine::start(plugin, &cfg, sink)', 'e.error.status == Status::Refused && !events_t.is_empty()',
        'if serve.command(line.as_bytes()).is_err() {', 'break;', 'ServeMsg::Stop(reply)', 'serve.stop()',
        'let _ = reply.send(Ok(()));', 'serve.stop()', 'handle.join();',
        'let _closing = lock(&self.close_lock);', 'lock(&self.tx).take();', 'tx.send(ServeMsg::Stop(reply_tx));',
        'if self.thread_done.wait(remaining) {', 'lock(&self.thread).take()', 'h.join();',
        'fn join_reader', 'self.thread_done.wait(timeout.max(0.0))', 'lock(&self.close_lock)',
        'lock(&self.thread).take()', 'h.join();',
    ],
    'rust/crucible-server/src/sched/batch_backend.rs': [
        'close_jobs();', 'shutdown(', 'pixels.close();', 'join_reader(10.0)',
    ],
}


def unwrap(value):
    if isinstance(value, dict):
        if '#bigint' in value:
            return int(value['#bigint'])
        if '#set' in value:
            return [unwrap(x) for x in value['#set']]
        if '#map' in value:
            return {unwrap(k): unwrap(v) for k, v in value['#map']}
        return {k: unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unwrap(x) for x in value]
    return value


def text(value):
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, list):
        return ','.join(str(x) for x in sorted(value))
    return str(value)


def point(state):
    """The stop where the owner thread stands (probe_gate.h)."""
    pc, sub = state['own']['pc'], state['pass']['sub']
    if pc == 'busy':
        return f"layer:{state['pass']['layer']}" if sub == 'layer' else sub
    return {'none': '-', 'starting': 'start', 'finish': 'stop'}.get(pc, pc)


def trace_lines(index, trace):
    yield f'TRACE {index}'
    finishes = 0
    before = None
    for number, raw in enumerate(trace['states']):
        action = raw.get('mbt::actionTaken')
        picks = {name: pick['value'] for name, pick in unwrap(raw.get('mbt::nondetPicks', {})).items()
                 if pick['tag'] == 'Some'}
        state = unwrap({k: v for k, v in raw.items() if not k.startswith(('mbt::', '#'))})
        if action == 'afterExit':
            break
        if number:
            own, eng = state['own'], state['eng']
            if action == 'leavePlugin' and before['own']['pc'] == 'finish' and not own['poisoned']:
                finishes += 1
            by_state = {name: text([r for r, st in eng['st'].items() if st == name])
                        for name in ('prompt', 'decode', 'paused')}
            want = {
                'at': point(state), 'unjoined': state['host']['unjoined'], 'done': own['done'],
                'poisoned': own['poisoned'], 'finishes': finishes, 'pixel': state['bad']['pixel'],
                'mapped': state['lib']['mapped'], 'order': ','.join(str(r) for r in eng['order']),
                'pages': ','.join(str(len(eng['pages'][r])) for r in eng['order']), **by_state,
            }
            yield (f'STEP {number} {action} ' + ' '.join(f'{k}={text(v)}' for k, v in picks.items()) + ' | ' +
                   ' '.join(f'{k}={text(v)}' for k, v in want.items()))
        before = state
    yield 'END'


def peer_skip_lines(index):
    """A run that random traces rarely reach: request 2 needs a page, so the pool pauses request 3, which is in the same
    step command and waits for its own page. The session must skip request 3 (batch_session_publish.h:28)."""
    number = 0

    def step(action, at='idle', order='', pages='', prompt='', decode='', paused='', **picks):
        nonlocal number
        number += 1
        return (f'STEP {number} {action} ' + ' '.join(f'{k}={v}' for k, v in picks.items()) +
                f' | at={at} unjoined=1 done=0 poisoned=0 finishes=0 pixel=0 mapped=1 order={order} pages={pages}'
                f' prompt={prompt} decode={decode} paused={paused}')

    def prefill(request, order, pages, decode_before, decode_after):
        now = {'order': order, 'pages': pages}
        waiting = {**now, 'prompt': str(request), 'decode': decode_before}
        yield step('startPrefill', 'layer:0', r=request, decs='', **waiting)
        for at in ('layer:1', 'layer:2', 'layer:3', 'return'):
            yield step('runLayer', at, **waiting)
        yield step('returnPass', decode=decode_after, **now)

    yield f'TRACE {index}'
    yield step('loadPlugin', 'start', resident=1)
    yield step('startOk')
    yield step('openRequest', r=1, order='1', pages='1', prompt='1')
    yield from prefill(1, '1', '1', '', '1')
    yield step('openRequest', r=2, order='1,2', pages='1,1', prompt='2', decode='1')
    yield step('stepRequests', ids='1', ends='', order='1,2', pages='2,1', prompt='2', decode='1')
    yield from prefill(2, '1,2', '2,1', '1', '1,2')
    yield step('openRequest', r=3, order='1,2,3', pages='2,1,1', prompt='3', decode='1,2')
    yield from prefill(3, '1,2,3', '2,1,1', '1,2', '1,2,3')
    yield step('stepRequests', ids='2,3', ends='', order='1,2', pages='2,2', decode='1,2', paused='3')
    yield 'END'


def cut_text(root, path, first, end, out):
    lines = (root / path).read_text().split('\n')
    start = [i for i, line in enumerate(lines) if line.startswith(first)]
    if len(start) != 1:
        sys.exit(f'FAIL {path}: expected one line that starts with {first!r}')
    stop = next(i for i in range(start[0] + 1, len(lines)) if lines[i].startswith(end))
    body = lines[start[0]:stop] if out.name.startswith('trunk') else lines[start[0] + 1:stop]
    out.write_text('\n'.join(body) + '\n')


def check_anchors(root):
    count = 0
    for path, steps in ANCHORS.items():
        source, position = (root / path).read_text(), 0
        for step in steps:
            found = source.find(step, position)
            if found < 0:
                sys.exit(f'FAIL {path}: the step {step!r} is gone or is not in its place')
            position = found + len(step)
            count += 1
    print(f'{count} steps of the Rust link are in their places')


def build(root, folder):
    for path, first, end, name in TEXTS:
        cut_text(root, path, first, end, folder / name)
    # The sources go into the tree, so that their includes name the same (changed) engine.
    work = root / 'tests/formal/plugin-shutdown-pass'
    includes = ['-I', str(folder), '-I', str(root / 'tests')]
    ffi = root / 'engine/ffi'
    hidden = ['-fPIC', '-fvisibility=hidden']
    commands = [
        (['-c', str(ffi / 'crucible_c_api.cc')] + hidden, 'c_api.o'),
        (['-c', str(ffi / 'plugin_v1.cc'), '-DCRUCIBLE_PLUGIN_FAMILY="probe"'] + hidden, 'plugin_v1.o'),
        (['-c', str(work / 'probe_plugin.cc'), '-Wno-missing-field-initializers'] + hidden, 'probe.o'),
        (['-c', str(root / 'engine/runtime/addon_pipeline.cc')] + hidden, 'addons.o'),
        (['-c', str(work / 'conformance.cpp')], 'driver.o'),
    ]
    running = [subprocess.Popen(['g++', *FLAGS, *includes, *args, '-o', str(folder / out)]) for args, out in commands]
    if any([p.wait() for p in running]):
        sys.exit('FAIL build')
    objects = [str(folder / name) for name in ('c_api.o', 'plugin_v1.o', 'addons.o', 'probe.o')]
    for name in ('plain.so', 'resident.so'):
        subprocess.run(['g++', *FLAGS, '-shared', f'-Wl,--version-script={ffi / "plugin_v1.map"}', *objects,
                        '-o', str(folder / name)], check=True)
    subprocess.run(['g++', *FLAGS, str(folder / 'driver.o'), '-ldl', '-o', str(folder / 'conformance')], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=REPO)
    parser.add_argument('--traces', type=Path, default=HERE / 'traces.itf.jsonl.gz')
    parser.add_argument('--build', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    with gzip.open(args.traces, 'rt') as file:
        traces = [json.loads(line) for line in file if line.strip()]
    traces = traces[:args.limit or None]
    lines = [line for i, trace in enumerate(traces) for line in trace_lines(i, trace)]
    lines += peer_skip_lines(len(traces))
    with tempfile.TemporaryDirectory() as scratch:
        folder = args.build.resolve() if args.build else Path(scratch)
        folder.mkdir(parents=True, exist_ok=True)
        check_anchors(args.root)
        build(args.root.resolve(), folder)
        result = subprocess.run(
            [str(folder / 'conformance'), str(folder / 'plain.so'), str(folder / 'resident.so')],
            input='\n'.join(lines) + '\n', text=True, timeout=900,
            env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:abort_on_error=0', 'UBSAN_OPTIONS': 'print_stacktrace=1'})
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
