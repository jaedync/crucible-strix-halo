#!/usr/bin/env python3
"""Builds the QSA KV slab conformance replay against real headers and replays all ITF traces.

The replay runs the real controller, the real pool and the real slab class. The slab class is device code, so
write_host_slab() makes a copy that a CPU compiler takes (hip_host.h).

Usage: python3 tests/formal/qsa-kv-slab/replay.py [--engine FOLDER] [--build FOLDER] [--no-sanitize]

--engine is a folder with a copy of engine/ (code_mutants.py passes a mutated copy). CPU-only.
"""
import argparse
import functools
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
# The pool of the second file has room for more checkpoints than the store holds, so its traces drop checkpoints by cost. The
# third file has no spill store, so its traces have stranded pages, the age limit and idle contraction.
TRACES = (HERE / 'traces.itf.jsonl.gz', HERE / 'checkpoints.itf.jsonl.gz', HERE / 'contraction.itf.jsonl.gz')
FLAGS = ['-std=c++20', '-O2', '-g1', '-Wall', '-Wextra', '-pthread']
SHARING = ('auto', 'refresh', 'stopped', 'bypass')  # the order of SlotSharingPolicy
SANITIZE = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']


def unwrap(v):
    if isinstance(v, dict):
        if '#bigint' in v:
            return int(v['#bigint'])
        if '#set' in v:
            return [unwrap(x) for x in v['#set']]
        if '#map' in v:
            return {unwrap(k): unwrap(val) for k, val in v['#map']}
        return {k: unwrap(val) for k, val in v.items()}
    if isinstance(v, list):
        return [unwrap(x) for x in v]
    return v


def unwrap_picks(state):
    """The nondeterministic choices of a step. Quint gives each one as an option, and None for a choice of another action."""
    picks = unwrap(state.get('mbt::nondetPicks', {}))
    return {name: pick['value'] for name, pick in picks.items() if pick['tag'] == 'Some'}


def count_pages(pages, alloc_segs, pages_per_seg):
    tot = alloc_segs * pages_per_seg
    counts = {'Free': 0, 'Active': 0, 'ColdCached': 0, 'Spilling': 0}
    for pid in range(tot):
        st = pages[pid]['st']
        if st in counts:
            counts[st] += 1
    return counts


def format_list(xs):
    return ','.join(str(x) for x in xs) if xs else '-'


def format_checkpoints(st):
    """The checkpoint store in the order of last use, as FormatCheckpoints of conformance.cpp gives it."""
    entries = ((cid, st['ckptStore'][cid]) for cid in st['ckptLru'])
    return ','.join(f"{cid}:{c['tokenPos']}:{c['before']}:{c['age']}" for cid, c in entries) or '-'


def format_cold(st):
    """The cold pages (page, tenant, block, token tag, expired, proven, use), and the pages of the two eviction lists in order."""
    nodes = st['nodes']
    cold = []
    for pid, page in sorted(st['pages'].items()):
        if page['st'] == 'ColdCached':
            n = nodes[page['node']]
            cold.append(f"{pid}:{n['tenant']}:{n['depth']}:{n['tag']}:{int(page['exp'] > 0)}:{int(n['proven'])}:{n['use']}")
    lists = [format_list([nodes[n]['pageId'] for n in st[name]]) for name in ('probationLru', 'protectedLru')]
    return ','.join(cold) or '-', '/'.join(lists)


@functools.cache  # code_mutants.py replays the same traces on each program
def encode_traces(traces_path):
    lines = []
    with gzip.open(traces_path, 'rt', encoding='utf-8') as f:
        for idx, raw in enumerate(f):
            raw = raw.strip()
            if not raw:
                continue
            doc = json.loads(raw)
            meta = doc.get('#meta', {})
            label = meta.get('witness') or f'random_{meta.get("index", idx)}'
            states = doc['states']
            st0 = unwrap(states[0]['st'])
            num_slots = len(st0['slots'])
            max_pages = len(st0['pages'])
            alloc_segs0 = st0['allocSegs']
            # Recover pages_per_seg from init segFree[0] length.
            pages_per_seg = len(st0['segFree'][0])
            max_segs = max_pages // pages_per_seg
            lines.append(f'TRACE {idx} {label} {num_slots} {pages_per_seg} {alloc_segs0} {max_segs}')

            for step_i in range(1, len(states)):
                s_obj = states[step_i]
                action = s_obj.get('mbt::actionTaken', 'rest')
                picks = unwrap_picks(s_obj)
                st = unwrap(s_obj['st'])
                cnt = count_pages(st['pages'], st['allocSegs'], pages_per_seg)

                # Action-specific arguments (matching Quint nondet names in step).
                args = []
                if action == 'openReq':
                    args = [
                        picks['slot'], picks['branch'], picks['promptLen'], picks['baseTenant'],
                        picks['cacheCtrl'], int(bool(picks['exactMode'])),
                        int(bool(picks['specEnabled'])), int(bool(picks['injectBindFail'])),
                    ]
                elif action == 'prefillChunk':
                    args = [picks['slot']]
                elif action == 'specDecode':
                    args = [
                        picks['slot'], picks['rows'], picks['accepted'], int(bool(picks['finishing'])),
                    ]
                elif action == 'forkSlot':
                    args = [picks['srcSlot'], picks['dstSlot']]
                elif action == 'releaseSlot':
                    args = [picks['slot'], int(bool(picks['keepInCache']))]
                elif action == 'spillCold':
                    args = [int(bool(picks.get('injectThrow', False)))]
                elif action == 'completeSpill':
                    args = [picks['pid']]
                elif action in ('stopSharing', 'promotePd'):
                    args = [picks['slot']]
                elif action == 'shrinkTail':
                    args = [int(bool(picks['idle'])), int(bool(picks['allowSpillCold'])), int(bool(picks.get('injectThrow', False)))]
                elif action == 'expireAged':
                    args = [picks['upTo']]
                elif action in ('expireStranded', 'rest'):
                    args = []
                else:
                    raise RuntimeError(f'unsupported action in trace {label} step {step_i}: {action}')

                # Expected post-step state snapshot.
                exp = [
                    st['allocSegs'], st['retiringSeg'],
                    cnt['Free'], cnt['Active'], cnt['ColdCached'], cnt['Spilling'],
                    format_checkpoints(st), *format_cold(st), int(bool(st['pressureCeiling'])),
                ]
                for sl_id in range(num_slots):
                    sl = st['slots'][sl_id]
                    exp.extend([
                        int(bool(sl['active'])),
                        sl['tokenCount'],
                        sl['writtenTokens'],
                        sl['partialTokens'],
                        format_list(sl['pageIds']),
                        format_list(sl['boundPages']),
                        sl['retLen'],
                        sl['retCommitted'],
                        sl['retWindowStart'],
                        sl['retPending'],
                        SHARING.index(sl['cacheCtrl']),
                        sl['matchedTokens'],
                    ])
                arg_str = ' '.join(str(a) for a in args)
                exp_str = ' '.join(str(e) for e in exp)
                lines.append(f'STEP {step_i} {action} {len(args)} {arg_str} | {exp_str}')
            lines.append('ENDTRACE')
    return '\n'.join(lines) + '\n'


def write_host_slab(engine, folder):
    """Writes engine/runtime/qsa_kv_slab.h to folder/qsa_kv_slab_host.h with CPU launches in place of kernel launches."""
    text = (engine / 'runtime/qsa_kv_slab.h').read_text()
    device = '#include "../gfx1151/common.h"'
    if text.count(device) != 1:
        raise RuntimeError('qsa_kv_slab.h has another device include')
    text = text.replace(device, '#include <gfx1151/limits.h>\n#include <hip_host.h>')
    text = re.sub(r'#include "\.\./([^"]+)"', r'#include <\1>', text)
    text, launches = re.subn(r'(\w+)<<<(dim3\([^;]*?\)), (\d+)>>>\((.*?)\);',
                             r'HostLaunch(\2, \3, [&] { \1(\4); });', text, flags=re.S)
    if launches != 4:
        raise RuntimeError(f'qsa_kv_slab.h has {launches} kernel launches, and the replay knows 4')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'qsa_kv_slab_host.h').write_text(text)


def build(source, program, engine, sanitize=True, flags=()):
    compiler = os.environ.get('CXX', 'g++')
    extra = SANITIZE if sanitize else []
    host = program.parent / 'host'
    write_host_slab(engine, host)
    cmd = [
        compiler, *FLAGS, *extra, *flags,
        '-I', str(engine.parent),
        '-I', str(engine),
        '-I', str(engine / 'runtime'),
        '-I', str(host), '-I', str(HERE),
        str(HERE / source), '-o', str(program),
    ]
    subprocess.run(cmd, check=True)


def run(program, traces, scratch_dir):
    wire = ''.join(encode_traces(path) for path in traces)
    return subprocess.run(
        [str(program), str(scratch_dir)],
        input=wire,
        timeout=600,
        check=False,
        capture_output=True,
        text=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--engine', type=Path, default=REPO / 'engine')
    parser.add_argument('--traces', type=Path, nargs='+', default=TRACES)
    parser.add_argument('--build', type=Path, help='keep the compiled binary in this folder')
    parser.add_argument('--no-sanitize', action='store_true')
    options = parser.parse_args()

    cache_parent = Path(os.environ.get('TMPDIR', Path.home() / '.cache'))
    cache_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fv4-build.') as build_tmp, \
         tempfile.TemporaryDirectory(prefix='fv4-replay.', dir=cache_parent) as scratch_tmp:
        out_dir = options.build or Path(build_tmp)
        out_dir.mkdir(parents=True, exist_ok=True)
        program = out_dir / 'conformance'
        build('conformance.cpp', program, options.engine, sanitize=not options.no_sanitize)
        result = run(program, options.traces, Path(scratch_tmp))
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr[-4000:])
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
