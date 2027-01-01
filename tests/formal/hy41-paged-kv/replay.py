#!/usr/bin/env python3
"""Builds the Hy4.1-flash paged KV conformance replay against real C++ headers and replays all ITF traces.

Usage: python3 tests/formal/hy41-paged-kv/replay.py [--engine FOLDER] [--traces FILE] [--build FOLDER] [--no-sanitize]

--engine is a folder with a copy of engine/ (code_mutants.py passes a mutated copy). CPU-only.
"""
import argparse
import functools
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FLAGS = ['-std=c++20', '-O2', '-g1', '-Wall', '-Wextra', '-pthread']
SANITIZE = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
TAIL_UID = 1000  # as in hy41PagedKv.qnt: a smaller number names a grid payload
GRID_BYTES = 17713176  # as in hy41PagedKv.qnt
HALF_COST_TOKENS = 2048  # as in hy41PagedKv.qnt


def unwrap(v):
    if isinstance(v, dict):
        if '#bigint' in v:
            return int(v['#bigint'])
        if '#set' in v:
            return [unwrap(x) for x in v['#set']]
        if '#map' in v:
            pairs = [(unwrap(k), unwrap(val)) for k, val in v['#map']]
            if all(not isinstance(k, (dict, list)) for k, _ in pairs):
                return dict(pairs)
            return pairs
        return {k: unwrap(val) for k, val in v.items()}
    if isinstance(v, list):
        return [unwrap(x) for x in v]
    return v


def unwrap_picks(state):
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
    xs = list(xs)
    return ','.join(str(x) for x in xs) if xs else '-'


def encode_key(key):
    return [key['tenant'], key['depth'], key['tag'], key['imgTag'], key['prefixImg']]


def encode_eviction(st):
    """The cold pages in the order of eviction, and each cold page with its last use, its expiry and its tier.

    A use is the rank of the stamp (normUse in hy41PagedKv.qnt). The last value is the rank of the clock.
    """
    nodes, pages = st['nodes'], st['pages']
    cold = sorted((n['pageId'], n) for n in nodes.values() if n['alive'] and pages[n['pageId']]['st'] == 'ColdCached')
    return [
        format_list(nodes[nid]['pageId'] for nid in st['probationLru']),
        format_list(nodes[nid]['pageId'] for nid in st['protectedLru']),
        format_list(f'{pid}:{n["lastUse"]}:{int(pages[pid]["expiry"] != "No")}:{int(n["proven"])}' for pid, n in cold),
        st['useClock'],
    ]


def aged_pages(st, up_to):
    """The usable cold pages with a use up to up_to: the ones that the age limit expires."""
    return [n['pageId'] for n in st['nodes'].values() if n['alive'] and n['lastUse'] <= up_to
            and st['pages'][n['pageId']]['st'] == 'ColdCached' and st['pages'][n['pageId']]['expiry'] == 'No']


def encode_store(st):
    """The checkpoint store: grid payloads, tails, the order of use, what Rank() gives, the bytes, and the upgraded payloads.

    A label names a checkpoint: g<ID> for a grid payload, t<index> for a tail in the order of the list, 0 for none.
    """
    grids, tails, nodes = dict(st['gridCkpts']), st['tailCkpts'], st['nodes']
    labels = {0: '0', **{cid: f'g{cid}' for cid in grids}}
    labels.update({TAIL_UID + entry['id']: f't{i}' for i, entry in enumerate(tails)})

    def place(cid):
        node = nodes[grids[cid]['node']]
        return node['ckptPos'] if node['alive'] and node['ckptId'] == cid else 0

    grid = [f'{cid}:{place(cid)}:{labels[g["before"]]}:{g["age"]}' for cid, g in sorted(grids.items())]
    tail = [f'{e["tokens"]}:{e["charge"]}:{labels[e["before"]]}:{e["age"]}' for e in tails]
    uses = {cid: (g['age'], GRID_BYTES) for cid, g in grids.items()}
    uses.update({TAIL_UID + e['id']: (e['age'], e['charge']) for e in tails})

    def cost(uid, rank):  # in the order of Rank(), so that both sides round in the same way
        age, size = uses[uid]
        return rank['saved'] * HALF_COST_TOKENS / (HALF_COST_TOKENS + rank['toEnd']) / (age + 2) / size

    ranks = sorted(f'{labels[uid]}:{labels[r["before"]]}:{r["saved"]}:{r["toEnd"]}:{cost(uid, r):.12g}'
                   for uid, r in dict(st['ranks']).items())
    return [
        format_list(grid), format_list(tail), format_list(labels[uid] for uid in st['useLru']),
        format_list(ranks), sum(e['charge'] for e in tails), len(grids),
        format_list(sorted(st['upgradedCkpts'])), format_list(labels[uid] for uid in st['sharedLru']),
    ]


@functools.lru_cache(maxsize=1)  # code_mutants.py replays one file many times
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
            pages_per_seg = len(st0['segFree'][0])
            max_segs = max_pages // pages_per_seg
            lines.append(f'TRACE {idx} {label} {num_slots} {pages_per_seg} {alloc_segs0} {max_segs} '
                         f'{st0["cacheBudget"]} {int(st0["disk"])}')

            for step_i in range(1, len(states)):
                s_obj = states[step_i]
                action = s_obj.get('mbt::actionTaken', 'rest')
                picks = unwrap_picks(s_obj)
                st = unwrap(s_obj['st'])
                cnt = count_pages(st['pages'], st['allocSegs'], pages_per_seg)
                grid_cnt = len(st['gridCkpts'])
                tail_cnt = len(st['tailCkpts'])

                args = []
                if action == 'openSeq':
                    args = [
                        picks['slot'], picks['branch'], picks['promptLen'],
                        picks['baseTenant'], picks['policy'], picks['imgMode'],
                        picks['cacheCtrl'], int(bool(picks['exactMode'])),
                        int(bool(picks['allowHit'])), int(bool(picks['injectRestoreFail'])),
                        64 if picks['promptLen'] > 64 and not picks['imgMode'] else 0,
                    ]
                elif action == 'prefillWrite':
                    args = [picks['slot'], picks['targetTokens'], int(bool(picks['doCanon']))]
                elif action == 'captureCheckpoint':
                    slot = picks['slot']
                    n = unwrap(states[step_i - 1]['st']['slots'])[slot]['writtenTokens']
                    args = [slot, n if n in (64, 66) else 0]
                elif action == 'storeOptional':
                    k = unwrap(states[step_i - 1]['st'])['nodes'][picks['nid']]['key']
                    args = [*encode_key(k), int(bool(picks['keepTail']))]
                elif action == 'decodeStep':
                    args = [picks['slot'], picks['addTokens'], int(bool(picks['allowPreempt']))]
                elif action == 'forkSeq':
                    args = [picks['srcSlot'], picks['dstSlot']]
                elif action == 'releaseSeq':
                    args = [picks['slot'], int(bool(picks['keepInCache']))]
                elif action == 'releaseFifoSeq':
                    args = []
                elif action == 'queueFifoReq':
                    args = [picks['baseTenant'], picks['branch']]
                elif action == 'spillCold':
                    args = [int(bool(picks.get('injectReadFail', False)))]
                elif action == 'completeSpill':
                    args = [picks['pid']]
                elif action in ('corruptDiskPage', 'corruptDiskCkpt'):
                    k = picks['key']
                    args = encode_key(k)
                elif action == 'shrinkTail':
                    args = [
                        int(bool(picks['idle'])),
                        int(bool(picks.get('allowSpillCold', False))),
                        int(bool(picks.get('injectBindFail', False))),
                        int(bool(picks.get('injectFreeFail', False))),
                        int(bool(picks.get('injectTableFail', False))),
                    ]
                elif action == 'retryBind':
                    args = [picks['slot']]
                elif action == 'expireAgedPages':
                    args = [format_list(sorted(aged_pages(unwrap(states[step_i - 1]['st']), picks['upTo'])))]
                elif action in ('expireStrandedPages', 'toggleOom', 'rest'):
                    args = []
                else:
                    raise RuntimeError(f'unsupported action in trace {label} step {step_i}: {action}')

                exp = [
                    st['allocSegs'], st['retiringSeg'],
                    cnt['Free'], cnt['Active'], cnt['ColdCached'], cnt['Spilling'],
                    grid_cnt, tail_cnt, int(bool(st['pressureCeiling'])),
                ]
                for sl_id in range(num_slots):
                    sl = st['slots'][sl_id]
                    exp.extend([
                        int(bool(sl['active'])),
                        sl['tokenCount'],
                        sl['writtenTokens'],
                        sl['matchedTokens'],
                        sl['canonBlocks'],
                        sl['partialTokens'],
                        format_list(sl['pageIds']),
                        format_list(sl['devPageIds']),
                    ])
                exp.extend(encode_eviction(st))
                exp.extend(encode_store(st))
                arg_str = ' '.join(str(a) for a in args)
                exp_str = ' '.join(str(e) for e in exp)
                lines.append(f'STEP {step_i} {action} {len(args)} {arg_str} | {exp_str}')
            lines.append('ENDTRACE')
    return '\n'.join(lines) + '\n'


def build(source, program, engine, sanitize=True):
    compiler = os.environ.get('CXX', 'g++')
    extra = SANITIZE if sanitize else []
    cmd = [
        compiler, *FLAGS, *extra,
        '-I', str(engine.parent),
        '-I', str(engine),
        '-I', str(engine / 'runtime'),
        '-I', str(HERE),
        str(HERE / source), '-o', str(program),
    ]
    subprocess.run(cmd, check=True)


def run(program, traces_path, scratch_dir):
    wire = encode_traces(traces_path)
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
    parser.add_argument('--traces', type=Path, default=HERE / 'traces.itf.jsonl.gz')
    parser.add_argument('--build', type=Path, help='keep the compiled binary in this folder')
    parser.add_argument('--no-sanitize', action='store_true')
    options = parser.parse_args()

    cache_parent = Path.home() / '.cache'
    cache_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fv-hy41-build.') as build_tmp, \
         tempfile.TemporaryDirectory(prefix='fv-hy41-replay.', dir=cache_parent) as scratch_tmp:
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
