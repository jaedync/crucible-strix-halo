#!/usr/bin/env python3
"""Replay the at-sync ITF corpus against the unmodified speculative decoder headers."""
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

# CPU shim replacing only engine/runtime/sampling_shortlist.h (which contains a HIP
# kernel launch). Every production serve/ and other runtime/ header compiles unmodified.
SAMPLING_SHORTLIST_SHIM = r'''#pragma once
#include "../model/flashnext/geometry.h"
#include "sampling.h"
#include "sampling_penalty.h"
#include <optional>
#include <span>
#include <vector>

namespace crucible::sampling {
constexpr int kShortlistLimit = 1024;
struct Shortlist {
  unsigned count = 0;
  int ids[kShortlistLimit]{};
  float values[kShortlistLimit]{};
};
template <bool GatherMinP = false>
inline std::vector<Shortlist> CollectShortlists(const float*, int, std::span<const int> peaks,
                                                const Options&, uint64_t, Shortlist*) {
  return std::vector<Shortlist>(peaks.size());
}
inline std::optional<int> ShortlistDraw(const Shortlist&, const Options&, uint64_t) {
  return std::nullopt;
}
}  // namespace crucible::sampling
'''


def unwrap(obj):
    if '#bigint' in obj:
        return int(obj['#bigint'])
    if '#map' in obj:
        return dict(obj['#map'])
    if '#set' in obj:
        return sorted(obj['#set'])
    return obj


def emit_list(values):
    return [len(values), *values]


def slot_fields(slot):
    out = [
        slot['active'], slot['reqId'], slot['promptLen'], slot['cursor'], slot['firstDone'],
        slot['trunkLen'], slot['remaining'], slot['lastToken'],
        slot['spec'], slot['lookup'], slot['mtpPrefix'], slot['sampled'], slot['grammar'],
        slot['dflash'], slot['tenant'],
        slot['mpos'], slot['origin'], slot['mtpStart'], slot['cached'],
        slot['haveCarry'], slot['continued'], slot['mtpOff'], slot['needsReset'],
        slot['restarts'], slot['replay'], slot['lead'], slot['carryRow'],
        *emit_list(slot['ctoks']), *emit_list(slot['stkRows']),
        slot['proposed'], slot['accepted'], slot['steps'], slot['flushes'], slot['lookupProposed'],
        slot['held']['valid'], slot['held']['length'], slot['held']['origin'],
        slot['closed']['valid'], slot['closed']['mpos'], *emit_list(slot['closed']['ctoks']),
        slot['closed']['full'], slot['restoredCarry'],
        slot['dflashEnd'], slot['dflashValid'],
        slot['devMtpLen'], slot['devMtpLastRow'], slot['devMtpGap'], slot['devMtpDup'],
        slot['forkStaleHeld'],
    ]
    return out


def encode_state(state, label, step, family, previous):
    picks = state['mbt::nondetPicks']
    action = state['mbt::actionTaken']
    if step == 0:
        event = dict(op='begin', slot=0, arg=0)
        if action != 'init' or picks['scenario'] != dict(tag='Some', value=family):
            raise ValueError(f'{label}: invalid initialization')
    else:
        if action != 'step' or picks['request']['tag'] != 'Some' or state['prior'] != previous:
            raise ValueError(f'{label}:{step}: invalid transition or prior state')
        event = picks['request']['value']
    if state['family'] != family or state['event'] != event or event['slot'] not in (0, 1):
        raise ValueError(f'{label}:{step}: inconsistent input')
    result = state['result']
    world = result['w']
    report = result['r']
    qh = report['queriedHeld']
    fields = [
        label, step, family, event['op'], event['slot'], event['arg'],
        report['status'], report['depth'], report['cap'], report['accepted'],
        report['base'], report['truncLen'], report['overlapped'], report['emittedLen'],
        report['parityOk'], report['draftsOk'],
        qh['valid'], qh['length'], qh['origin'],
        report['dfSoloCommit'], report['dfDrained'], report['lookupUsed'],
        report['didLead'], report['consumed'], report['mtpCalled'],
        world['dflashEngine'], world['draftLead'], world['leadOwner'],
        world['draftCommits'], world['done'],
    ]
    for i in range(2):
        fields.extend(slot_fields(world['slots'][i]))
    return ' '.join(str(int(x)) if isinstance(x, bool) else str(x) for x in fields)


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


def stage_overlay(source_root, overlay_root):
    """Create a symlink overlay so only sampling_shortlist.h is shimmed for CPU g++."""
    eng_src = source_root / 'engine'
    eng_dst = overlay_root / 'engine'
    eng_dst.mkdir(parents=True, exist_ok=True)
    for child in eng_src.iterdir():
        if child.name in ('serve', 'runtime'):
            sub_dst = eng_dst / child.name
            sub_dst.mkdir(parents=True, exist_ok=True)
            for item in child.iterdir():
                if child.name == 'runtime' and item.name == 'sampling_shortlist.h':
                    (sub_dst / item.name).write_text(SAMPLING_SHORTLIST_SHIM, encoding='utf-8')
                else:
                    (sub_dst / item.name).symlink_to(item.resolve())
        else:
            (eng_dst / child.name).symlink_to(child.resolve())


def cpu_declarations(source_root):
    """Extract pure host HIP_OK macros and DFlash selection helpers from source headers."""
    def section(rel, start, end):
        text = (source_root / 'engine' / rel).read_text(encoding='utf-8')
        if text.count(start) != 1:
            raise ValueError(f'{rel}: expected one {start!r}')
        off = text.index(start)
        return text[off:text.index(end, off) + len(end)] + '\n'

    return ''.join([
        section('gfx1151/common.h', '#ifndef HIP_OK\n', '#endif'),
        section('gfx1151/common.h', '#ifndef HIP_OK_CLEANUP', '#endif'),
        'namespace crucible::qwen4 {\n',
        'inline constexpr int kDFlashMaxProposals = 15;\n',
        section('runtime/qwen4_dflash2.h', 'struct DFlashSelection {', '\n};\n'),
        section('runtime/qwen4_dflash2.h', 'struct DFlashCommitSpan {', '};\n'),
        section('runtime/qwen4_dflash2.h', 'inline constexpr int kDFlashHalf =', '\n}'),
        '}\n',
    ])


def build(source_root, program, sanitizer='asan'):
    flags = [
        '-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Werror', '-pthread', '-UNDEBUG',
        '-DQWEN4_MODEL_TARGET',
    ]
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer', '-no-pie']
    elif sanitizer != 'none':
        raise ValueError(sanitizer)
    overlay = program.parent / 'overlay'
    stage_overlay(source_root, overlay)
    (program.parent / 'spec_cpu.inc').write_text(cpu_declarations(source_root), encoding='utf-8')
    subprocess.run(
        [
            os.environ.get('CXX', 'g++'), *flags,
            '-I', str(overlay), '-I', str(program.parent),
            str(HERE / 'replay_driver.cpp'),
            str(source_root / 'engine/runtime/addon_pipeline.cc'),
            '-o', str(program),
        ],
        check=True,
    )


def run(program, wire):
    env = dict(
        os.environ,
        CRUCIBLE_EXACT='0',
        CRUCIBLE_SPEC_SPAN='8',
        ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
        UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',
    )
    return subprocess.run(
        [str(program)], input=wire, text=True, capture_output=True, env=env, check=False, timeout=240
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=TRACES)
    parser.add_argument('--sanitizer', choices=('asan', 'none'), default='asan')
    args = parser.parse_args()
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='spec-decoder-replay-') as scratch:
        program = Path(scratch) / 'driver'
        build(REPO, program, args.sanitizer)
        result = run(program, wire)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
