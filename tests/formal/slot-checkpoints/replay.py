#!/usr/bin/env python3
"""Replay the at-sync ITF corpus against the four production checkpoint headers."""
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


def slot_fields(slot):
    yield from (slot[k] for k in ('n', 'origin', 'lazy', 'f', 'r', 'lo', 'hi', 'k', 'v'))
    for i in range(3):
        point, image = slot['points'][i], slot['images'][i]
        yield from (point[k] for k in ('n', 'kind', 'owner', 'speculative'))
        yield from (image[k] for k in ('n', 'valid', 'f', 'r', 't'))


def encode_state(state, label, step, family, previous):
    picks = state['mbt::nondetPicks']
    action = state['mbt::actionTaken']
    if step == 0:
        event = dict(op='begin', id=0, arg=0)
        if action != 'init' or picks['scenario'] != dict(tag='Some', value=family):
            raise ValueError(f'{label}: invalid initialization')
    else:
        if action != 'step' or picks['request']['tag'] != 'Some' or state['prior'] != previous:
            raise ValueError(f'{label}:{step}: invalid transition or prior state')
        event = picks['request']['value']
    if state['family'] != family or state['event'] != event or event['id'] not in (0, 1):
        raise ValueError(f'{label}:{step}: inconsistent input')
    result = state['result']
    world = result['w']
    fields = [label, step, family, event['op'], event['id'], event['arg'],
              result['status'], result['idx'], len(result['cuts']), *result['cuts'],
              world['live'], world['seal'], world['cut'], world['host']]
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


def cpu_declarations(root):
    # These host definitions share files with GPU-only kernels. Compile the
    # original text, including the real fatal macros and Reset implementation.
    def section(path, start, end):
        text = (root / 'engine' / path).read_text(encoding='utf-8')
        if text.count(start) != 1:
            raise ValueError(f'{path}: expected one {start!r}')
        offset = text.index(start)
        return text[offset:text.index(end, offset) + len(end)] + '\n'

    seq = 'runtime/sequence_state.h'
    return ''.join([
        section('gfx1151/common.h', '#ifndef HIP_OK\n', '#endif'),
        section('gfx1151/common.h', '#ifndef HIP_OK_CLEANUP', '#endif'),
        'namespace crucible {\n',
        section('exl3/plans.h', 'template <typename T>\nT* Zeros(', '\n}'),
        section('layers/ops.h', 'struct QsaCache {', '\n};'),
        section('layers/ops.h', 'constexpr int kPend = ', ';'),
        'struct QsaUnifiedKvSlab {\n',
        section('runtime/qsa_kv_slab.h', '  static int TrunkQsaIndex(', '\n  }'),
        '};\n',
        section(seq, 'struct SequenceState {', 'return fixed_slab_.bytes; }'),
        section(seq, '  RopeMode rope_mode = ', ';'),
        section(seq, '  static size_t PendBytes()', '}'),
        section(seq, '  std::vector<DeviceSpan> FixedSpans()', '\n  }'),
        section(seq, '  void Reset() {', '\n  }'),
        '};\n}\n',
    ])


def build(root, program, sanitizer='asan'):
    flags = ['-std=c++20', '-O0', '-g1', '-Wall', '-Wextra', '-Werror', '-pthread', '-UNDEBUG',
             '-DCRUCIBLE_DEBUG_NONFINITE=2']
    if sanitizer == 'asan':
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-fno-omit-frame-pointer', '-no-pie']
    elif sanitizer != 'none':
        raise ValueError(sanitizer)
    (program.parent / 'slot_cpu.inc').write_text(cpu_declarations(root), encoding='utf-8')
    subprocess.run([os.environ.get('CXX', 'g++'), *flags, '-I', str(root), '-I', str(program.parent),
                    str(HERE / 'replay_driver.cpp'), str(root / 'engine/runtime/addon_pipeline.cc'),
                    '-o', str(program)], check=True)


def run(program, wire):
    env = dict(os.environ, CRUCIBLE_EXACT='0', CRUCIBLE_PAGED_CUT='1', ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    return subprocess.run([str(program)], input=wire, text=True, capture_output=True, env=env,
                          check=False, timeout=240)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=TRACES)
    parser.add_argument('--sanitizer', choices=('asan', 'none'), default='asan')
    args = parser.parse_args()
    wire = encode_traces(args.traces)
    with tempfile.TemporaryDirectory(prefix='slot-replay-') as scratch:
        program = Path(scratch) / 'driver'
        build(REPO, program, args.sanitizer)
        result = run(program, wire)
    sys.stdout.write(result.stdout)
    for line in result.stderr.splitlines():
        if not line.startswith(('HIP error injected at ', 'paged cut buffer: ')):
            print(line, file=sys.stderr)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
