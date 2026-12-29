#!/usr/bin/env python3
"""Require a reproducible MISMATCH for each private change to a production header."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import REPO, build, encode_traces, run

SLOT = 'slot_checkpoints.h'
IO = 'slot_checkpoint_io.h'
PLAN = 'prefill_checkpoints.h'
PAGED = 'paged_slot_state.inc'

# Each tuple is one change. The strict tail bound appears at both levels.
MUTANTS = {
    'drop-keep': (SLOT, ('item->hist.size() > keep', 'item->hist.size() > keep + 256')),
    'duplicate': (SLOT, ('return std::nullopt;\n        if (i < kGeneralCheckpoints)',
                         'return i;\n        if (i < kGeneralCheckpoints)')),
    'lose-base': (SLOT, ('KeptPoint(slot, boundary, tenant, addons)', 'KeptPoint(slot, 0 * boundary, tenant, addons)')),
    'longest-evicted': (SLOT, ('held[i]->hist.size() < held[*victim]->hist.size()',
                               'held[i]->hist.size() > held[*victim]->hist.size()')),
    'grid-reuse': (SLOT, ('held[i]->owner == owner && held[i]->kind == CheckpointKind::Grid',
                          'held[i]->owner != owner && held[i]->kind == CheckpointKind::Grid')),
    'frontier-steal': (SLOT, ('if (!frontier || frontier->owner != owner)',
                              'if (!frontier || frontier->owner == owner)')),
    'no-confirm': (SLOT, ('item->frontier.speculative = false;', 'item->frontier.speculative = true;')),
    'tenant': (SLOT, ('!item || item->tenant != tenant || item->key.size()',
                      '!item || (void(tenant), false) || item->key.size()')),
    'whole': (SLOT, ('(item->key.size() == key.size() && !ResumesWhole(*item)) ||', 'false ||')),
    'wrong-prefix': (SLOT, ('std::equal(item->key.begin(), item->key.end(), key.begin()) && accept(*item)',
                            'accept(*item)')),
    'leak-memset': (IO, ('HIP_OK_CLEANUP(hipFree(device));\n        device = nullptr;', 'device = nullptr;')),
    'stale-image': (IO, ('buffer.saved_bytes = 0;', '(void)buffer.saved_bytes;')),
    'short-span': (IO, ('if (span.bytes > remaining) throw std::runtime_error("snapshot state layout changed");',
                        'if (span.bytes > remaining) return spans;')),
    'trailing': (IO, ('if (remaining) throw std::runtime_error("snapshot state layout changed");', '(void)remaining;')),
    'capacity': (IO, ('if (length > size_t(target_rows))', 'if (false && length > size_t(target_rows))')),
    'source-write': (IO, ('{cache.k, other.k}', '{other.k, cache.k}')),
    'keep-live-ring': (IO, ('buffer.device + offset, span.bytes,\n                            hipMemcpyDeviceToDevice',
                            'buffer.device + offset, span.bytes - (offset == kPleRingBytes),\n'
                            '                            hipMemcpyDeviceToDevice')),
    'history': (IO, ('!std::equal(point.hist.begin(), point.hist.end(), state.hist.begin()))\n'
                     '      throw std::logic_error("slot checkpoint rows',
                     'false)\n      throw std::logic_error("slot checkpoint rows')),
    'kv-layout': (IO, ('buffer.kv_layout != ConversationStateIO::StateKvLayout(state))', 'false)')),
    'restore-flags': (IO, ('state.gdn_lazy = true;', 'state.gdn_lazy = false;')),
    'fence': (IO, ('ApplyRestoredSpans(target, buffer, restore_spans, std::move(hist));\n'
                   '    HIP_OK(hipStreamSynchronize(0));',
                   'ApplyRestoredSpans(target, buffer, restore_spans, std::move(hist));')),
    'fork-ring': (PAGED, ('hipMemcpyAsync(to, from, size_t(kQsaRawSlots) * kQsaRawDim * sizeof(float),',
                          'hipMemcpyAsync(to, from, size_t(kQsaRawSlots) * kQsaRawDim * sizeof(float) - 1,')),
    'fork-oom-late-alloc': (PAGED, ('  std::vector<int> hist(src.hist);\n', ''),
                            ('dst.hist = std::move(hist);', 'dst.hist = src.hist;')),
    'seal-reuse': (PAGED, ('paged_cut_owner_ = nullptr;\n  paged_cut_pos_ = 0;  // one save per launch',
                           '(void)paged_cut_pos_;')),
    'strict-tail': (PLAN, ('prompt_len - min_tail_rows - 1', 'prompt_len - min_tail_rows'),
                    ('plan.prompt_len - plan.min_tail_rows - 1', 'plan.prompt_len - plan.min_tail_rows')),
    'bypass': (PLAN, ('plan.exact_mode || plan.cache_control == "bypass"', 'plan.exact_mode')),
    'exact': (PLAN, ('plan.exact_mode || plan.cache_control == "bypass"', 'plan.cache_control == "bypass"')),
    'periodic-image': (PLAN, ('scan_limit = std::min(end, prompt_limit);', 'scan_limit = raw_window_max;')),
    'image': (PLAN, ('if (start < aligned && aligned < end)', 'if (start < aligned && aligned < end && false)')),
    'inclusive-start': (PLAN, ('plan.range_start + 1, kPrefillCheckpointGrid',
                               'plan.range_start, kPrefillCheckpointGrid')),
    'dedup': (PLAN, ('cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());', '(void)cuts;')),
    'sort': (PLAN, ('std::sort(cuts.begin(), cuts.end());', '(void)cuts;')),
}


def mutate(root, name):
    header, *edits = MUTANTS[name]
    target = root / 'engine/runtime' / header
    text = target.read_text(encoding='utf-8')
    for old, new in edits:
        if old == new or text.count(old) != 1:
            raise ValueError(f'{name}: expected one target in {header}: {old}')
        text = text.replace(old, new, 1)
    target.write_text(text, encoding='utf-8')


def exercise(name, wire, sanitizer):
    with tempfile.TemporaryDirectory(prefix=f'slot-{name}-') as folder:
        root = Path(folder).resolve()
        if root.is_relative_to(REPO):
            raise ValueError('Set TMPDIR to a directory outside this checkout.')
        shutil.copytree(REPO / 'engine', root / 'engine')
        if name != 'control':
            mutate(root, name)
        program = root / 'driver'
        build(root, program, sanitizer)
        result = run(program, wire)
    if name == 'control' and result.returncode == 0 and result.stdout.startswith('PASS '):
        print('control:', result.stdout.strip(), flush=True)
        return True
    if name != 'control' and result.returncode == 0:
        print('SURVIVED', name, flush=True)
        return False
    mismatch = next((s for s in result.stderr.splitlines() if s.startswith('MISMATCH ')), None)
    if name != 'control' and result.returncode == 42 and mismatch:
        print('caught', name, mismatch, flush=True)
        return True
    raise RuntimeError(f'{name}: unexpected exit {result.returncode}\n{result.stderr[-2000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--sanitizer', choices=('none', 'asan'), default='none')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or list(MUTANTS)
    if args.jobs < 1 or set(names) - MUTANTS.keys() or len(names) != len(set(names)):
        parser.error('Use a positive job count and unique names from MUTANTS.')
    wire = encode_traces()
    exercise('control', wire, args.sanitizer)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        caught = sum(pool.map(lambda name: exercise(name, wire, args.sanitizer), names))
    print(f'{caught} of {len(names)} code mutants caught')
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
