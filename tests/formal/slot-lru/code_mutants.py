#!/usr/bin/env python3
"""Inject faults in a private Rust tree. Count only an explicit ITF step mismatch."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SCHED = Path('rust/crucible-server/src/sched')
SLOTS = SCHED / 'slot_lru.rs'
MARKS = SCHED / 'prefix_marks.rs'
ADMIT = SCHED / 'prefix_admission.rs'

# One fault per process. The first 25 names match the model mutants in fv.json.
# A repeated filter implements a single policy in several selection tiers.
CHANGES = {
    'spill-class': (SLOTS, '!s.busy && s.slot_context == slot_context',
                    '!s.busy && s.slot_context >= slot_context && (ON || s.slot_context == slot_context)'),
    'busy-hit': (SLOTS, '!s.busy && s.slot_context',
                 '(!s.busy || (ON && session_key.is_some_and(|key| '
                 'Self::matches_session(s, key, prompt_tokens, prefix_tokens)))) && s.slot_context'),
    'tiny-hit': (SLOTS, 'if entry.cached_tokens > 0 && prompt_tokens > 0',
                 'if !ON && entry.cached_tokens > 0 && prompt_tokens > 0'),
    'ignore-head': (SLOTS, 'if entry.prefix_tokens[..n] != prefix_tokens[..n]',
                    'if !ON && entry.prefix_tokens[..n] != prefix_tokens[..n]'),
    'small-hit': (SLOTS, '(s.cached_tokens, std::cmp::Reverse(s.slot_id))',
                  '(if ON { u64::MAX - s.cached_tokens } else { s.cached_tokens }, std::cmp::Reverse(s.slot_id))'),
    'largest-empty': (SLOTS, '(s.slot_context, s.slot_id)',
                      '(if ON { -s.slot_context } else { s.slot_context }, s.slot_id)'),
    'lose-shield': (SLOTS, '&& eff_idle < 0.0', '&& !ON && eff_idle < 0.0'),
    'newest-hot': (SLOTS, 'b.last_active_at\n                    .total_cmp(&a.last_active_at)',
                   'if ON { a.last_active_at.total_cmp(&b.last_active_at) } '
                   'else { b.last_active_at.total_cmp(&a.last_active_at) }'),
    'lost-eviction': (SLOTS, 'self.stats.evictions += 1;', 'self.stats.evictions += u64::from(!ON);'),
    'leaked-id': (SLOTS, 'entry.active_request_id = None;', 'if !ON { entry.active_request_id = None; }'),
    'late-cancel': (SLOTS, 'if entry.last_outcome == Some(SlotFinishReason::Cancelled)',
                    'if !ON && entry.last_outcome == Some(SlotFinishReason::Cancelled)'),
    'lose-upgrade': (SLOTS, 'let base = if entry.last_outcome ==', 'let base = if !ON && entry.last_outcome =='),
    'stale-head': (MARKS, 'cache.move_index(index, last);', 'if !ON { cache.move_index(index, last); }'),
    'oversize-cache': (MARKS, 'cache.len() > CACHE_ENTRIES {', 'cache.len() > CACHE_ENTRIES + usize::from(ON) {'),
    'digest-length': (MARKS, 'self.digest(&ids[..*count])? == *digest', '(ON || self.digest(&ids[..*count])? == *digest)'),
    'post-boundary': (MARKS, 'if entry.tools_at_system_end {', 'if !ON && entry.tools_at_system_end {'),
    'private-token': (ADMIT, 'Ids::Raw(ids.split_last()?.1)', 'Ids::Raw(if ON { ids } else { ids.split_last()?.1 })'),
    'tenant': (ADMIT, '.any(|key| match (a.payload', '.any(|key| (!ON || *key != "tenant") && match (a.payload'),
    'short-tail': (ADMIT, 'ids.len().saturating_sub(super::batch::SMALL_ROW_CHUNK as usize)',
                   'if ON { ids.len() } else { ids.len().saturating_sub(super::batch::SMALL_ROW_CHUNK as usize) }'),
    'exact-cut': (ADMIT, 'if paged_qwen4 && job.payload', 'if !ON && paged_qwen4 && job.payload'),
    'host-floor': (ADMIT, '256.max(self.prefix_min_cut as i64)', 'if ON { 0 } else { 256.max(self.prefix_min_cut as i64) }'),
    'drop-mark': (ADMIT, 'else if marked >= self.prefix_min_cut {',
                  'else if (!ON || cut > 0) && marked >= self.prefix_min_cut {'),
    'early-peer': (ADMIT, 'if cut > 0', 'if !ON && cut > 0'),
    'late-peer': (ADMIT, 'entry.prefilled < entry.prefix_cut as i64;',
                  'entry.prefilled < entry.prefix_cut as i64 + i64::from(ON);'),
    'forget-peak': (SLOTS, 'entry.cached_tokens.max(prompt_tokens)',
                    'if ON { prompt_tokens } else { entry.cached_tokens.max(prompt_tokens) }'),
    'overwrite-busy': (SLOTS, 'if entry.busy {', 'if !ON && entry.busy {'),
    'lose-progress': (SLOTS, 'entry.cached_tokens.max(total_tokens)',
                      'if ON { total_tokens } else { entry.cached_tokens.max(total_tokens) }'),
    'hot-stats': (SLOTS, 'self.stats.hot_large_evictions += 1;', 'self.stats.hot_large_evictions += u64::from(!ON);'),
    'ignore-choice': (MARKS, 'if request.tool_choice.as_str() ==', 'if !ON && request.tool_choice.as_str() =='),
    'first-only': (MARKS, 'for (count, digest) in &entry.prefixes {',
                   'for (count, digest) in entry.prefixes.iter().take(if ON { 1 } else { usize::MAX }) {'),
    'reject-hit': (MARKS, 'let entry = cache.get(&key).cloned();',
                   'let entry = if ON { None } else { cache.get(&key).cloned() };'),
    'route': (ADMIT, '|| a.thinking_routes() != b.thinking_routes()',
              '|| (!ON && a.thinking_routes() != b.thinking_routes())'),
    'image': (ADMIT, 'images::common_bound(&a, &b, limit.min(left.len()).min(right.len()))',
              'if ON { limit.min(left.len()).min(right.len()) } else { images::common_bound(&a, &b, limit.min(left.len()).min(right.len())) }'),
    'no-bound': (ADMIT, 'let bound = prefix.map_or', 'let bound = prefix.filter(|_| !ON).map_or'),
    'no-upgrade': (ADMIT, '(cut, Some(cut))', '(cut, (!ON).then_some(cut))'),
}
OCCURRENCES = {'spill-class': 3, 'busy-hit': 6, 'small-hit': 2}


def inject(tree, names):
    for name in CHANGES:
        if name not in names:
            continue
        rel, old, replacement = CHANGES[name]
        path = tree / rel
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'{rel} must stay in the private copy')
        source = path.read_text(encoding='utf-8')
        expected = OCCURRENCES.get(name, 1)
        if source.count(old) != expected or 'ON' not in replacement:
            raise ValueError(f'{name}: expected {expected} matches in {rel}')
        active = f'(std::env::var("SLOT_LRU_MUTANT").as_deref() == Ok("{name}"))'
        path.write_text(source.replace(old, re.sub(r'\bON\b', active, replacement)), encoding='utf-8')


def replay(tree, name):
    env = {**os.environ, 'SLOT_LRU_MUTANT': name}
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-server', '--test', 'slot_lru_model']
    run = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=900, check=False)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
        return None
    mismatch = re.search(r'MISMATCH trace \d+, step \d+: \w+', run.stdout)
    if name and run.returncode == 101 and mismatch and 'test result: FAILED. 0 passed; 1 failed' in run.stdout:
        return mismatch[0]
    raise RuntimeError(f'{name or "control"}: unexpected replay exit {run.returncode}\n{run.stdout[-3500:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--work', type=Path, default=Path.home() / '.cache')
    args = parser.parse_args()
    names = args.names or list(CHANGES)
    if len(names) != len(set(names)) or set(names) - CHANGES.keys():
        parser.error(f'Specify unique names from {list(CHANGES)}')
    if args.work.resolve().is_relative_to(ROOT):
        parser.error('Use a scratch directory outside the repository.')
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='slot-lru-mutants-', dir=args.work) as work:
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        os.environ.setdefault('CARGO_TARGET_DIR', str(Path(work) / 'target'))
        os.environ.setdefault('CARGO_BUILD_JOBS', '4')
        inject(tree, names)
        replay(tree, '')
        print('Control passed', flush=True)
        survivors = []
        for name in names:
            failure = replay(tree, name)
            print(name, failure or 'SURVIVED', flush=True)
            if not failure:
                survivors.append(name)
    print(f'{len(names) - len(survivors)} of {len(names)} code mutants caught')
    if survivors:
        raise SystemExit(f'Survivors: {survivors}')


if __name__ == '__main__':
    main()
