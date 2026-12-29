#!/usr/bin/env python3
"""Activate one real Rust fault per process. Require a specific ITF step mismatch."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SERVER = Path('rust/crucible-server/src')
CHAT = Path('rust/crucible-chat/src')
STOP, THINK, GUARD = SERVER / 'stop.rs', CHAT / 'thinking.rs', SERVER / 'thinking_loop.rs'
REPLY, CHOICES = SERVER / 'response.rs', SERVER / 'response/choices.rs'
HANDLER = SERVER / 'handler.rs'
FINISH = 'self.chunk(wire, empty, Some(reason), None, last.as_ref(), true)?;'

# Like pro-waves, compile one private tree. ON selects the single active change.
CHANGES = {
    'leak-stop': (STOP, 'return value[..first].iter().collect();',
                  'return value[..if ON { index + 1 } else { first }].iter().collect();'),
    'drop-tail': (STOP, 'std::mem::take(&mut self.pending).into_iter().collect()',
                  'if ON { self.pending.clear(); } std::mem::take(&mut self.pending).into_iter().collect()'),
    'short-tie': (STOP, 'starts.iter().min()', 'if ON { starts.iter().max() } else { starts.iter().min() }'),
    'forget-border': (STOP, 'count = table[count - 1];\n    }\n    count +',
                      'count = if ON { 0 } else { table[count - 1] };\n    }\n    count +'),
    'late-feed': (STOP, 'if self.stopped {\n            return String::new();',
                  'if self.stopped {\n            return if ON { text.to_string() } else { String::new() };'),
    'release-tag': (THINK, 'let keep = held(&combined, &self.end);',
                    'let keep = if ON { combined.len() } else { held(&combined, &self.end) };'),
    'lose-tag': (THINK, 'self.reason(&text), String::new()', 'self.reason(if ON { "" } else { &text }), String::new()'),
    'overwrite-close': (REPLY, 'self.ids.push(token);',
                        'self.ids.push(token); if ON { if let Some(c) = &mut self.closed { c.tokens += 1; } }'),
    'budget-late': (HANDLER, 'if now_thinking && n >= c.tokens {',
                    'if now_thinking && n >= c.tokens + i64::from(ON) {'),
    # Both comparisons use the same exact cycle threshold (thinking_loop.rs:169,174).
    'loop-early': (GUARD, 'let mut need = None;',
                   'let mut need = None; let min_span = MIN_EXACT_SPAN - usize::from(ON);'),
    'early-narrow': (GUARD, 'if narrow { MIN_NARROW_SPAN } else', 'if narrow { MIN_NARROW_SPAN - usize::from(ON) } else'),
    'early-collapse': (GUARD, 'self.dup_run >= DUP_SUSTAIN', 'self.dup_run >= DUP_SUSTAIN - usize::from(ON)'),
    'shorten-cue': (HANDLER, 'close.len() * 2 > room', '(ON || close.len() * 2 > room)'),
    'watch-answer': (HANDLER, 'was_thinking && now_thinking && self.can_close_thought(request)',
                     '((was_thinking && now_thinking) || (ON && !was_thinking && self.out().closed.is_none())) && self.can_close_thought(request)'),
    'force-overrun': (HANDLER, 'let keep = (request.max_tokens - n).max(0) as usize;',
                      'let keep = (request.max_tokens - n).max(0) as usize + usize::from(ON);'),
    'use-eos': (SERVER / 'sched/backend/submit.rs', 'if request.ignore_eos { &[] } else { &config.stop_ids }',
                'if request.ignore_eos && !ON { &[] } else { &config.stop_ids }'),
    'wrong-index': (CHOICES, 'index: index as i64', 'index: if ON { 0 } else { index as i64 }'),
    'stop-is-length': (REPLY, 'if self.stop_filter.stopped { "stop" } else { upstream }',
                       'if self.stop_filter.stopped { if ON { "length" } else { "stop" } } else { upstream }'),
    'lose-call': (CHAT / 'tools/lenient.rs', 'if calls.is_empty() || limited { reason }',
                  'if ON || calls.is_empty() || limited { reason }'),
    'early-end': (SERVER / 'handler/choices.rs', 'while ends.iter().any(Option::is_none) {',
                  'while ends.iter().any(Option::is_none) && (!ON || ends.iter().all(Option::is_none)) {'),
    'drop-end': (CHOICES, 'self.sse(wire, Value::str("[DONE]"))?;',
                 'if !ON { self.sse(wire, Value::str("[DONE]"))?; }'),
    'omit-usage': (CHOICES, 'usages.iter().map(|usage| int(usage.get("completion_tokens")))',
                   'usages.iter().take(if ON { 1 } else { usages.len() }).map(|usage| int(usage.get("completion_tokens")))'),
    'double-prompt': (CHOICES, '"total_tokens" => prompt + completion',
                      '"total_tokens" => prompt * (if ON { usages.len() as i64 } else { 1 }) + completion'),
    'miss-reasoning': (REPLY, 'self.reasoning_tokens += 1;',
                       'self.reasoning_tokens += i64::from(!ON || self.think.thinking);'),
    'lose-close': (REPLY, '"reasoning_closed_at".into(), Value::Int(c.tokens)',
                   '"reasoning_closed_at".into(), Value::Int(c.tokens + i64::from(ON))'),
    'bypass-owned': (STOP, 'if self.patterns.is_empty() && !self.stopped {',
                     'if (ON || self.patterns.is_empty()) && !self.stopped {'),
    'literal-end': (THINK, 'if token != Some(end_id) {',
                    'if token != Some(end_id) && !(ON && text == self.end) {'),
    'no-room-floor': (THINK, 'if room > 0 {', 'if !ON && room > 0 {'),
    'ignore-disable': (GUARD, 'if self.disabled {', 'if self.disabled && !ON {'),
    'repeat-trigger': (GUARD, 'self.disabled = true;\n                return Some(LoopTrigger { period: p,',
                       'self.disabled = !ON;\n                return Some(LoopTrigger { period: p,'),
    'filter-reasoning': (REPLY, 'self.stop_filter.feed_owned(answer)',
                         'self.stop_filter.feed_owned(if ON { reasoning + &answer } else { answer })'),
    'repeat-tail': (REPLY, 'py_slice_from(&content, self.displayed)',
                    'py_slice_from(&content, if ON { 0 } else { self.displayed })'),
    'after-finish': (REPLY, FINISH, FINISH + ' if ON { self.content(wire, "late", None)?; }'),
    'last-close': (CHOICES, 'else if !details.contains_key(key) {', 'else if ON || !details.contains_key(key) {'),
    'drop-counter': (CHOICES, 'int(details.get(key)) + int(Some(value))',
                     '(if ON { 0 } else { int(details.get(key)) }) + int(Some(value))'),
    'forget-first': (CHOICES, 'choices.push(end.choice);',
                     'if !ON || !usages.is_empty() { choices.push(end.choice); }'),
}


def replace_once(source, old, new, name):
    if source.count(old) != 1:
        raise ValueError(f'{name}: expected one match for {old!r}')
    return source.replace(old, new)


def inject(tree, names):
    for name in names:
        rel, old, replacement = CHANGES[name]
        path = tree / rel
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'{rel} must stay in the private copy')
        source = path.read_text(encoding='utf-8')
        active = f'matches!(std::env::var("RESPONSE_STREAM_MUTANT").as_deref(), Ok("{name}"))'
        new, count = re.subn(r'\bON\b', active, replacement)
        if count != 1:
            raise ValueError(f'{name}: expected one activation switch')
        source = replace_once(source, old, new, name)
        if name == 'loop-early':
            for check in ('span < MIN_EXACT_SPAN', 'else { MIN_EXACT_SPAN }\n            });'):
                source = replace_once(source, check, check.replace('MIN_EXACT_SPAN', 'min_span'), name)
        path.write_text(source, encoding='utf-8')


def replay(tree, name):
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-server', '--test', 'response_stream_model']
    env = {**os.environ, 'RESPONSE_STREAM_MUTANT': name}
    run = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=900, check=False)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
        return None
    mismatch = re.search(r'MISMATCH trace \d+, step \d+: \w+', run.stdout)
    if (name and run.returncode == 101 and mismatch and 'worker did not reach a boundary' not in run.stdout
            and 'test result: FAILED. 0 passed; 1 failed' in run.stdout):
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
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    required = {c['name'][7:] for c in record['checks'] if c['name'].startswith('mutant-')}
    if missing := required - CHANGES.keys():
        raise ValueError(f'Missing code mutants: {sorted(missing)}')
    if args.work.resolve().is_relative_to(ROOT):
        parser.error('Use a scratch directory outside the repository.')
    args.work.mkdir(parents=True, exist_ok=True)
    # Cargo can reuse a path dependency from a different checkout with the same relative path.
    # Keep the instrumented crates out of the caller's fingerprints even with CARGO_TARGET_DIR set.
    parent = Path(os.environ.get('CARGO_TARGET_DIR', args.work)).resolve()
    if parent.is_relative_to(ROOT):
        parent = args.work.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix='response-mutants-', dir=args.work) as work,
          tempfile.TemporaryDirectory(prefix='response-build-', dir=parent) as target):
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        os.environ['CARGO_TARGET_DIR'] = target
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
