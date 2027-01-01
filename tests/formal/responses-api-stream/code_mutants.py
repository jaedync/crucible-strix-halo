#!/usr/bin/env python3
"""Activate one real Rust fault per process. Require a mismatch at a specific ITF step or in a named parity test."""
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
API = SERVER / 'responses_api.rs'
RESPONSE = SERVER / 'response.rs'
HANDLER = SERVER / 'handler.rs'
CANCEL = SERVER / 'handler/requests.rs'

# One instrumented copy, one active switch per process, as in anthropic-messages-stream.
CHANGES = {
    'skip-number': (API, 'sequence.fetch_add(1, Ordering::SeqCst);',
        'sequence.fetch_add(if ON { 2 } else { 1 }, Ordering::SeqCst);'),
    'restart-error': (API, 'emit_sequenced(sequence, |sequence_number| {',
        'let zero = AtomicI64::new(0); emit_sequenced(if ON { &zero } else { sequence }, |sequence_number| {'),
    'restart': (API, 'if self.start_stage == StartStage::NotStarted {',
        'if ON || self.start_stage == StartStage::NotStarted {'),
    'no-progress': (API, 'if self.start_stage == StartStage::Created {',
        'if !ON && self.start_stage == StartStage::Created {'),
    'early-headers': (HANDLER, 'if requested(&request).is_none() {\n            let mut output',
        'if ON || requested(&request).is_none() {\n            let mut output'),
    'wrong-index': (API, '"response.output_item.added", dict! {"output_index" => index,',
        '"response.output_item.added", dict! {"output_index" => index + usize::from(ON),'),
    'no-part': (API, 'if let Some(part) = part {',
        'if let Some(part) = part.filter(|_| !ON) {'),
    'no-part-done': (API, 'emit_sequenced(&self.sequence, |sequence_number| {',
        'if ON && event_type == "response.content_part.done" { return Ok(()); } '
        'emit_sequenced(&self.sequence, |sequence_number| {'),
    'open-text': (API, 'if !same_open {\n                        self.close_non_call(wire)?;',
        'if !same_open {\n                        if !ON { self.close_non_call(wire)?; }'),
    'split-item': (API, 'if let Some(state) = active.filter(|&s| self',
        'if let Some(state) = active.filter(|&s| !ON && self'),
    'last-delta': (API, 'self.states[state].text.push_str(delta);',
        'if ON { self.states[state].text.clear(); } self.states[state].text.push_str(delta);'),
    'early-done': (API, 'self.states.iter().position(|s| s.stage != Stage::Closed)',
        'self.states.iter().position(|s| if ON { matches!(s.stage, Stage::Pending(_)) } else { s.stage != Stage::Closed })'),
    'open-end': (API, 'if !self.states[state].is_open() {\n                continue;',
        'if ON || !self.states[state].is_open() {\n                continue;'),
    'terminal-event': (API, 'status: "incomplete", event: "response.incomplete"',
        'status: "incomplete", event: if ON { "response.completed" } else { "response.incomplete" }'),
    'stale-output': (API, 'self.items[index] = Value::Dict(done.clone());',
        'if !ON { self.items[index] = Value::Dict(done.clone()); }'),
    'late-thought': (RESPONSE, 'if !self.request.stream && at != 0',
        'if !ON && !self.request.stream && at != 0'),
    'strip-thought': (API, 'out.reasoning.as_deref().filter(|thought| !thought.is_empty())',
        'out.reasoning.as_deref().filter(|thought| !ON && !thought.is_empty())'),
    'cut-call': (API, '!(kind == Kind::FunctionCall && outcome.whole_calls)',
        '(ON || !(kind == Kind::FunctionCall && outcome.whole_calls))'),
    'blank-thought': (RESPONSE, 'if reasoning.is_empty() {\n            return;',
        'if !ON && reasoning.is_empty() {\n            return;'),
    'every-item': (API, 'let cut = is_last &&',
        'let cut = (ON || is_last) &&'),
    'json-status': (API, 'item_done_status(kind, arguments, i == last_index, outcome)',
        'item_done_status(kind, arguments, !ON && i == last_index, outcome)'),
    'json-filter': (RESPONSE, 'view.reasoning_sites = std::mem::take(&mut self.reasoning_sites);',
        'view.reasoning_sites = std::mem::take(&mut self.reasoning_sites); '
        'view.streamed_tool_fallback |= ON && self.tools.as_ref().is_some_and(|t| t.fallback);'),
    'limit-reason': (API, 'let reason = if max_tokens {',
        'let reason = if max_tokens && !ON {'),
    'complete-cut': (API, 'else if out.streamed_tool_fallback || length || finish_reason == Some("content_filter") {',
        'else if !ON && (out.streamed_tool_fallback || length || finish_reason == Some("content_filter")) {'),
    'lose-argument': (API, 'if self.states[state].is_open() {\n                        self.delta(',
        'if self.states[state].is_open() && !(ON && arguments == "a.py") {\n                        self.delta('),
    'drop-usage': (API, 'self.counts = counts.clone();',
        'if !ON { self.counts = counts.clone(); }'),
    'lose-reasoning': (API, 'get(&details("completion_tokens_details"), "reasoning_tokens")',
        'get(&details("completion_tokens_details"), if ON { "" } else { "reasoning_tokens" })'),
    'lose-cache': (API, 'get(&details("prompt_tokens_details"), "cached_tokens")',
        'get(&details("prompt_tokens_details"), if ON { "" } else { "cached_tokens" })'),
    'silent-error': (API, 'let fallback = if error.status >= 500 {',
        'if ON { return Ok(()); } let fallback = if error.status >= 500 {'),
    'cancel-status': (CANCEL, '"The request was cancelled.", CLIENT_CLOSED_REQUEST',
        '"The request was cancelled.", if ON { 503 } else { CLIENT_CLOSED_REQUEST }'),
    'drop-error': (HANDLER, 'Err(Fail::Gone(_)) => {\n                self.wire.close_connection',
        'Err(Fail::Gone(_)) => {\n                if ON { self.send_api_error(ApiError::status('
        '"The engine request failed.", 503), started); }\n                self.wire.close_connection'),
    'accept-state': (API, 'if !absent(body.get(field)) {\n            return Err(fail(\n                format!("{field} is not',
        'if !ON && !absent(body.get(field)) {\n            return Err(fail(\n                format!("{field} is not'),
    'leak-entry': (HANDLER, 'self.tracked.settle()?;\n        self.log_turn(cap.as_ref(),',
        'if !ON { self.tracked.settle()?; }\n        self.log_turn(cap.as_ref(),'),
    # Changes of the wire that the model does not see.
    'accept-store': (API, 'if !absent(value) && !value.is_some_and(|v| py_eq(v, &Value::Bool(false))) {',
        'if !ON && !absent(value) && !value.is_some_and(|v| py_eq(v, &Value::Bool(false))) {'),
    'accept-truncation': (API, 'if !absent(truncation) &&',
        'if !ON && !absent(truncation) &&'),
    'echo-store': (API, '"store" => false,',
        '"store" => ON,'),
    'part-id': (API, 'dict! {"item_id" => item_id, "output_index" => index, "content_index" => 0, "part" => part},\n            )?;\n        }',
        'dict! {"item_id" => if ON { Value::str(&self.id) } else { item_id }, "output_index" => index, "content_index" => 0, "part" => part},\n            )?;\n        }'),
    'done-id': (API, 'let item_id = or_null(item.get("id"));\n        let first_part',
        'let item_id = if ON { Value::Str(new_id("msg_")) } else { or_null(item.get("id")) };\n        let first_part'),
    'json-order': (API, 'let last_index = output.len().saturating_sub(1);',
        'if ON { output.reverse(); } let last_index = output.len().saturating_sub(1);'),
}
# Changes that the traces do not reach, with the differential test that must catch each one.
TAIL = 'self.add_native_reasoning(&tail, at);\n            (reasoning + &tail, answer, Some(native))\n        } else if '
PARITY = {
    'late-text': ((RESPONSE, '.first().filter(|_| waits)', '.first().filter(|_| waits && !ON)'),
        'a_call_that_waits_for_the_end_keeps_its_place'),
    'held-parts': ((RESPONSE, 'usize::from(held)', 'usize::from(held && !ON)'),
        'the_loop_guard_reads_a_buffered_call_the_same_in_both_formats'),
    'cut-nemochonk': ((RESPONSE, 'self.add_native_reasoning(&reasoning, self.text.len());\n            (reasoning',
        'if !ON { self.add_native_reasoning(&reasoning, self.text.len()); }\n            (reasoning'),
        'held_text_at_the_token_limit_stays_in_its_item'),
    'cut-inkling': ((RESPONSE, TAIL + 'self.muse_glimmer', 'if !ON { ' + TAIL.replace(';', '; }', 1) + 'self.muse_glimmer'),
        'held_text_at_the_token_limit_stays_in_its_item'),
    'cut-muse': ((RESPONSE, TAIL + 'let (Some', 'if !ON { ' + TAIL.replace(';', '; }', 1) + 'let (Some'),
        'held_text_at_the_token_limit_stays_in_its_item'),
}
CHANGES |= {name: change for name, (change, _) in PARITY.items()}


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
        active = f'matches!(std::env::var("RESPONSES_STREAM_MUTANT").as_deref(), Ok("{name}"))'
        new, count = re.subn(r'\bON\b', active, replacement)
        if count != 1:
            raise ValueError(f'{name}: expected one activation switch')
        path.write_text(replace_once(path.read_text(encoding='utf-8'), old, new, name), encoding='utf-8')


def cargo_test(tree, name, parity=None):
    target, test = ('responses_parity', parity) if parity else (
        'responses_api_stream_model', 'replay::replay_responses_api_stream')
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-server', '--test', target, '--', '--exact', test]
    env = {**os.environ, 'RESPONSES_STREAM_MUTANT': name}
    run = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=1800, check=False)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
        return None
    place = (r'panicked at crucible-server/tests/responses_parity\.rs:\d+' if parity
             else r'MISMATCH trace \d+, step \d+: stream=(?:true|false) \w+ [^\n:]+')
    mismatch = re.search(place, run.stdout)
    if (name and run.returncode == 101 and mismatch
            and 'test result: FAILED. 0 passed; 1 failed' in run.stdout):
        return mismatch[0]
    raise RuntimeError(f'{name or "control"}: unexpected test exit {run.returncode}\n{run.stdout[-3500:]}')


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
    with (tempfile.TemporaryDirectory(prefix='responses-mutants-', dir=args.work) as work,
          tempfile.TemporaryDirectory(prefix='responses-build-', dir=parent) as target):
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules', '.test-scratch', '__pycache__')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        os.environ['CARGO_TARGET_DIR'] = target
        os.environ.setdefault('CARGO_BUILD_JOBS', '2')
        inject(tree, names)
        for parity in [None, *sorted({PARITY[name][1] for name in names if name in PARITY})]:
            cargo_test(tree, '', parity)
        print('Control passed', flush=True)
        missed = []
        for name in names:
            try:
                failure = cargo_test(tree, name, PARITY[name][1] if name in PARITY else None)
            except RuntimeError as error:
                print(error, flush=True)
                failure = None
            print(name, failure or 'NOT CAUGHT', flush=True)
            if not failure:
                missed.append(name)
    print(f'{len(names) - len(missed)} of {len(names)} code mutants caught')
    if missed:
        raise SystemExit(f'Not caught: {missed}')


if __name__ == '__main__':
    main()
