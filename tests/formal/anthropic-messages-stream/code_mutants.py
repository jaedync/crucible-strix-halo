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
MESSAGES = SERVER / 'messages_api.rs'
REQUEST = SERVER / 'anthropic.rs'
HANDLER = SERVER / 'handler.rs'
CANCEL = SERVER / 'handler/requests.rs'
TOOLS = Path('rust/crucible-chat/src/tools/stream.rs')
CLOSE = ('if let Some(sink) = self.output.as_mut().and_then(|out| out.sink.as_mut()) '
         '{ sink.fault_close(&mut self.wire)?; }')

# One instrumented copy, one active switch per process, as in response-stream.
CHANGES = {
    'no-ping': (MESSAGES, 'wire.event("ping",',
        'if ON { return Ok(()); } wire.event("ping",'),
    'restart': (MESSAGES, 'if self.started {',
        'if self.started && !ON {'),
    'early-headers': (HANDLER, 'if requested(&request).is_none() {\n            let mut output',
        'if ON || requested(&request).is_none() {\n            let mut output'),
    'skip-index': (MESSAGES, 'self.count += 1;',
        'self.count += if ON { 2 } else { 1 };'),
    'overlap': (MESSAGES, 'self.close_block(wire)?;\n        let index',
        'if !ON { self.close_block(wire)?; }\n        let index'),
    'wrong-index': (MESSAGES, '"index" => index, "delta" => delta',
        '"index" => index + i64::from(ON), "delta" => delta'),
    'no-signature': (MESSAGES, 'if kind == BlockKind::Thinking {',
        'if !ON && kind == BlockKind::Thinking {'),
    'open-at-delta': (MESSAGES, 'self.close_block(wire)?;\n        let (reason',
        'if !ON { self.close_block(wire)?; }\n        let (reason'),
    'reveal-stream': (MESSAGES, 'if self.omit_thinking { Value::str("") }',
        'if !ON && self.omit_thinking { Value::str("") }'),
    'reveal-json': (MESSAGES, 'if self.omit_thinking { "" }',
        'if !ON && self.omit_thinking { "" }'),
    'lose-arg': (MESSAGES, '} else {\n                        self.delta(\n                            wire,',
        '} else if !(ON && arguments.as_str() == Some("a.py")) {\n                        self.delta(\n                            wire,'),
    'early-input': (MESSAGES, '(!self.buffered_tools.is_empty()).then_some',
        '(!ON && !self.buffered_tools.is_empty()).then_some'),
    'no-stop': (MESSAGES, 'wire.event("message_stop",',
        'if ON { return Ok(()); } wire.event("message_stop",'),
    'error-type': (MESSAGES, '503 => Some("overloaded_error")',
        '503 => if ON { None } else { Some("overloaded_error") }'),
    'cancel-status': (CANCEL, '"The request was cancelled.", CLIENT_CLOSED_REQUEST',
        '"The request was cancelled.", if ON { 503 } else { CLIENT_CLOSED_REQUEST }'),
    'drop-error': (HANDLER, 'Err(Fail::Gone(_)) => {\n                self.wire.close_connection',
        'Err(Fail::Gone(_)) => {\n                if ON { self.send_api_error(ApiError::status("The engine request failed.", 503), started); }\n                self.wire.close_connection'),
    'start-cache': (MESSAGES, 'match turn.get("opened_cached")',
        'match turn.get(if ON { "cached_tokens" } else { "opened_cached" })'),
    'start-output': (MESSAGES, 'usage_counts(out.prompt_count, cached, 0)',
        'usage_counts(out.prompt_count, cached, i64::from(ON))'),
    'drop-usage': (MESSAGES, 'self.counts = counts.clone();',
        'if !ON { self.counts = counts.clone(); }'),
    'double-cache': (MESSAGES, '"input_tokens" => prompt - cached',
        '"input_tokens" => if ON { prompt } else { prompt - cached }'),
    'tool-reason': (MESSAGES, 'Some("tool_calls") => "tool_use"',
        'Some("tool_calls") => if ON { "end_turn" } else { "tool_use" }'),
    'leak-match': (MESSAGES, 'Some(matched) if reason.as_str() == Some("stop")',
        'Some(matched) if ON || reason.as_str() == Some("stop")'),
    'no-match': (MESSAGES, '("stop_sequence", Value::Str(matched.clone()))',
        '("stop_sequence", if ON { Value::Null } else { Value::Str(matched.clone()) })'),
    'limit-reason': (MESSAGES, 'Some("length") => "max_tokens"',
        'Some("length") => if ON { "end_turn" } else { "max_tokens" }'),
    'eos-reason': (MESSAGES, '_ => "end_turn",',
        '_ => if ON { "max_tokens" } else { "end_turn" },'),
    'late-forced': (HANDLER, 'if self.out().stopped() {\n                break;',
        'if !ON && self.out().stopped() {\n                break;'),
    'json-reason': (MESSAGES, 'stop_fields(choice.get("finish_reason").unwrap_or(&null), out)',
        'stop_fields(if ON { &null } else { choice.get("finish_reason").unwrap_or(&null) }, out)'),
    'json-text': (MESSAGES, 'Part::Text(text) => dict! {"type" => "text", "text" => text},',
        'Part::Text(text) => if ON { continue } else { dict! {"type" => "text", "text" => text} },'),
    'close-on-drop': (HANDLER, 'Err(Fail::Gone(_)) => {',
        'Err(Fail::Gone(_)) => { if ON { ' + CLOSE + ' }'),
    'close-on-error': (HANDLER, 'let outcome = match result {',
        'if ON && (cancelled || matches!(&result, Err(Fail::Api(_)))) { ' + CLOSE + ' } let outcome = match result {'),
    'early-block': (TOOLS, 'deltas.truncate(before);',
        'if ON && self.calls.len() != calls { return; } deltas.truncate(before);'),
    'omit-block': (MESSAGES, 'delta.get("reasoning_content").filter(|v| v.truthy())',
        'delta.get("reasoning_content").filter(|v| v.truthy() && !(ON && self.omit_thinking))'),
    'history-text': (REQUEST, 'text.push_str(&text_of(&block)?);',
        'if !ON { text.push_str(&text_of(&block)?); }'),
    'history-thought': (REQUEST, 'reasoning.push_str(thinking);',
        'if !ON { reasoning.push_str(thinking); }'),
    'empty-thought': (REQUEST, 'any_reasoning = true;',
        'any_reasoning = !ON || !thinking.is_empty();'),
    'signature-field': (REQUEST, 'block_fields(&block, &["thinking", "signature"])?;',
        'if ON { block_fields(&block, &["thinking"])?; } else { block_fields(&block, &["thinking", "signature"])?; }'),
    'direct-caller': (REQUEST, 'd.len() == 1 && kind_is(v, "direct")',
        '!ON && d.len() == 1 && kind_is(v, "direct")'),
    'history-id': (REQUEST, 'calls.push(Value::Dict(dict! {"id" => id,',
        'calls.push(Value::Dict(dict! {"id" => if ON { "" } else { id.as_str() },'),
    'history-name': (REQUEST, 'let name = block.get("name").cloned()',
        'let name = block.get(if ON { "type" } else { "name" }).cloned()'),
    'history-input': (REQUEST, '"arguments" => arguments}}));',
        '"arguments" => if ON { "{}" } else { arguments.as_str() }}}));'),
    'history-null': (REQUEST, 'if any_text || calls.is_empty()',
        'if ON || any_text || calls.is_empty()'),
    'history-role': (REQUEST, 'let mut message = dict! {"role" => "assistant",',
        'let mut message = dict! {"role" => if ON { "user" } else { "assistant" },'),
    'history-order': (REQUEST, 'message.insert("tool_calls".into(), Value::List(calls));',
        'if ON { calls.reverse(); } message.insert("tool_calls".into(), Value::List(calls));'),
    'user-text': (REQUEST, 'parts.push(text_part(text_of(&block)?));',
        'parts.push(text_part(if ON { String::new() } else { text_of(&block)? }));'),
    'system-role': (REQUEST, 'messages.push(Value::Dict(dict! {"role" => "system", "content" => system_content(system)?}));',
        'if !ON { messages.push(Value::Dict(dict! {"role" => "system", "content" => system_content(system)?})); }'),
    'request-model': (REQUEST, 'result.insert("model".into(), model.clone());',
        'if !ON { result.insert("model".into(), model.clone()); }'),
    'tool-name': (REQUEST, '"name" => tool.get("name").cloned()',
        '"name" => tool.get(if ON { "type" } else { "name" }).cloned()'),
    'tool-description': (REQUEST, 'function.insert("description".into(), description.clone());',
        'if !ON { function.insert("description".into(), description.clone()); }'),
    'tool-schema': (REQUEST, 'let parameters = tool\n            .get("input_schema")',
        'let parameters = tool\n            .get(if ON { "parameters" } else { "input_schema" })'),
    'tool-strict': (REQUEST, 'function.insert("strict".into(), strict.clone());',
        'function.insert("strict".into(), if ON { Value::Bool(false) } else { strict.clone() });'),
    'parallel': (REQUEST, 'Value::Bool(!disable)',
        'Value::Bool(if ON { *disable } else { !disable })'),
    'choice': (REQUEST, 'result.insert("tool_choice".into(), choice);',
        'if !ON { result.insert("tool_choice".into(), choice); }'),
    'budget': (REQUEST, 'crate::api::sampling::insert(body, "max_thinking_tokens", budget)?;',
        'if !ON { crate::api::sampling::insert(body, "max_thinking_tokens", budget)?; }'),
    'thinking-switch': (REQUEST, 'Value::Bool(!str_is(thinking.get("type"), "disabled"))',
        'Value::Bool(!ON && !str_is(thinking.get("type"), "disabled"))'),
    'thinking-display': (REQUEST, 'Some("summarized" | "omitted")',
        'Some("summarized") | Some("omitted") if !ON || display.as_str() != Some("omitted")'),
    'max-tokens': (REQUEST, 'result.insert("max_tokens".into(), max_tokens.clone());',
        'if !ON { result.insert("max_tokens".into(), max_tokens.clone()); }'),
    'stop-list': (REQUEST, 'if stops.as_list().is_none() ||',
        'if (!ON && stops.as_list().is_none()) ||'),
    'stop-empty': (REQUEST, 'crate::stop::validate_stop_with_max(Some(stops), MAX_STOP_SEQUENCES).is_err()',
        '(!ON && crate::stop::validate_stop_with_max(Some(stops), MAX_STOP_SEQUENCES).is_err())'),
    'stop-copy': (REQUEST, 'result.insert("stop".into(), stops.clone());',
        'if !ON { result.insert("stop".into(), stops.clone()); }'),
    'stream-copy': (REQUEST, 'result.insert("stream".into(), stream.clone());',
        'if !ON { result.insert("stream".into(), stream.clone()); }'),
}


# Keep the same fault active in both projections or at both ends of a buffered call.
ALSO = {
    'omit-block': (MESSAGES, 'let Some(thought) = message.get("reasoning_content")',
        'if ON && self.omit_thinking { return (blocks, 0); } let Some(thought) = message.get("reasoning_content")'),
    'early-block': (TOOLS, 'deltas.push(self.calls[index].delta(index));', '''if ON {
        let mut function = Dict::new();
        function.insert("arguments".into(), Value::str(&self.calls[index].sent));
        let mut item = Dict::new();
        item.insert("index".into(), Value::Int(index as i64));
        item.insert("function".into(), Value::Dict(function));
        deltas.push(tool_calls_delta(item));
    } else { deltas.push(self.calls[index].delta(index)); }'''),
}


def replace_once(source, old, new, name):
    if source.count(old) != 1:
        raise ValueError(f'{name}: expected one match for {old!r}')
    return source.replace(old, new)


def patch(tree, name, rel, old, new):
    path = tree / rel
    if not path.resolve().is_relative_to(tree.resolve()):
        raise ValueError(f'{rel} must stay in the private copy')
    source = path.read_text(encoding='utf-8')
    path.write_text(replace_once(source, old, new, name), encoding='utf-8')


def inject(tree, names):
    # Only the temporary copy exposes the private close operation to the handler.
    if {'close-on-drop', 'close-on-error'}.intersection(names):
        trait = 'pub trait Sink: Send {'
        impl = 'impl Sink for MessagesSink {'
        patch(tree, 'close hook', SERVER / 'wire.rs', trait,
              trait + ' fn fault_close(&mut self, _: &mut Wire) -> Res<()> { Ok(()) }')
        patch(tree, 'close hook', MESSAGES, impl,
              impl + ' fn fault_close(&mut self, w: &mut Wire) -> Res<()> { self.close_block(w) }')
    for name in names:
        active = f'matches!(std::env::var("MESSAGES_STREAM_MUTANT").as_deref(), Ok("{name}"))'
        for changes in (CHANGES, ALSO):
            if name not in changes:
                continue
            rel, old, replacement = changes[name]
            new, count = re.subn(r'\bON\b', active, replacement)
            if count != 1:
                raise ValueError(f'{name}: expected one activation switch')
            patch(tree, name, rel, old, new)


def replay(tree, name):
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-server', '--test', 'anthropic_messages_stream_model',
           '--', '--exact', 'replay::replay_anthropic_messages_stream']
    env = {**os.environ, 'MESSAGES_STREAM_MUTANT': name}
    run = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=900, check=False)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
        return None
    mismatch = re.search(r'MISMATCH trace \d+, step \d+: stream=(?:true|false) \w+ [^\n:]+', run.stdout)
    if (name and run.returncode == 101 and mismatch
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
    with (tempfile.TemporaryDirectory(prefix='messages-mutants-', dir=args.work) as work,
          tempfile.TemporaryDirectory(prefix='messages-build-', dir=parent) as target):
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules', '.test-scratch', '__pycache__')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        os.environ['CARGO_TARGET_DIR'] = target
        os.environ.setdefault('CARGO_BUILD_JOBS', '2')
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
