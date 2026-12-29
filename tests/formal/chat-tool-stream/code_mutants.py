#!/usr/bin/env python3
"""Inject faults in a private Rust tree. Count only an explicit ITF step mismatch."""
import argparse
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CHAT = Path('rust/crucible-chat/src')
SUITE = Path('tests/formal/chat-tool-stream')
M = CHAT / 'muse_glimmer.rs'
G = CHAT / 'glm5next.rs'
HS = CHAT / 'tools/hy4_stream.rs'
HF = CHAT / 'tools/hy4_frame.rs'
HY = CHAT / 'tools/hy4.rs'
OUT = CHAT / 'tools/output.rs'
STREAM = CHAT / 'tools/stream.rs'
THINK = CHAT / 'thinking.rs'
REPLAY = Path('rust/crucible-chat/tests/chat_tool_stream_model.rs')
FRAME = CHAT / 'tools/frame.rs'

# Compile the switches together, then activate exactly one per Cargo process.
CHANGES = {
    'drop-prefix': (OUT, "self.pending = combined[combined.len() - keep..].to_string();",
                    "if ON { self.pending.clear(); } else { self.pending = combined[combined.len() - keep..].to_string(); }"),
    'leak-open': (OUT, "delta.push_str(&combined[..marker]);",
                  "delta.push_str(&combined[..marker + if ON { START.len() } else { 0 }]);"),
    'drop-tail': (G, "tail.content.push_str(&remaining);",
                  "if !ON { tail.content.push_str(&remaining); }"),
    'retain-prose': (OUT, "let keep = self.held(&combined);",
                     "let keep = if ON && self.flavor == Flavor::Hy4 { combined.len() } else { self.held(&combined) };"),
    'wrong-index': (HS, "Value::Int(self.calls.len() as i64 - 1)",
                    "Value::Int(self.calls.len() as i64 - i64::from(!ON))"),
    'one-call': (G, "match parse_unschematized_call(body) {",
                 "if ON && !self.tool_calls.is_empty() { return; } match parse_unschematized_call(body) {"),
    'duplicate-key': (M, "if args.contains_key(&key) {",
                      "if !ON && args.contains_key(&key) {"),
    'duplicate-name': (M, "if name.is_some() {",
                       "if !ON && name.is_some() {"),
    'first-close': (M, "|| is_atem_sibling_boundary(text, first_close) {",
                    "|| ON || is_atem_sibling_boundary(text, first_close) {"),
    'merge-sibling': (M, "is_atem_param_open(tail) || tail.starts_with(ATEM_INVOKE_CLOSE)",
                      "(!ON && is_atem_param_open(tail)) || tail.starts_with(ATEM_INVOKE_CLOSE)"),
    'merge-invoke': (M, "tail.starts_with(ATEM_INVOKE_CLOSE) || tail.starts_with(ATEM_CALLS_CLOSE)",
                     "(!ON && tail.starts_with(ATEM_INVOKE_CLOSE)) || tail.starts_with(ATEM_CALLS_CLOSE)"),
    'merge-wrapper': (M, "|| tail.starts_with(ATEM_CALLS_CLOSE)",
                      "|| (!ON && tail.starts_with(ATEM_CALLS_CLOSE))"),
    'first-only': (M, "if spans_atem_boundary(text, first_close, jend) {",
                   "if !ON && spans_atem_boundary(text, first_close, jend) {"),
    'accept-gap': (M, "wrapped && calls.is_empty() {",
                   "wrapped && (ON || calls.is_empty()) {"),
    'ban-preamble': (M, "} else if wrapped &&",
                     "} else if !ON && wrapped &&"),
    'stop-ignored': (M, "if self.ignore_eos {\n            &[EOM_TOKEN",
                     "if !ON && self.ignore_eos {\n            &[EOM_TOKEN"),
    'keep-id': (G, "self.buf.push_str(trimmed);",
                "self.buf.push_str(if ON { text } else { trimmed });"),
    'no-inject': (M, "self.buf.push_str(tag);",
                  "if !ON { self.buf.push_str(tag); }"),
    'stop-in-call': (G, "let stop = if self.ignore_eos {",
                     "let stop = if !ON && self.ignore_eos {"),
    'wrong-recipient': (M, "ParserState::Reasoning\n                }",
                        "if ON { ParserState::Content } else { ParserState::Reasoning }\n                }"),
    'skip-thought': (G, "self.state = ParserState::Thinking;",
                     "if !ON { self.state = ParserState::Thinking; }"),
    'lost-escape': (FRAME, "if escaped {",
                    "if escaped && !ON {"),
    'raw-json': (HF, "if raw {",
                 "if raw || ON {"),
    'run-truncated': (M, "if truncated {\n                            self.malformed",
                      "if !ON && truncated {\n                            self.malformed"),
    'skip-eof': (M, "match parse_atem_with_schema(&remaining, self.definitions.as_deref()) {",
                 "match if ON { Err(UNTERMINATED_CALL.into()) } else { parse_atem_with_schema(&remaining, self.definitions.as_deref()) } {"),
    'empty-open': (G, "self.malformed.push(\"unterminated <tool_call> block at end of generation\".into());",
                   "if !ON { self.malformed.push(\"unterminated <tool_call> block at end of generation\".into()); }"),
    'cut-stop': (OUT, "if started { \"length\".into() }",
                 "if !ON && started { \"length\".into() }"),
    'glm-repeat': (G, "if args.contains_key(k) {",
                   "if !ON && args.contains_key(k) {"),
    'keep-pending': (HY, "let pending = std::mem::take(&mut self.pending);",
                     "let pending = if ON { self.pending.clone() } else { std::mem::take(&mut self.pending) };"),
    'repeat-tail': (M, "let mut tail_tool_calls = Vec::new();",
                    "let mut tail_tool_calls = if ON && self.finish_reason.is_some() { self.tool_calls.clone() } else { Vec::new() };"),
    'resume': (G, "self.state = ParserState::Stopped;\n            let reason",
               "self.state = if ON { ParserState::Content } else { ParserState::Stopped };\n            let reason"),
    'wrong-brace': (STREAM, "self.send(deltas, &piece);\n        self.pos += end",
                    "if !ON { self.send(deltas, &piece); }\n        self.pos += end"),
    'lost-string': (STREAM, "self.send(deltas, &piece[1..piece.len() - 1]);",
                    "if !ON { self.send(deltas, &piece[1..piece.len() - 1]); }"),
    'skip-call': (STREAM, "if stripped.starts_with(START) {",
                  "if !ON && stripped.starts_with(START) {"),
    'skip-hy-key': (HS, "if key.is_empty() || self.keys.contains(key) {",
                    "if ON || key.is_empty() || self.keys.contains(key) {"),
    'drop-hy-value': (HS, "self.send(deltas, &piece[1..piece.len() - 1]);",
                      "if !ON { self.send(deltas, &piece[1..piece.len() - 1]); }"),
    'hy-open-block': (HF, "if text[pos..].starts_with(CALLS_END) {",
                      "if !ON && text[pos..].starts_with(CALLS_END) {"),
    'early-outer': (FRAME, "match strict_end(text, start + START.len(), definitions, b)? {",
                    "if ON { return Ok(text[start..].find(END).map_or(Scan::Open, |at| Scan::At(start + at))); } match strict_end(text, start + START.len(), definitions, b)? {"),
    'drop-json': (G, "return if eof || arg.next_arg.advance(body, body.len())",
                  "return if ON || eof || arg.next_arg.advance(body, body.len())"),
    'pad-name': (HS, "let end = text.len() - held_suffix(rest, &TAGS);",
                 "if ON && pystr::len(pystr::lstrip(&text[self.call_start..])) > LONGEST + "
                 "self.definitions.keys().map(|name| pystr::len(name)).max().unwrap_or(0) { return Err(ToolError::Stopped); } "
                 "let end = text.len() - held_suffix(rest, &TAGS);"),
    'pad-cut': (OUT, "let started = self.streamed_calls_started();",
                "let started = self.streamed_calls_started() && (!ON || self.flavor != Flavor::Hy4 || "
                "text.contains(super::hy4::CALL_END));"),
    'rescan-spaces': (STREAM, "self.pos = text.len() - stripped.len();",
                      "if !ON || !stripped.is_empty() { self.pos = text.len() - stripped.len(); }"),
    'rescan-hy4': (HS, "self.pos = text.len() - stripped.len();",
                   "if !ON || !stripped.is_empty() { self.pos = text.len() - stripped.len(); }"),
    'keep-fallback': (OUT, "self.pending.clear();\n                // Deltas of a call",
                      "if !ON { self.pending.clear(); }\n                // Deltas of a call"),
    'repeat-xml': (OUT, "if let Some(done) = self.finished.as_deref() {",
                   "if let Some(done) = self.finished.as_deref().filter(|_| !ON || !self.streamed_calls_started()) {"),
    'fresh-id': (OUT, "return done.clone().map(|(message, why)| (message, Vec::new(), why));",
                 "if ON && !self.streamed_calls_started() && self.stream.as_ref().is_some_and(|s| s.stopped) && !self.fallback { "
                 "return self.finish_once(reason).map(|(m, _, w)| (m, Vec::new(), w)); } "
                 "return done.clone().map(|(message, why)| (message, Vec::new(), why));"),
    'reopen-xml': (OUT, "if self.finished.is_some() {\n            return Ok(String::new());",
                   "if !ON && self.finished.is_some() {\n            return Ok(String::new());"),
    'reopen-tail': (OUT, "if self.finished.is_some() {\n            return Ok(());",
                    "if !ON && self.finished.is_some() {\n            return Ok(());"),
    'reopen-argument': (OUT, "stream.close();", "if !ON { stream.close(); }"),
    'reopen-thought': (THINK, "if self.closed {", "if self.closed && (!ON || !self.thinking) {"),
    'reopen-answer': (THINK, "if self.closed ", "if self.closed && (!ON || self.thinking) "),
    'stop-before-body': (M, "if let Some((pos, tag)) = find_earliest(&self.buf, tags) {",
                         "if let Some((pos, tag)) = find_earliest(&self.buf, tags).filter(|_| !ON) {"),
}


def inject(tree, names):
    # Some switches share a predicate. Apply them in declaration order even for a selected subset.
    for name, (rel, old, replacement) in CHANGES.items():
        if name not in names:
            continue
        path = tree / rel
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'{rel} must stay in the private copy')
        source = path.read_text(encoding='utf-8')
        if source.count(old) != 1 or 'ON' not in replacement:
            raise ValueError(f'{name}: expected one match in {rel}')
        active = f'matches!(std::env::var("CHAT_TOOL_STREAM_MUTANT").as_deref(), Ok("{name}"))'
        path.write_text(source.replace(old, re.sub(r'\bON\b', active, replacement)), encoding='utf-8')


def add_meters(tree):
    """Measure the live cursor in the private copy without moving it."""
    for rel, function, family in [(STREAM, 'between', 'Q'), (HS, 'tag_ahead', 'H')]:
        path = tree / rel
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'{rel} must stay in the private copy')
        source = path.read_text(encoding='utf-8')
        start = source.index(f'fn {function}(')
        marker = 'let stripped = pystr::lstrip(rest);'
        pos = source.index(marker, start) + len(marker)
        if pos > source.index('\n    }', start):
            raise ValueError(f'Expected lstrip inside {function}')
        meter = ('\n        if self.state == State::Between && !rest.is_empty() && stripped.is_empty()'
                 '\n            && std::env::var("CHAT_TOOL_STREAM_MUTANT").as_deref() == Ok("") {'
                 f'\n            eprintln!("BETWEEN {family} {{}}", rest.len());\n        }}')
        path.write_text(source[:pos] + meter + source[pos:], encoding='utf-8')

    # Compare each modeled hold with the actual position in the private build only.
    stream = tree / STREAM
    replay = tree / REPLAY
    if not replay.resolve().is_relative_to(tree.resolve()):
        raise ValueError(f'{REPLAY} must stay in the private copy')
    marker = 'assert_eq!(s.a.gap.n(), 0, "{at} unconsumed spaces");'
    source = replay.read_text(encoding='utf-8')
    if source.count(marker) != 1:
        raise ValueError('Expected one between-call check')
    probe = ('if !s.a.stopped { assert_eq!(p.stream.as_ref().unwrap().probe_pos(), '
             'text.len() - hold.len(), "{at} between-call cursor"); }')
    replay.write_text(source.replace(marker, marker + probe), encoding='utf-8')
    with stream.open('a', encoding='utf-8') as file:
        file.write('\nimpl ToolCallStream { pub fn probe_pos(&self) -> usize { self.pos } }\n')


def check_meters(output):
    # Fresh parsers at each single cut must not count as one cumulative run.
    for family in ('Q', 'H'):
        runs = re.findall(rf'BEGIN SCALARS {family}(.*?)END SCALARS {family}', output, re.DOTALL)
        if len(runs) != 1:
            raise RuntimeError(f'{family}: expected one scalar feed sequence')
        sizes = [int(n) for n in re.findall(rf'BETWEEN {family} (\d+)', runs[0])]
        if sizes != [1] * 24:
            raise RuntimeError(f'{family}: missing between-call scan witness: {sizes}')
        print(f'{family}: 24 space feeds scanned one byte each ({sum(sizes)} in total)')


def replay(tree, name):
    env = {**os.environ, 'CHAT_TOOL_STREAM_MUTANT': name}
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-chat', '--test', 'chat_tool_stream_model']
    if not name:
        cmd.extend(['--', '--nocapture'])
    with subprocess.Popen(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True) as child:
        try:
            output, _ = child.communicate(timeout=60 if name else 900)
        except subprocess.TimeoutExpired:
            # Cargo can leave the test binary running if only the parent receives the signal.
            os.killpg(child.pid, signal.SIGKILL)
            child.communicate()
            raise
        run = subprocess.CompletedProcess(cmd, child.returncode, output)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
        if not name:
            check_meters(run.stdout)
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
    work = args.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error('Use a scratch directory outside the repository.')
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='chat-mutants-', dir=work) as scratch:
        tree = Path(scratch) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'target', 'build', '__pycache__')
        for path in (Path('rust'), SUITE):
            shutil.copytree(ROOT / path, tree / path, symlinks=True, ignore=ignore)
        # Keep the compiled switches separate from the normal replay binary.
        target = Path(os.environ.get('CARGO_TARGET_DIR', scratch)).resolve()
        if target.is_relative_to(ROOT):
            parser.error('Use a Cargo target outside the repository.')
        os.environ['CARGO_TARGET_DIR'] = str(target / 'chat-mutants')
        os.environ.setdefault('CARGO_BUILD_JOBS', '4')
        add_meters(tree)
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
