#!/usr/bin/env python3
"""Check one change at a time against the Rust replay in a private copy of the tree."""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SERVER = Path('rust/crucible-server/src')
CHAT = Path('rust/crucible-chat/src')
SCHED = SERVER / 'sched'
ADMIT = SCHED / 'batch/admit.rs'
EVENTS = SCHED / 'batch/events.rs'
ADMISSION = {
    'overbook': (SCHED / 'admission.rs', 'queue_full || over_limit', 'queue_full'),
    'missing-debit': (ADMIT, '!self.waiting.iter().any(|waiting| Arc::ptr_eq(waiting, job))', 'false'),
    'lost-slot': (ADMIT, 'self.free_contexts.push(entry.slot_context);', ''),
    'keep-on-close': (EVENTS, 'self.forget_job(&entry.job);', 'self.waiting.push_back(entry.job.clone());'),
    'ignore-builder': (SCHED / 'admission.rs', 'state.pending.saturating_add(state.reserved)', 'state.pending'),
    'refuse-continuation': (SCHED / 'batch_backend.rs', 'Reservation::for_continuation(shared, ids.len() as i64)?',
                           'Reservation::new(shared, ids.len() as i64)?'),
}
RETRY = SERVER / 'handler/retry.rs'
STREAM = CHAT / 'tools/stream.rs'
SERVICE = SERVER / 'service.rs'
SUCCESS = 'end.called() && !probe.fell_back()'
FLOOR = 'request.max_tokens - (kept.len() as i64) < RETRY_ROOM_FLOOR'
CALL = 'self.retry_tool_call(request, prompt_ids, options, &event, first)?'
DROP = 'self.entry(id)?.job.drop_implicit_constraint()'
TOOL = {
    'ignore-buffer': (STREAM, 'buffer.names.contains(&self.name)', 'false'),
    'no-close-delta': (STREAM, 'deltas.push(self.calls[index].delta(index));', ''),
    'guard-eager': (SERVER / 'response.rs', 'self.call_parts += deltas.len();', ''),
    'guard-off': (SERVICE, 'self.opt.tool_loop_guard', 'true'),
    'guard-exact': (SERVICE, '!request.ignore_eos && !exact_mode()', '!request.ignore_eos'),
    'late-trigger': (SERVER / 'tool_loop.rs', 'span(period) >= MIN_SPAN.max(MIN_CYCLES * period)',
                     'span(period) > MIN_SPAN.max(MIN_CYCLES * period)'),
    'no-cancel': (SERVER / 'handler/tool_loop.rs', 'job.cancel();', ''),
    'no-close': (ADMIT, 'self.release(request_id)?;', ''),
    'retry-disabled': (SERVER / 'response/retry.rs', 'service.opt.tool_call_retry', 'true'),
    'retry-answered': (SERVER / 'response/retry.rs', '!self.fell_back() || self.answered', '!self.fell_back()'),
    'bypass-prior': (RETRY, '!self.out().only_a_failed_call(end)',
                     '!self.out().only_a_failed_call(end) && !(self.out().looped && self.service.opt.tool_call_retry)'),
    'retry-short': (RETRY, FLOOR, FLOOR + ' - 1'),
    'skip-floor': (RETRY, FLOOR, FLOOR.replace(' < ', ' <= ')),
    'retry-length': (RETRY, 'event.get("finish_reason").and_then(Value::as_str) == Some("stop")', 'true'),
    'skip-loop': (RETRY, 'self.out().looped', 'false'),
    'retry-again': (SERVER / 'handler.rs', CALL, f'match {CALL} {{ None => {CALL}, ok => ok }}'),
    'leak-probe': (RETRY, 'CompletionResponse::quiet(service, request, prompt_ids, &mut self.wire, kept)?',
                   'CompletionResponse::resumed(service, request, prompt_ids, &mut self.wire, kept)?'),
    'accept-bad': (RETRY, SUCCESS, 'true'),
    'discard-valid': (RETRY, SUCCESS, 'false'),
    'probe-not-cancelled': (RETRY, 'job.cancel();', ''),
    'keep-grammar': (ADMIT, 'if dropped { resumed_payload.without_constraint() } else { resumed_payload }', 'resumed_payload'),
    'ignore-strict': (EVENTS, DROP, f'{DROP} || true'),
    'ignore-pool': (EVENTS, 'str_of(&event, "error") == Some(constraint::DEAD_END_TEXT)', 'true'),
    'defect-implicit-503': (EVENTS, DROP, 'false'),
    'defect-header-before-499': (SERVER / 'response.rs', 'self.configure_tool_stream();', ''),
    'wrong-finish': (SERVER / 'response/tool_loop.rs', '*reason = "length".into();', '*reason = "stop".into();'),
    'repeat-thought': (SERVER / 'response/retry.rs', 'output.token(wire, service, *id, Value::Null)?;',
                       'output.muted = false; output.token(wire, service, *id, Value::Null)?;'),
}


def replay(tree, test, name):
    argv = ['cargo', 'test', '--locked', '--offline', '-p', 'crucible-server', '--lib', test]
    if lock := os.getenv('FV_CARGO_LOCK'):
        argv = ['flock', lock, *argv]
    env = {**os.environ, 'FV_MUTANT': name}
    result = subprocess.run(argv, cwd=tree / 'rust', env=env, capture_output=True, text=True, timeout=1800, check=False)
    output = result.stdout + result.stderr
    verdict = re.search(r'test result: (\w+)\. (\d+) passed; (\d+) failed', output)
    if not verdict or result.returncode not in (0, 101):
        raise SystemExit(f'Build or runner error: {output[-3000:]}')
    status, passed, failed = verdict.groups()
    if name and status == 'FAILED' and int(failed) and result.returncode == 101:
        detail = output.partition(' panicked at ')[2].splitlines()
        return ' '.join(detail[:2])[:200]
    if not name and status == 'ok' and int(passed) and result.returncode == 0:
        return f'{passed} passed'
    raise SystemExit(f'Unexpected replay result: {output[-1500:]}')


def instrument(tree, changes, names):
    # Compile the alternatives together. Each test process selects one replacement or the original code.
    sites = {}
    for name in names:
        file, old, new = changes[name]
        sites.setdefault((file, old), []).append((name, new))
    files = {}
    for (file, old), variants in sites.items():
        path = tree / file
        original = path.read_text()
        if original.count(old) != 1:
            raise SystemExit(f'Expected one match for {old!r} in {file}, got {original.count(old)}')
        choices = old
        for name, new in variants:
            active = f'std::env::var("FV_MUTANT").as_deref() == Ok("{name}")'
            choices = f'if {active} {{ {new} }} else {{ {choices} }}'
        replacement = choices if old.endswith(';') else f'({choices})'
        start = original.index(old)
        files.setdefault(path, []).append((start, start + len(old), replacement))
    for path, edits in files.items():
        text = path.read_text()
        limit = len(text)
        for start, end, replacement in sorted(edits, reverse=True):
            if end > limit:
                raise SystemExit(f'Overlapping changes in {path}')
            text = text[:start] + replacement + text[end:]
            limit = start
        path.write_text(text)


def verify(tree, test, changes, names):
    instrument(tree, changes, names)
    print('baseline:', replay(tree, test, ''), flush=True)
    missed = []
    for name in names:
        try:
            print(f'caught {name}: {replay(tree, test, name)}', flush=True)
        except SystemExit as error:
            print(f'check failed: {name}: {error}', flush=True)
            missed.append(name)
    if missed:
        raise SystemExit(f'Failed checks: {missed}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    changes = ADMISSION if args.admission else TOOL
    test = 'replay_admission_traces' if args.admission else 'replay_tool_loop_traces'
    names = args.names or list(changes)
    if not names or set(names) - changes.keys():
        parser.error(f'Choose from {list(changes)}')
    cache = Path.home() / '.cache'
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='replay-mutants-', dir=cache) as work:
        os.environ.setdefault('CARGO_TARGET_DIR', str(Path(work) / 'target'))
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        verify(tree, test, changes, names)


if __name__ == '__main__':
    main()
