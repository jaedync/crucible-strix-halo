#!/usr/bin/env python3
"""Change the handler in a private copy of the tree, one change at a time, and show that the replay fails.

Usage: python3 -I tests/formal/http-reply-ownership/code_mutants.py [--work FOLDER] [NAME ...]
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SERVER = Path('rust/crucible-server/src')
HANDLER, RESPONSE = SERVER / 'handler.rs', SERVER / 'response.rs'
WAITING = SERVER / 'handler/waiting.rs'
REGISTRY, SERVICE = SERVER / 'active_requests.rs', SERVER / 'service.rs'
CANCEL = 'job.cancel();'
STOP_JOB = 'if !ON { job.cancel(); }'
REMOVE = 'lock(&self.registry.entries).remove(&self.entry.id);'
SETTLE = 'self.tracked.settle()?;'
DONE = 'self.sse(wire, Value::str("[DONE]"))?;'
CHECK = 'self.tracked.check()?;'
GONE = 'if self.wire.conn.client_gone() {\n            return Err(Fail::Gone("ConnectionResetError"));'
ERROR = 'self.wire.sse(&error_body(error))?;'
DROP = 'self.registry.cancel(self.entry.id);'

# file, a context that the file has one time, the text in it, its replacement. ON is true in the process of this change.
CHANGES = {
    'head-before-grammar': (
        HANDLER, 'if requested(&request).is_none() {\n            let mut output = self.output.take()',
        'if requested', 'if ON || requested'),
    'head-twice': (
        RESPONSE, 'if !self.request.stream || self.headers_sent {', 'self.headers_sent', '(self.headers_sent && !ON)'),
    'json-in-stream': (HANDLER, 'let started = started || self.output', 'started ||', '!ON &&'),
    'last-resort-json': (
        HANDLER,
        'let failure = ApiError::status("The server could not process the request.", 500);\n        if !self.wire.response_started {\n            let body',
        'if !',
        'if ON || !',
    ),
    'early-keepalive': (
        WAITING, 'if output.headers_sent {\n            self.wire.write_sse(KEEPALIVE)', 'if ', 'if ON || '),
    'head-before-rows': (WAITING, '&& at.prefilled > 0)', 'at.prefilled > 0', '(ON || at.prefilled > 0)'),
    'silent-prefill': (WAITING, 'requested(&output.request).is_none() || opened()', 'opened()', '(!ON && opened())'),
    'deaf-to-cancel': (WAITING, f'fn idle(&mut self) -> Res<()> {{\n        {CHECK}', CHECK, f'if !ON {{ {CHECK} }}'),
    'deaf-to-leave': (WAITING, GONE + '\n        }\n        self.keepalive(', 'if ', 'if !ON && '),
    'silent-stream-error': (HANDLER, ERROR, ERROR, f'if !ON {{ {ERROR} }}'),
    'no-done': (RESPONSE, DONE + '\n        wire.close', DONE, f'if !ON {{ {DONE} }}'),
    'no-settle': (
        HANDLER, SETTLE + '\n        self.log_turn(cap.as_ref(), loop_guard_armed', SETTLE, f'if !ON {{ {SETTLE} }}'),
    'entry-stays': (REGISTRY, REMOVE, REMOVE, f'if !ON {{ {REMOVE} }}'),
    'settle-ignores-cancel': (REGISTRY, '!self.entry.is_cancelled()\n', '!', 'ON || !'),
    'cancel-forgotten': (HANDLER, 'Err(fail) if cancelled =>', 'cancelled', 'cancelled && !ON'),
    'late-job-runs-on': (REGISTRY, 'if self.is_cancelled() {\n            job.cancel();', CANCEL, STOP_JOB),
    'jobs-run-on': (
        HANDLER, CANCEL + '\n        }\n        self.tracked.finish();', CANCEL, STOP_JOB),
    'entry-outlives-panic': (REGISTRY, DROP, DROP, f'if !ON {{ {DROP} }}'),
    'place-kept': (
        SERVICE,
        'impl Drop for ClientPermit<\'_> {\n    fn drop(&mut self) {\n        self.service.release_key(&self.key);',
        'self.service.release_key(&self.key);',
        'if !ON { self.service.release_key(&self.key); }',
    ),
    'one-place-more': (
        SERVICE, 'if open >= self.opt.max_requests_per_client {', 'client {', 'client + i64::from(ON) {'),
}


def replay(tree, name):
    argv = ['cargo', 'test', '--locked', '--offline', '-p', 'crucible-server', '--test', 'http_reply_ownership_model']
    env = {**os.environ, 'FV_MUTANT': name}
    result = subprocess.run(argv, cwd=tree / 'rust', env=env, capture_output=True, text=True, timeout=1800, check=False)
    output = result.stdout + result.stderr
    verdict = re.search(r'test result: (\w+)\. (\d+) passed; (\d+) failed', output)
    if not verdict:
        raise SystemExit(f'Build or runner error: {output[-3000:]}')
    if verdict[1] == 'ok' and int(verdict[2]):
        return ''
    where = re.search(r'trace \d+, step \d+', output)
    reason = re.search(r'panicked at rust/[^\n]*\n([^\n]*)|panicked at crucible[^\n]*\n([^\n]*)', output)
    return f'{where[0] if where else "no trace"}: {next(filter(None, reason.groups()), "") if reason else ""}'[:160]


def change(tree, names):
    # All changes are in one build. FV_MUTANT selects one of them in each test process.
    for name in names:
        file, context, old, new = CHANGES[name]
        path = tree / file
        text = path.read_text()
        if text.count(context) != 1 or context.count(old) != 1:
            raise SystemExit(f'{name}: expected one match in {file}, got {text.count(context)}')
        active = f'(std::env::var("FV_MUTANT").as_deref() == Ok("{name}"))'
        path.write_text(text.replace(context, context.replace(old, re.sub(r'\bON\b', active, new))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path.home() / '.cache', help='the folder of the private copy')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or list(CHANGES)
    if set(names) - CHANGES.keys():
        parser.error(f'Choose from {list(CHANGES)}')
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='reply-mutants-', dir=args.work) as work:
        os.environ.setdefault('CARGO_TARGET_DIR', str(Path(work) / 'target'))
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        change(tree, names)
        if failure := replay(tree, ''):
            raise SystemExit(f'The replay fails without a change: {failure}')
        print('no change: the replay passes', flush=True)
        missed = [name for name in names if not report(name, replay(tree, name))]
    if missed:
        raise SystemExit(f'Not caught: {missed}')


def report(name, failure):
    print(f'caught {name}: {failure}' if failure else f'NOT CAUGHT {name}', flush=True)
    return failure


if __name__ == '__main__':
    main()
