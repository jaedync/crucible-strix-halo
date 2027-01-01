#!/usr/bin/env python3
"""Change the listener in a private copy of the tree, one change at a time, and show that a test fails.

Usage: python3 -I tests/formal/http-listener-conn/code_mutants.py [--work FOLDER] [NAME ...]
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
LISTENER, CONN, WAITING = SERVER / 'listener.rs', SERVER / 'conn.rs', SERVER / 'handler/waiting.rs'
HANDLER, REQUESTS, BATCH = SERVER / 'handler.rs', SERVER / 'handler/requests.rs', SERVER / 'sched/batch_backend.rs'
REPLAY = 'the_listener_follows_the_connection_model'
# The replay first: it ties the model to the code. The others see what one thread at a time cannot show.
TESTS = [
    ('lib', ['--lib'], REPLAY),
    ('lib', ['--lib'], 'listener::'),
    # The replay has its own backend, so the submission check of the real queue has its own tests.
    ('lib', ['--lib'], 'cancelled_submission_'),
    # One thread at a time cannot put a deadline between the key check and the end of the body.
    ('lib', ['--lib'], 'cut_connection::'),
    ('accept_fd_limit', ['--test', 'accept_fd_limit'], ''),
]
WAKE = 'self.cv.notify_all();'
RELEASE = 'self.server.slots.release();'
PLACE = 'self.server.waiters.release();'
LEAVE = 'self.server.slots.leave(self.ticket);'
KEYED = 'unkeyed.keyed(id);'
SLEEP = 'std::thread::sleep(Duration::from_millis(POLL_MS as u64));'
REARM = 'self.deadlines.watch(id, shared, t.read_deadline_seconds);'
CUT_LATER = '''if ON {
            let late: Vec<Arc<TcpStream>> = {
                let mut map = self.map.lock().unwrap();
                let ids: Vec<u64> = map.iter().filter(|(_, (d, _))| *d <= now).map(|(k, _)| *k).collect();
                ids.into_iter().filter_map(|k| map.remove(&k).map(|(_, s)| s)).collect()
            };
            late.iter().for_each(|s| cut(s));
            return;
        }
        '''
LIMIT_CUTS_LATER = '''if ON {
            let late: Vec<Arc<TcpStream>> = items.iter().filter(|i| drop.contains(&i.0)).map(|i| i.3.clone()).collect();
            items.retain(|i| !drop.contains(&i.0));
            items.push((id, address, now, stream.clone()));
            std::mem::drop(items);
            late.iter().for_each(|s| cut(s));
            return late;
        }
        '''
SPLIT = '''
        let state = if ON {
            drop(state);
            None
        } else {
            Some(state)
        };'''

# file, a context that the file has one time, the text in it, its replacement. ON is true in the process of this change.
CHANGES = {
    'later-connection-first': (
        LISTENER, 'let open = state.free > state.line.len();', 'state.line.len()',
        'if ON { 0 } else { state.line.len() }'),
    'any-waiter-takes': (LISTENER, 'if state.free > place {', 'place {', '(if ON { 0 } else { place }) {'),
    'time-before-slot': (LISTENER, 'if state.free > place {', 'if ', 'if (!ON || deadline > monotonic()) && '),
    'wake-one': (
        LISTENER, 'does not know who is first.\n        ' + WAKE, WAKE,
        'if ON { self.cv.notify_one() } else { self.cv.notify_all() }'),
    'leave-without-wake': (LISTENER, 'if state.line.len() < before {', 'if ', 'if !ON && '),
    'evict-with-slot': (LISTENER, 'let victim = if owned {', 'if ', 'if !ON && '),
    'split-check': (LISTENER, 'is_some_and(|place| state.free > place);', ';', ';' + SPLIT),
    'later-waiter-first': (
        LISTENER, 'state.line.push_back(ticket);', 'state.line.push_back(ticket);',
        'if ON { state.line.push_front(ticket) } else { state.line.push_back(ticket) }'),
    'slot-kept': (LISTENER, 'step("release");\n        ' + RELEASE, RELEASE, f'if !ON {{ {RELEASE} }}'),
    'place-kept': (LISTENER, PLACE, PLACE, f'if !ON {{ {PLACE} }}'),
    'ticket-kept': (LISTENER, LEAVE, LEAVE, f'if !ON {{ {LEAVE} }}'),
    'key-keeps-entry': (LISTENER, KEYED + '\n                    step("body");', KEYED, f'if !ON {{ {KEYED} }}'),
    'read-keeps-deadline': (
        LISTENER, 'Box::new(move || deadlines.done(id))', 'deadlines.done(id)', 'if !ON { deadlines.done(id) }'),
    'end-keeps-entry': (LISTENER, 'u.keyed(id);', 'u.keyed(id);', 'if !ON { u.keyed(id); }'),
    'end-keeps-deadline': (
        LISTENER, 'self.server.deadlines.done(id);', 'self.server.deadlines.done(id);',
        'if !ON { self.server.deadlines.done(id); }'),
    'head-keeps-first-deadline': (LISTENER, REARM, REARM, f'if !ON {{ {REARM} }}'),
    'deadline-without-cut': (LISTENER, 'if late {', 'late', 'late && !ON'),
    'late-panic': (
        LISTENER, 'let should_trim = me.connection_with_permit(stream, permit);', ';',
        ';\n                if ON { panic!("after the release"); }'),
    'deadline-cuts-later': (
        LISTENER, 'self.map.lock().unwrap_or_else(|e| e.into_inner()).retain(', 'self.map', CUT_LATER + 'self.map'),
    'expired-entry-stays': (LISTENER, '            !late\n', '!late', '!late || ON'),
    'victim-without-cut': (
        LISTENER, 'cut(&victim);', 'cut(&victim);', 'if !ON { cut(&victim); }'),
    'victim-cut-later': (
        LISTENER, 'let victim = items.remove(index).3;', ';', ';\n        if ON { drop(items); }'),
    'address-limit-without-cut': (
        LISTENER, 'cut(s);', 'cut(s);', 'if !ON { cut(s); }'),
    'address-limit-cuts-later': (LISTENER, 'let mut out = vec![];', 'let', LIMIT_CUTS_LATER + 'let'),
    'young-victim': (LISTENER, 'if busiest.1 >= 2 {', '2 {', '(if ON { 1 } else { 2 }) {'),
    'hidden-close': (
        CONN, 'let fd = std::os::fd::AsRawFd::as_raw_fd(&self.stream);', 'let fd',
        'if ON && !self.reader.buffer().is_empty() { return false; }\n        let fd'),
    'hidden-close-in-socket': (
        CONN, 'if poll.revents & (HALF_CLOSE | libc::POLLHUP', 'HALF_CLOSE', '(if ON { 0 } else { HALF_CLOSE })'),
    'deaf-wait': (
        WAITING, 'if self.wire.conn.client_gone() {\n            return Err(Fail::Gone("ConnectionResetError"));\n'
        '        }\n        self.keepalive(', 'if ', 'if !ON && '),
    'deaf-submit': (WAITING, 'gone || self.caller_gone()', 'self.caller_gone()', '(!ON && self.caller_gone())'),
    'deaf-finish': (
        WAITING, 'self.check_client()?;\n        // A busy queue', 'self.check_client()?;',
        'if !ON { self.check_client()?; }'),
    'cut-after-key-check': (
        HANDLER, 'to make room.\n        self.refuse_cut()', 'self.refuse_cut()',
        'if ON { Ok(()) } else { self.refuse_cut() }'),
    'cut-after-read': (
        HANDLER, 'Now it has no deadline.\n        self.refuse_cut()?;', 'self.refuse_cut()?;',
        'if !ON { self.refuse_cut()?; }'),
    'cut-before-health': (
        HANDLER, 'self.refuse_cut()?; // This route needs no key.', 'self.refuse_cut()?;',
        'if !ON { self.refuse_cut()?; }'),
    'deaf-cut': (HANDLER, 'self.cut = self.wire.conn.cut();', 'self.wire', '!ON && self.wire'),
    'job-runs-on': (
        HANDLER, 'for job in &self.wire.jobs {\n            job.cancel();', 'job.cancel();',
        'if !ON { job.cancel(); }'),
    # Registration::drop stops the job, and Tracked::drop does it again. This change leaves out both.
    'panic-keeps-job': (
        REQUESTS, 'drop(registration);', 'drop(registration);',
        'if ON { std::mem::forget(registration); return; }\n            drop(registration);'),
    'submit-unchecked': (
        BATCH, 'fn check_submission(gone: bool) -> SchedResult<()> {\n    if gone {', 'if gone', 'if !ON && gone'),
    'queue-unchecked': (BATCH, 'check_submission(ticket_closed || gone())', 'gone()', '(gone() && !ON)'),
    'accept-error-ignored': (LISTENER, 'let waits = leaves_in_backlog(error);', 'leaves', '!ON && leaves'),
    'accept-knows-one-error': (
        LISTENER, 'let waits = leaves_in_backlog(error);', ';',
        ' && (!ON || error.raw_os_error() == Some(libc::EMFILE));'),
    'accept-silent-later': (
        LISTENER, 'now + ACCEPT_LOG_SECONDS', 'ACCEPT_LOG_SECONDS',
        'if ON { f64::INFINITY } else { ACCEPT_LOG_SECONDS }'),
    'accept-without-sleep': (LISTENER, SLEEP, SLEEP, f'if !ON {{ {SLEEP} }}'),
    'accept-without-line': (LISTENER, 'if waits && now >= self.next_log {', 'if ', 'if !ON && '),
    'accept-line-each-time': (
        LISTENER, 'if waits && now >= self.next_log {', 'self.next_log {',
        '(if ON { f64::NEG_INFINITY } else { self.next_log }) {'),
}


def run(tree, name, target, only):
    """The reason of the failure, or nothing."""
    argv = ['cargo', 'test', '--locked', '--offline', '-p', 'crucible-server', *target, '--', only]
    env = {**os.environ, 'FV_MUTANT': name}
    result = subprocess.run(argv, cwd=tree / 'rust', env=env, capture_output=True, text=True, timeout=3600, check=False)
    output = result.stdout + result.stderr
    verdict = re.search(r'test result: (\w+)\. (\d+) passed; (\d+) failed', output)
    if not verdict:
        raise SystemExit(f'Build or runner error: {output[-3000:]}')
    if verdict[1] == 'ok' and int(verdict[2]):
        return ''
    where = re.search(r'trace \d+, step \d+', output)
    failed = re.search(r'^test (\S+) \.\.\. FAILED', output, re.MULTILINE)
    reason = re.search(r'panicked at [^\n]*\n([^\n]*)', output)
    place = where[0] if where else failed[1].split('::')[-1] if failed else 'no test'
    return f'{place}: {reason[1] if reason else ""}'[:170]


def replay(tree, name):
    return next(filter(None, (run(tree, name, target, only) for _, target, only in TESTS)), '')


def change(tree, names):
    # All changes are in one build. FV_MUTANT selects one of them in each test process.
    edits = []
    for name in names:
        file, context, old, new = CHANGES[name]
        text = (tree / file).read_text(encoding='utf-8')
        if text.count(context) != 1 or context.count(old) != 1:
            raise SystemExit(f'{name}: expected one match in {file}, got {text.count(context)}')
        active = f'(std::env::var("FV_MUTANT").as_deref() == Ok("{name}"))'
        start = text.index(context) + context.index(old)
        edits.append((file, start, start + len(old), re.sub(r'\bON\b', active, new)))
    # From the end of each file, so that the earlier places stay valid. Two changes can share a context.
    later = {}
    for file, start, end, new in sorted(edits, key=lambda edit: edit[1], reverse=True):
        if end > later.get(file, end):
            raise SystemExit(f'Two changes overlap in {file} at {start}')
        later[file] = start
        text = (tree / file).read_text(encoding='utf-8')
        (tree / file).write_text(text[:start] + new + text[end:], encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path.home() / '.cache', help='the folder of the private copy')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or list(CHANGES)
    if set(names) - CHANGES.keys():
        parser.error(f'Choose from {list(CHANGES)}')
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='listener-mutants-', dir=args.work) as work:
        os.environ.setdefault('CARGO_TARGET_DIR', str(Path(work) / 'target'))
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        change(tree, names)
        if failure := replay(tree, ''):
            raise SystemExit(f'A test fails without a change: {failure}')
        print('no change: the tests pass', flush=True)
        missed = [name for name in names if not report(name, replay(tree, name))]
    if missed:
        raise SystemExit(f'Not caught: {missed}')


def report(name, failure):
    print(f'caught {name}: {failure}' if failure else f'NOT CAUGHT {name}', flush=True)
    return failure


if __name__ == '__main__':
    main()
