#!/usr/bin/env python3
"""Changes one rule at a time in a copy of the scheduler and shows that a test finds the change.

Usage: python3 tests/formal/sched-fork-pd/code_mutants.py [NAME ...]

The copy is a temporary folder: the repository stays as it is. Set CARGO_TARGET_DIR to keep the build between runs.
Exit 0: the first run without a change passes, and a test finds each change.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCHED = Path('rust/crucible-server/src/sched')
REPLAY = 'the_worker_follows_the_fork_pd_model'
# Unit tests find these three. No trace has a grammar wait that a full pool ends, no reachable state of the model needs the
# stepped check of fork.rs, and the over-limit witness can trigger on serve_held instead of batch_continue.
OTHER_TEST = {'f1-busy-pool-keeps-compile-wait': 'a_pool_wait_ends_the_compile_wait',
              'fork-ignores-stepped': 'siblings_fork_only_a_leader_at_the_end_of_its_prompt',
              'f6-unheld-answer-hits-limit': 'an_unheld_continuation_passes_the_admission_limit'}

COMMAND, ADMIT, EVENTS, FORK, APPEND, BATCH_BACKEND = (
    'batch/command.rs', 'batch/admit.rs', 'batch/events.rs', 'fork.rs', 'append.rs', 'batch_backend.rs'
)

# name: (file, old text that is in one place, new text)
MUTANTS = {
    # Findings 1 to 5 and the sibling part of finding 2: each change takes one fix away.
    'f1-open-keeps-compile-wait': (COMMAND, 'That wait has its own clock.\n            self.compile_waits.remove(&entry.job.key());',
                                   'That wait has its own clock.\n            let _ = entry;'),
    'f1-busy-pool-keeps-compile-wait': (COMMAND, 'so the compile wait is over.\n            self.compile_waits.remove(&entry.job.key());',
                                        'so the compile wait is over.'),
    'f2-full-queue-ends-resume': (COMMAND, 'queue_full && (self.resuming_job.is_some() || entry', 'queue_full && (entry'),
    'f2-full-queue-ends-answer': (COMMAND, 'job.after.is_some() || job.fork_of.is_some() || job.payload.fields.contains_key("constraint_from")',
                                  'job.fork_of.is_some()'),
    'f2-full-queue-ends-sibling': (COMMAND, 'job.after.is_some() || job.fork_of.is_some() ||', 'job.after.is_some() ||'),
    'f3-compiling-answer-loses-slot': (ADMIT, 'self.keep_while_compiling(first, &follow, chosen);', 'let _ = first;'),
    'f3-kept-slot-ignores-backoff': (ADMIT, 'if self.compile_waits.get(&follow.key()).is_some_and(|wait| now < wait.1) {', 'if false {'),
    'f4-paused-leader-passed': (FORK, ' || self.paused.iter().any(in_prompt)', ''),
    'f4-resume-forgets-children': (ADMIT, 'if already == 0 { self.fork_children(&pj.job) } else { 0 }', '0'),
    'f5-pause-epoch-before-ends': (EVENTS, 'self.completion_epoch.saturating_add(ended)', 'self.completion_epoch'),
    'f5-ends-open-the-full-pool': (EVENTS, 'self.kv_pool_blocked |= paused;', 'let _ = paused;'),
    'f6-fallback-forgets-pending': (APPEND, 'self.shared.add_pending(follow.reserved_tokens());', 'let _ = follow.reserved_tokens();'),
    'f6-unheld-answer-hits-limit': (BATCH_BACKEND, 'Reservation::for_continuation(shared, ids.len() as i64)?', 'Reservation::new(shared, ids.len() as i64)?'),
    # Other rules of the scheduler.
    'release-keeps-epoch': (EVENTS, 'self.completion_epoch = self.completion_epoch.saturating_add(1);', ''),
    'new-job-takes-paused-slot': (ADMIT, 'self.slot_for(job).filter(|&slot| !self.paused_blocks_slot(slot))', 'self.slot_for(job)'),
    'refusal-drops-ticket': (ADMIT, 'self.pd_retries.insert(job.key(), PdRetry::Staging(Some(Box::new(p))));', 'drop(p);'),
    'second-append-accepted': (APPEND, 'appends.len() >= shared.jobs.maxsize() || duplicate', 'appends.len() >= shared.jobs.maxsize() || (duplicate && false)'),
    'compiling-resume-loses-state': (ADMIT, 'if let Some(pj) = resumed {', 'if let Some(pj) = resumed.filter(|_| false) {'),
    'fork-before-prompt-end': (FORK, 'if !entry.ready {', 'if false {'),
    'fork-ignores-stepped': (FORK, ' && !entry.stepped', ''),
}


def run_test(tree, target, name):
    command = ['cargo', 'test', '--offline', '-p', 'crucible-server', '--lib', name]
    env = {**os.environ, 'CARGO_TARGET_DIR': str(target)}
    result = subprocess.run(command, cwd=tree / 'rust', env=env, timeout=1800, check=False, capture_output=True, text=True)
    output = result.stdout + result.stderr
    ran = re.search(r'test result: \w+\. (\d+) passed; (\d+) failed', output)
    if not ran or ran.groups() == ('0', '0'):
        raise SystemExit(f'no test ran for {name}:\n{output[-3000:]}')
    return result.returncode == 0, first_error(output)


def first_error(output):
    lines = output.splitlines()
    panics = [index for index, line in enumerate(lines) if ' panicked at ' in line]
    return ' '.join(line.strip() for line in lines[panics[0] + 1:panics[0] + 4])[:240] if panics else ''


def check(tree, target, name):
    file, old, new = MUTANTS[name]
    path = tree / SCHED / file
    text = path.read_text()
    if text.count(old) != 1:
        return False, f'the old text is in {text.count(old)} places of {file}'
    path.write_text(text.replace(old, new))
    try:
        passed, detail = run_test(tree, target, OTHER_TEST.get(name, REPLAY))
    finally:
        path.write_text(text)
    return not passed, detail


def main():
    names = sys.argv[1:] or list(MUTANTS)
    cache = Path.home() / '.cache'
    cache.mkdir(exist_ok=True)
    missed = 0
    with tempfile.TemporaryDirectory(prefix='sched-fork-pd-mutant.', dir=cache) as folder:
        tree = Path(folder) / 'tree'
        shutil.copytree(REPO, tree, symlinks=True, ignore=shutil.ignore_patterns('.git', 'build', 'target', 'node_modules', '.venv'))
        target = os.environ.get('CARGO_TARGET_DIR') or Path(folder) / 'target'
        for test in sorted({OTHER_TEST.get(name, REPLAY) for name in names}):
            passed, detail = run_test(tree, target, test)
            if not passed:
                raise SystemExit(f'{test} fails without a change: {detail}')
        for name in names:
            found, detail = check(tree, target, name)
            print(f'{"found " if found else "MISSED"} {name}: {detail}', flush=True)
            missed += not found
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
