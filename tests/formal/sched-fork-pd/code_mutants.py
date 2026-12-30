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
# Unit tests find these. No trace has a grammar wait that a full pool ends, no reachable state of the model needs the
# stepped check of fork.rs, and the over-limit witness can trigger on serve_held instead of batch_continue.
OTHER_TEST = {'f1-busy-pool-keeps-compile-wait': 'a_pool_wait_ends_the_compile_wait',
              'fork-ignores-stepped': 'siblings_fork_only_a_leader_at_the_end_of_its_prompt',
              'f6-unheld-answer-hits-limit': 'an_unheld_continuation_passes_the_admission_limit',
              'slow-mark-has-no-effect': 'after_a_slow_implicit_grammar_the_next_ones_do_not_wait',
              # The log lines are outside the model.
              'append-error-shows-engine-id': 'a_refused_append_shows_the_id_of_the_request',
              'step-error-shows-engine-ids': 'a_failed_step_shows_the_ids_of_its_requests'}

COMMAND, ADMIT, EVENTS, DISPATCH, FORK, APPEND, BATCH_BACKEND, ACTIVE, JOB = (
    'batch/command.rs', 'batch/admit.rs', 'batch/events.rs', 'batch/dispatch.rs', 'fork.rs', 'append.rs', 'batch_backend.rs',
    '../active_requests.rs', 'job.rs'
)

# name: (file, old text that is in one place, new text)
MUTANTS = {
    # Findings 1 to 5 and the sibling part of finding 2: each change takes one fix away.
    'f1-open-keeps-compile-wait': (COMMAND, 'That wait has its own clock.\n            self.compile_waits.remove(&entry.job.key());',
                                   'That wait has its own clock.\n            let _ = entry;'),
    'f1-busy-pool-keeps-compile-wait': (COMMAND, 'so the compile wait is over.\n            self.compile_waits.remove(&entry.job.key());',
                                        'so the compile wait is over.'),
    'f2-full-queue-ends-resume': (COMMAND, 'queue_full && !implicit && (self.resuming_job.is_some() || entry', 'queue_full && !implicit && (entry'),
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
    'new-job-takes-paused-slot': (ADMIT, 'self.slot_for(job).filter(|&slot| !self.paused_blocks_slot(slot, job.arrived()))', 'self.slot_for(job)'),
    'refusal-drops-ticket': (ADMIT, 'self.pd_retries.insert(job.key(), PdRetry::Staging(Some(Box::new(p))));', 'drop(p);'),
    'second-append-accepted': (APPEND, 'appends.len() >= shared.jobs.maxsize() || duplicate', 'appends.len() >= shared.jobs.maxsize() || (duplicate && false)'),
    'compiling-resume-loses-state': (ADMIT, 'if let Some(pj) = resumed {', 'if let Some(pj) = resumed.filter(|_| false) {'),
    'fork-before-prompt-end': (FORK, 'if !entry.ready {', 'if false {'),
    'fork-ignores-stepped': (FORK, ' && !entry.stepped', ''),
    'fork-in-the-middle-of-a-prompt': (FORK, 'if !entry.ready {', 'if !entry.ready && entry.prefilled == 0 {'),
    # The API cancel, the reserved IDs and the output timeout.
    'late-job-runs-on': (ACTIVE, 'if self.is_cancelled() {\n            job.cancel();', 'if false {\n            job.cancel();'),
    'cancel-keeps-its-jobs': (ACTIVE, 'removed.inspect(|entry| entry.cancel_jobs()).is_some()', 'removed.is_some()'),
    'settle-ignores-cancel': (ACTIVE, '        !self.entry.is_cancelled()\n', '        true\n'),
    'open-skips-the-id-counter': (ADMIT, 'reserved.unwrap_or_else(|| self.shared.claim_request_id(self.next_id as u64))',
                                  'reserved.unwrap_or(self.next_id as u64)'),
    'second-open-changes-the-id': (ADMIT, 'let request_id = job.request_id().or_else(|| as_id(turn.get("request_id"))).unwrap_or(id);',
                                   'let request_id = id;'),
    'second-open-changes-an-unreserved-id': (ADMIT, 'job.request_id().or_else(|| as_id(turn.get("request_id"))).unwrap_or(id)',
                                             'job.request_id().unwrap_or(id)'),
    'pause-stores-engine-id': (EVENTS, 'let orig_id = entry.shown_id(id);\n        let pj', 'let orig_id = entry.original_request_id.unwrap_or(id);\n        let pj'),
    'answer-shows-engine-id': (APPEND, 'id_value(old.shown_id(id))', 'id_value(id)'),
    'timeout-keeps-a-paused-job': (DISPATCH, 'forgot.push(pj.job);', 'forgot.push(pj.job.clone());\n                kept.push_back(pj);'),
    'timeout-keeps-the-pool-closed': (DISPATCH, 'if !forgot.is_empty() {\n            self.kv_pool_blocked = false;', 'if !forgot.is_empty() {'),
    # The implicit grammar (structured/implicit.rs).
    'implicit-refusal-ends-turn': (COMMAND, '|| constraint::refused(error)\n                    && self', '|| false\n                    && self'),
    'implicit-waits-as-long-as-explicit': (ADMIT, 'self.grammars_are_slow || now - first > constraint::IMPLICIT_WAIT_SECONDS;', 'self.grammars_are_slow;'),
    'slow-mark-has-no-effect': (ADMIT, 'self.grammars_are_slow || now - first', 'now - first'),
    'slow-mark-stays': (COMMAND, 'self.grammars_are_slow = false;', ''),
    'implicit-job-loses-its-place': (ADMIT, 'if keeps || compiles && !job.has_implicit_constraint() {', 'if keeps || compiles {'),
    'implicit-job-holds-each-slot': (ADMIT, 'if free > *held_slots {', 'if false {'),
    'paused-implicit-job-loses-its-place': (ADMIT, '(pj.job.has_implicit_constraint()\n', '(false\n'),
    'paused-implicit-job-lets-others-resume': (ADMIT, 'if pj.job.has_implicit_constraint() {', 'if false {'),
    'dropped-grammar-waits-for-its-backoff': (ADMIT, 'let again = if dropped { now }', 'let again = if false { now }'),
    'resume-gets-the-dropped-grammar': (ADMIT, 'let resumed_payload = if dropped {', 'let resumed_payload = if false {'),
    'answer-gets-the-dropped-grammar': (JOB, '[self.after.clone(), self.leader()].iter().flatten().any(|first| first.constraint_dropped())', 'false'),
    # A grammar with no legal token during decode (finding 9).
    'dead-end-ends-the-turn': (EVENTS, '&& self.entry(id)?.job.drop_implicit_constraint() =>', '&& false =>'),
    'dead-end-waits-for-a-later-end': (EVENTS, 'self.publish_paused(id, self.mono(), 0)?;', 'self.publish_paused(id, self.mono(), 1)?;'),
    'dead-end-keeps-the-pool-closed': (EVENTS, 'self.publish_paused(id, self.mono(), 0)?;\n                self.lease_ended();',
                                       'self.publish_paused(id, self.mono(), 0)?;'),
    'dead-end-releases-the-job': (EVENTS, 'if resume.contains(&id) {', 'if false {'),
    'dead-end-reads-the-leader': (EVENTS, '&& self.entry(id)?.job.drop_implicit_constraint() =>',
                                  '&& self.entry(id)?.job.has_implicit_constraint()\n'
                                  '                        && self.entry(id)?.job.drop_implicit_constraint() =>'),
    'append-error-shows-engine-id': (APPEND, '&self.logged_id(id), "append"', '&id_value(id), "append"'),
    'step-error-shows-engine-ids': (COMMAND, 'ids.iter().map(|id| self.logged_id(*id))', 'ids.iter().map(|id| id_value(*id))'),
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
