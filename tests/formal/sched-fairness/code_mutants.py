#!/usr/bin/env python3
"""Changes one rule of the choice between decode and prefill in a copy of the scheduler. The replay must find each change.

Usage: python3 tests/formal/sched-fairness/code_mutants.py [NAME ...]

It uses the copy, the build and the check of ../sched-fork-pd/code_mutants.py. Exit 0: the replay finds each change.
"""
import importlib.util
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'sched-fork-pd' / 'code_mutants.py'
DISPATCH, SCHEDULER, ADAPT = 'batch/dispatch.rs', 'scheduler.rs', 'prefill_adapt.rs'

# name: (file, old text that is in one place, new text)
MUTANTS = {
    # Findings A1 and A2: each change takes one fix away.
    'round-clock-starts-with-the-round': (DISPATCH, 'self.finish_decode_round(target);', (
        'self.finish_decode_round(target.clone());\n                self.last_step = now;\n'
        '                self.active.values_mut().filter(|e| e.last_step > Some(now)).for_each(|e| e.last_step = Some(now));')),
    'old-clock-takes-the-turn': (DISPATCH, '(_, true) => self.last_step,', '(_, true) => self.step_clock(&ready),'),
    # Other rules of the choice.
    'chunk-leaves-the-turn-open': (DISPATCH, 'self.prompt_waited = false;', ''),
    'decode-waits-too-long': (SCHEDULER, 'now - last_step >= decode_bound', 'now - last_step > decode_bound'),
    'small-chunk-counts-the-grid': (DISPATCH, 'rows = rows.min(cap);', ''),
    'chunk-without-floor': (ADAPT, '.clamp(floor, base)', '.min(base)'),
    'no-yield': ('batch/rotation.rs', 'e.count >= turn_tokens(e)', 'false'),
    'lost-token': ('batch/events.rs', 'entry.generated_tokens.push(token);', 'let _ = token;'),
    'stale-lease': ('batch/rotation.rs', 'self.park_lease(id, self.mono(), 0, Some(self.arrivals))?;', ''),
}


def main():
    spec = importlib.util.spec_from_file_location('sched_fork_pd_mutants', SOURCE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    replay = {name: 'replay_paged_rotation' for name in ('no-yield', 'lost-token', 'stale-lease')}
    base.MUTANTS, base.OTHER_TEST, base.REPLAY = MUTANTS, replay, 'the_scheduler_follows_the_fairness_model'
    return base.main()


if __name__ == '__main__':
    sys.exit(main())
