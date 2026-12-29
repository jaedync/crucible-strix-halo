#!/usr/bin/env python3
"""Inject faults in a private Rust tree. Count only an explicit ITF step mismatch."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SERVER = Path('rust/crucible-server/src')
PRO = SERVER / 'pro'
WAVE = PRO / 'mod.rs'
ESCALATE = PRO / 'escalate.rs'
RECYCLE = PRO / 'recycle.rs'
HANDLER = SERVER / 'handler/pro.rs'

# One build, one active fault per process, as in http-reply-ownership.
# The two MIN_BUDGET comparisons implement the same threshold around the refit.
CHANGES = {
    'deep-width': (ESCALATE, 'recipe.width.min(12)', 'if ON { recipe.width } else { recipe.width.min(12) }'),
    'skip-reserve': (WAVE, 'r.max_tokens.saturating_add(extra)', 'r.max_tokens.saturating_add(if ON { 0 } else { extra })'),
    'accept-63': (WAVE, 'request.max_tokens < MIN_BUDGET', 'request.max_tokens < MIN_BUDGET - i64::from(ON)'),
    'probe-limit': (ESCALATE, 'Self::Probe => adversarial::BUDGET,',
                    'Self::Probe => if ON { 2048 } else { adversarial::BUDGET },'),
    'direct-overrun': (HANDLER, 'self.out().ids.len() as i64 >= request.max_tokens {',
                       'self.out().ids.len() as i64 >= request.max_tokens + i64::from(ON) {'),
    'keep-jobs': (HANDLER, 'self.group.cancel();', 'if !ON { self.group.cancel(); }'),
    'two-votes': (ESCALATE, 'high_votes >= 3', 'high_votes >= 3 - usize::from(ON)'),
    'no-certification': (ESCALATE, 'certified && supported', '(ON || certified) && supported'),
    'weak-weight': (ESCALATE, '0.60 * total', '(if ON { 0.50 } else { 0.60 }) * total'),
    'count-cut': (WAVE, '!self.capped &&', '(ON || !self.capped) &&'),
    'skip-probe': (ESCALATE, 'if domain == Domain::Code', 'if !ON && domain == Domain::Code'),
    'reuse-cut': (ESCALATE, 'Ok(sample) => !sample.complete()', 'Ok(sample) => !ON && !sample.complete()'),
    'ignore-room': (ESCALATE, 'e.code.as_deref() == Some(NO_ROOM)', '!ON && e.code.as_deref() == Some(NO_ROOM)'),
    'same-generation': (RECYCLE, 'weak.generation.checked_add(1)?', 'weak.generation.checked_add(u64::from(!ON))?'),
    'stale-finish': (RECYCLE, 'if self.lease(lease.slot) != Some(lease) {',
                     'if self.lease(lease.slot).is_none() || (!ON && self.lease(lease.slot) != Some(lease)) {'),
    'empty-complete': (WAVE, '!self.answer.trim().is_empty()', '(ON || !self.answer.trim().is_empty())'),
    'no-critique': (PRO / 'adversarial.rs', 'if !probe.complete()', 'if ON || !probe.complete()'),
    'latest-checkpoint': (RECYCLE, 'let checkpoint = source.peak?.0;',
                          'let checkpoint = if ON { source.latest } else { source.peak?.0 };'),
    'lost-usage': (PRO / 'transport.rs', 'self.completion += sample.ids.len() as i64;',
                   'if !ON { self.completion += sample.ids.len() as i64; }'),
    'skip-lift': (HANDLER, 'job.clear_think_cap();\n            return Ok((Some(h.wait_event',
                  'if !ON { job.clear_think_cap(); }\n            return Ok((Some(h.wait_event'),
    'first-cue': (WAVE, 'cues.iter().map(Vec::len).max()',
                  'if ON { cues.first().map(Vec::len) } else { cues.iter().map(Vec::len).max() }'),
    'fallback-error': (ESCALATE, 'Err(crate::error::Fail::Api(e)) =>',
                       'Err(crate::error::Fail::Api(e)) => (ON && e.status == 503) ||'),
    'skip-deep': (ESCALATE, 'if recipe.width > SCOUTS', 'if !ON && recipe.width > SCOUTS'),
    'wrong-scout-cap': (ESCALATE, 'Self::Scout => 8192,', 'Self::Scout => if ON { 4096 } else { 8192 },'),
    'length-is-stop': (PRO / 'transport.rs', 'reason == Some("stop")', 'ON || reason == Some("stop")'),
}


def inject(tree, names):
    for name in names:
        rel, old, replacement = CHANGES[name]
        path = tree / rel
        if not path.resolve().is_relative_to(tree.resolve()):
            raise ValueError(f'{rel} must stay in the private copy')
        source = path.read_text(encoding='utf-8')
        expected = 2 if name == 'accept-63' else 1
        if source.count(old) != expected or 'ON' not in replacement:
            raise ValueError(f'{name}: expected {expected} matches in {rel}')
        active = f'(std::env::var("PRO_WAVES_MUTANT").as_deref() == Ok("{name}"))'
        path.write_text(source.replace(old, re.sub(r'\bON\b', active, replacement)), encoding='utf-8')


def replay(tree, name):
    env = {**os.environ, 'PRO_WAVES_MUTANT': name}
    cmd = ['cargo', 'test', '--manifest-path', 'rust/Cargo.toml', '--locked', '--offline',
           '-p', 'crucible-server', '--test', 'pro_waves_model']
    run = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=900, check=False)
    if run.returncode == 0 and 'test result: ok. 1 passed; 0 failed' in run.stdout:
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
    if args.work.resolve().is_relative_to(ROOT):
        parser.error('Use a scratch directory outside the repository.')
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pro-mutants-', dir=args.work) as work:
        tree = Path(work) / 'tree'
        ignore = shutil.ignore_patterns('.git', 'build', 'target', '.venv', 'node_modules')
        shutil.copytree(ROOT, tree, symlinks=True, ignore=ignore)
        os.environ.setdefault('CARGO_TARGET_DIR', str(Path(work) / 'target'))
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
