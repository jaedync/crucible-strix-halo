r"""Verify a TorchSpec export and guard the first 50 live turns after promotion.

python -m tools.spec_train.gate init --profile NAME --draft KNOWN_GOOD_DIR
python -m tools.spec_train.gate promote --profile NAME --draft EXPORT_DIR \
    --replay TSV2_DIR --target TARGET.safetensors --runner PROGRAM \
    --kiln-db PATH --unit ENGINE.service [--device cuda]
python -m tools.spec_train.gate watch --profile NAME [--once]

Configure Kiln's draft_pointer as STORE/NAME/active.json. Use init once to
register the current public export. Supply the local measurement adapter
specified in tools.spec_train.serving. Promotion requires 50 settled turns
from the current draft. Set --kiln-state if Kiln uses a custom state_file.
By default promote waits for the live verdict. Use watch after interruption,
or schedule watch --once to continue a promotion started with --once.
"""
import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from . import watchdog
from .drafts import Drafts, publish


def _promote(store, args, geometry):
    from . import offline, serving
    from .segment import Store

    with store.lock():
        watchdog.ready(store)
        previous = store.pointer()
        active = offline.inspect((store.root / previous['path']).parent, geometry)
        if previous['family'] != active.family or previous['sha256'] != active.sha256:
            raise ValueError('Active draft differs from the Kiln pointer')
        candidate = offline.inspect(args.draft, geometry)
        replay = Store(args.replay)
        snapshot = replay.snapshot()
        screen, indices = offline.screen(active, candidate, replay, args.target, args.device)
        if args.device == 'cuda':
            # The serving engine needs the replay allocator's free pages.
            import torch
            torch.cuda.empty_cache()
        exact, bench = serving.evaluate(args.runner, active, candidate, replay, indices)
        if replay.snapshot() != snapshot:
            raise ValueError('Changed held-out dataset')
        active.check()
        pointer = store.install(candidate)
        report = dict(offline=screen, exact=exact, serving=bench, baseline=previous['sha256'],
                      candidate=candidate.sha256, dataset=replay.identity)
        publish((store.root / pointer['path']).parent / 'verification.json', report)
        watchdog.activate(store, previous, pointer, args.kiln_db, args.unit, kiln_state=args.kiln_state)
        return pointer['run_id']


def _watch(store, once, run_id=None):
    while True:
        try:
            state = watchdog.poll(store, run_id)
        except BlockingIOError:
            if once:
                raise
            time.sleep(5)
            continue
        run_id = state['candidate']['run_id']
        if once or state['status'] in watchdog.FINAL:
            fields = ('status', 'turns', 'baseline', 'live', 'reason')
            print(json.dumps(dict(run_id=run_id, **{k: state[k] for k in fields if k in state})))
            return int(state['status'] == 'rolled_back')
        time.sleep(5)


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('init', 'promote', 'watch'):
        sub = actions.add_parser(name)
        sub.add_argument('--profile', required=True)
        sub.add_argument('--store', type=Path, help='Draft root (default: ~/.local/share/crucible/drafts)')
        if name != 'watch':
            sub.add_argument('--draft', type=Path, required=True)
        if name != 'init':
            sub.add_argument('--once', action='store_true', help='Read the live window once and return')
        if name == 'promote':
            for option in ('replay', 'target', 'kiln-db'):
                sub.add_argument('--' + option, type=Path, required=True)
            sub.add_argument('--runner', required=True)
            sub.add_argument('--unit', required=True)
            sub.add_argument('--kiln-state', type=Path, default=Path.home() / '.local/state/kiln/active.json',
                             help='Kiln state_file for distinguishing a failed start from a clean stop')
            sub.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    return parser.parse_args(argv)


def main(argv=None, *, geometry=None):
    args = _parse(argv)
    try:
        store = Drafts(args.profile, args.store)
        if args.action == 'init':
            from .offline import inspect
            print(json.dumps(store.initialize(inspect(args.draft, geometry))))
            return 0
        run_id = _promote(store, args, geometry) if args.action == 'promote' else None
        return _watch(store, args.once, run_id)
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError, RuntimeError) as error:
        reason = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(f'Draft {args.action} failed: {reason}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
