#!/usr/bin/env python3
"""Changes one step of the code at a time in a copy of the tree. The replay must fail for each change.

Usage: python3 code_mutants.py [--jobs N] [NAME ...]

The unchanged control must pass. A change that does not compile is an error. Exit 0: each change was caught.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SUITE = HERE.relative_to(REPO)
LINK = 'rust/crucible-server/src/cli/plugin_link.rs'
CLOSER = 'rust/crucible-server/src/sched/batch_backend.rs'

# name: (path, text that occurs once, its replacement)
MUTANTS = {
    'trunk-runs-layers-after-abort': (
        'engine/runtime/prefill_engine.inc',
        '                   if (between && between->abort && *between->abort) return;\n'
        '                   const bool last=', '                   const bool last='),
    'session-does-not-set-abort': (
        'engine/serve/batch_session_prefill.h',
        '      prefill_aborted = true;\n', ''),
    'session-uses-request-after-abort': (
        'engine/serve/batch_session_prefill.h',
        '  if (aborted || !active_.contains(id)) return {};\n  state.replay = 0;', '  state.replay = 0;'),
    'commit-does-not-skip-paused-peer': (
        'engine/serve/batch_session_publish.h',
        "    if (!active_.contains(output.id)) continue;  // a peer's commit paused it\n", ''),
    'pool-pauses-oldest': (
        'engine/runtime/qwen4_kv_pool.h',
        'if (slots_[i].admit_order >= max_order) {', 'if (victim_slot < 0 || slots_[i].admit_order < max_order) {'),
    'pool-release-keeps-binding': (
        'engine/runtime/qwen4_kv_pool.h',
        '    entry = SlotEntry{};\n    slab_.BindSlotPages(slot, {}, /*attach_overflow=*/false);\n'
        '    pressure_ceiling_ = false;\n    EnqueueProvenWriteThroughs();',
        '    entry = SlotEntry{};\n    pressure_ceiling_ = false;\n    EnqueueProvenWriteThroughs();'),
    'loop-frees-engine-before-session': (
        'engine/serve/batched_serve.h',
        '    session_.reset();\n    engine_.reset();\n', '    engine_.reset();\n    session_.reset();\n'),
    'stop-flushes-poisoned-session': (
        'engine/ffi/crucible_c_api.cc',
        '    int32_t status = serve->ended;\n    if (!serve->ended) {',
        '    int32_t status = serve->ended;\n    if (true) {'),
    'stop-leaks-the-handle': (
        'engine/ffi/crucible_c_api.cc',
        '      owned.reset();\n    }\n    if (crucible::RecordedDeviceFailures() != recorded) {\n      if (exit == 0)',
        '      (void)owned.release();\n    }\n    if (crucible::RecordedDeviceFailures() != recorded) {\n      if (exit == 0)'),
    'link-sink-ignores-close': (LINK, 'while !obs_cb.is_closed() {', 'loop {'),
    'link-counts-before-join': (
        LINK,
        '        let _ = self.0.join();\n        UNJOINED_OWNER_THREADS.fetch_sub(1, Ordering::SeqCst);\n',
        '        UNJOINED_OWNER_THREADS.fetch_sub(1, Ordering::SeqCst);\n        let _ = self.0.join();\n'),
}


def run_one(name):
    with tempfile.TemporaryDirectory(prefix='code-mutant-') as scratch:
        root = Path(scratch)
        shutil.copytree(REPO / 'engine', root / 'engine')
        (root / SUITE).mkdir(parents=True)
        for file in (REPO / 'tests').glob('*.h'):
            shutil.copy(file, root / 'tests')
        for file in HERE.iterdir():
            if file.suffix in ('.h', '.cc', '.cpp'):
                shutil.copy(file, root / SUITE)
        for path in (LINK, CLOSER, 'rust/crucible-ffi/src/plugin.rs'):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / path, root / path)
        if name != 'control':
            path, old, new = MUTANTS[name]
            source = (root / path).read_text()
            if source.count(old) != 1:
                return name, None, f'the text occurs {source.count(old)} times in {path}'
            (root / path).write_text(source.replace(old, new))
        result = subprocess.run([sys.executable, '-B', str(HERE / 'replay.py'), '--root', str(root)],
                                capture_output=True, text=True)
        out = result.stdout + result.stderr
        if 'FAIL build' in out:
            return name, None, 'it does not compile\n' + out[-2000:]
        signs = [line for line in out.splitlines() if line.startswith('FAIL') or 'ERROR: AddressSanitizer' in line or
                 'runtime error' in line]
        return name, result.returncode, signs[0].replace(scratch + '/', '') if signs else next((line for line in out.splitlines() if 'agree' in line), out.strip()[:200])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    names = args.names or ['control', *MUTANTS]
    failed = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for name, code, sign in pool.map(run_one, names):
            good = code is not None and (code == 0) == (name == 'control')
            failed += not good
            verdict = 'ERROR' if code is None else ('passed' if code == 0 else 'caught')
            print(f'{"ok  " if good else "BAD "} {name}: {verdict}: {sign}', flush=True)
    print(f'{len(names) - failed} of {len(names)} results are as expected')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
