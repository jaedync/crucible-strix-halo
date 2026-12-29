#!/usr/bin/env python3
"""Apply one real-header mutation at a time in a private copy and confirm replay catches every change."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import HERE, REPO, build, encode_traces, run

UMA_RING = 'engine/gfx1151/uma_ring.h'
PLE_HOST = 'engine/model/flashnext/ple_host.h'


def mutations():
    return {
        'uma-seq-unsigned': (
            UMA_RING,
            'return static_cast<int32_t>(current - target) >= 0;',
            'return current >= target;',
        ),
        'uma-wait-ignore-err': (
            UMA_RING,
            'if (err != 0u || UmaSeqReached(seq, target_seq)) return err;',
            '(void)err; if (UmaSeqReached(seq, target_seq)) return 0u;',
        ),
        'uma-wait-timeout-zero': (
            UMA_RING,
            'return cas_err(expected, kUmaErrTimeout) ? kUmaErrTimeout : expected;',
            '(void)cas_err(expected, kUmaErrTimeout); return 0u;',
        ),
        'uma-wait-overwrite-cas': (
            UMA_RING,
            'return cas_err(expected, kUmaErrTimeout) ? kUmaErrTimeout : expected;',
            '(void)cas_err(expected, kUmaErrTimeout); return kUmaErrTimeout;',
        ),
        'uma-state-ignore-error': (
            UMA_RING,
            'if (error_ != 0u) return UmaRingStatus::kError;',
            '(void)error_;',
        ),
        'uma-mark-error-overwrite': (
            UMA_RING,
            'if (error_ == 0u) error_ = err;',
            'error_ = err;',
        ),
        'ple-double-start': (
            PLE_HOST,
            'if (front_job_) throw std::logic_error("PLE gather started twice");',
            '(void)front_job_;',
        ),
        'ple-front-skip-error-store': (
            PLE_HOST,
            'if (args.error_ptr) __atomic_store_n(args.error_ptr, 0xDEAD0011u, __ATOMIC_RELEASE);',
            '(void)args.error_ptr;',
        ),
        'ple-front-skip-signal-store': (
            PLE_HOST,
            'if (args.signal_ptr) __atomic_store_n(args.signal_ptr, args.signal_val, __ATOMIC_RELEASE);',
            '(void)args.signal_ptr;',
        ),
        'ple-pause-no-inc': (
            PLE_HOST,
            'table_.gathers_.fetch_add(1);',
            '(void)table_;',
        ),
        'ple-pause-no-notify': (
            PLE_HOST,
            'if (table_.gathers_.fetch_sub(1) == 1) table_.pause_cv_.notify_all();',
            'table_.gathers_.fetch_sub(1);',
        ),
        'ple-drain-skip-wait': (
            PLE_HOST,
            'front_finished_.wait(lock, [&] { return front_done_; });',
            '(void)front_done_;',
        ),
        'ple-pool-no-wait': (
            PLE_HOST,
            'done_.wait(lock, [&] { return pending_ == 0; });',
            '(void)pending_;',
        ),
        'ple-pool-no-join-on-throw': (
            PLE_HOST,
            'RunPart(job, 0);',
            'job(0);',
        ),
        'ple-hint-skip-stop': (
            PLE_HOST,
            'if (hint_stop_) return;\n      if (gathers_.load()) {',
            '(void)hint_stop_;\n      if (gathers_.load()) {',
        ),
        'ple-hint-skip-pause-check': (
            PLE_HOST,
            'if (gathers_.load()) {',
            'if (false) {',
        ),
        'ple-hint-unlock-issue': (
            PLE_HOST,
            'HintRow(rows[i++]);',
            'lock.unlock(); HintRow(rows[i++]);',
        ),
        'ple-hint-unlock-drain': (
            PLE_HOST,
            'DrainOneSent(sent);',
            'lock.unlock(); DrainOneSent(sent);',
        ),
        'ple-hint-clear-idle': (
            PLE_HOST,
            'hint_wake_.wait(lock,',
            'if (hint_pos_ >= hints_.size()) sent.clear();\n          hint_wake_.wait(lock,',
        ),
        'ple-hint-pop-newest': (
            PLE_HOST,
            'sent.pop_front();',
            'sent.pop_back();',
        ),
        'ple-hint-no-reservation': (
            PLE_HOST,
            'sent.push_back(rows[i]);',
            '(void)sent;',
        ),
        'ple-stop-no-pause-wake': (
            PLE_HOST,
            '    pause_cv_.notify_all();',
            '    (void)pause_cv_;',
        ),
        'ple-pause-ignore-stop': (
            PLE_HOST,
            'return hint_stop_ || !gathers_.load();',
            'return !gathers_.load();',
        ),
    }


def replace_once(source, old, new, rel):
    count = source.count(old)
    if count != 1 or old == new:
        raise ValueError(f'Expected one occurrence in {rel}, found {count}: {old}')
    return source.replace(old, new, 1)


def copy_headers(root):
    for rel in (UMA_RING, PLE_HOST):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)


def exercise(parent, name, mutation, wire, sanitizer):
    with tempfile.TemporaryDirectory(prefix=name + '-', dir=parent) as directory:
        root = Path(directory)
        copy_headers(root)
        if mutation:
            rel, old, new = mutation
            target = root / rel
            target.write_text(replace_once(target.read_text(encoding='utf-8'), old, new, rel), encoding='utf-8')
        binary = root / 'replay_driver'
        build(root, binary, sanitizer=sanitizer)
        result = run(binary, wire)
    if result.returncode == 0:
        if not mutation:
            print('PASS unchanged control:', result.stdout.strip(), flush=True)
            return True
        print('SURVIVED', name, flush=True)
        return False
    mismatch = next((line for line in result.stderr.splitlines() if line.startswith('MISMATCH ')), None)
    if mutation and result.returncode == 42 and mismatch:
        print('caught', name, mismatch, flush=True)
        return True
    raise RuntimeError(f'{name}: unexpected exit {result.returncode}\n{result.stderr[-2000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--sanitizer', choices=('asan', 'tsan', 'none'), default='asan')
    args = parser.parse_args()
    changes = mutations()
    names = args.names or list(changes)
    if set(names) - changes.keys() or len(set(names)) != len(names):
        parser.error('Specify unique names from mutations().')
    wire = encode_traces(HERE / 'traces.itf.jsonl.gz')
    if args.build:
        args.build.mkdir(parents=True, exist_ok=True)
    exercise(args.build, 'control', None, wire, args.sanitizer)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(exercise, args.build, name, changes[name], wire, args.sanitizer) for name in names]
        caught = sum(future.result() for future in futures)
    print(f'{caught} of {len(names)} code mutants caught', flush=True)
    return int(caught != len(names))


if __name__ == '__main__':
    sys.exit(main())
