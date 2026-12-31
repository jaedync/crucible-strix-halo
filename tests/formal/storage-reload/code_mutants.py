#!/usr/bin/env python3
"""Changes one line of a real header in a private copy, one change at a time, and checks that the replay finds each.

Usage: python3 tests/formal/storage-reload/code_mutants.py [NAME ...] [--jobs N] [--sanitizer asan|tsan|none]

A change must match its header at exactly one place. A caught change is a MISMATCH line with exit code 42.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import MODELS, REPO, SANITIZERS, build, encode, run, scratch_parent

GROUP = 'engine/runtime/charge_group.h'
DISK = 'engine/runtime/state_disk.h'
DISK_IO = 'engine/runtime/state_disk_io.h'
SIBLINGS = 'engine/runtime/state_siblings.h'
AHEAD = 'engine/runtime/kv_read_ahead.h'
SPILL = 'engine/runtime/kv_spill_io.h'
POOL = 'engine/runtime/kv_page_pool.h'
SEGMENTS = 'engine/runtime/kv_page_pool_segments.h'

# model: {name: (header, text of the code, text of the change)}. The names that start with before- are the code of commit
# 6fc8a9e, which the fixes of this suite changed.
MUTANTS = {
    'charges': {
        'before-stop-skips-ledger': (
            DISK, '      StateFd ledger = OpenStateLock(root_fd_.Get(), /*make=*/true, "write-ledger");',
            '      if (stopping_.load(std::memory_order_relaxed)) return {false, today, bytes};\n'
            '      StateFd ledger = OpenStateLock(root_fd_.Get(), /*make=*/true, "write-ledger");'),
        'before-day-of-the-start': (DISK, '      today = options_.today();\n', ''),
        'before-failed-bytes-lost': (DISK, 'day_owed_ = StateBytesAdd(day_owed_, bytes);', '(void)day_owed_;'),
        'before-throw-skips-count': (DISK, '      CountCharge(bytes, {});\n      throw;', '      throw;'),
        'before-stop-drops-owed': (DISK, 'Contain([&] { ChargeOwedAtStop(); });', ''),
        'before-admit-without-owed': (DISK_IO, 'StateBytesAdd(shared.total, day_owed_)', 'shared.total'),
        'late-failure-lost': (DISK, 'if (day_ == owed_day) day_owed_ -=', 'day_owed_ -='),
        'owed-charged-two-times': (DISK, 'if (day_ == owed_day) day_owed_ -= std::min(owed, day_owed_);', '(void)day_owed_;'),
        'owed-not-in-update': (DISK, 'LedgerUpdate(StateBytesAdd(sum, owed), last)', 'LedgerUpdate(sum, last)'),
        'owed-into-next-day': (DISK, 'day_written_ = day_read_ = day_local_written_ = day_owed_ = 0;',
                               'day_written_ = day_read_ = day_local_written_ = 0;'),
        'count-without-owed': (DISK, 'StateBytesAdd(res.total, day_owed_)', 'res.total'),
        'old-day-in-new-count': (DISK, 'if (res.day.empty() || res.day == day_) {', 'if (true) {'),
        'ledger-keeps-old-day': (DISK, 'if (day_tok == today && !num_tok.empty()) {', 'if (!num_tok.empty()) {'),
        'two-updates-at-once': (GROUP, 'mine->state != State::Running : !busy_; });', 'mine->state != State::Running : true; });'),
        'retries-at-once': (GROUP, 'changed_.wait(lock, [&] { return !busy_; });', '(void)changed_;'),
        'group-stays-open': (GROUP, 'open_.reset();', '(void)open_;'),
        'notify-one': (GROUP, 'owner_.changed_.notify_all();', 'owner_.changed_.notify_one();'),
        'failed-group-is-done': (GROUP, 'group_->state = State::Failed;', 'group_->state = State::Done;'),
        'turn-stays-busy': (GROUP, 'owner_.busy_ = false;', '(void)owner_.busy_;'),
        'retry-takes-group': (GROUP, 'return update(bytes);', 'return update(mine->bytes);'),
        'failed-result-is-done': (GROUP, 'if (!ok) return result;', '(void)ok;'),
    },
    'sibling_counts': {
        'before-clock-after-walk': (SIBLINGS, 'Walk::Settled(directory, clock_ns)', 'Walk::Settled(directory, Walk::ClockNs())'),
        'before-unread-files-kept': (SIBLINGS, 'all_read &= errno == 0 || errno == ENOENT;', ''),
        'keep-without-settle': (SIBLINGS, ' && Walk::Settled(directory, clock_ns))', ')'),
        'stat-after-walk': (SIBLINGS, 'if (known && all_read && !folder.Empty() && Walk',
                            'if (known && all_read && ::fstat(at, &directory) == 0 && !folder.Empty() && Walk'),
        'reuse-ignores-time': (SIBLINGS, 'modified_ns == ModifiedNs(now) && changed_ns == ChangedNs(now)', 'true'),
        'forced-scan-reuses': (SIBLINGS, 'if (reuse && known && walked != walks_.end()', 'if (known && walked != walks_.end()'),
        'removal-on-kept-count': (SIBLINGS, '      folders = Scan();\n      total = sum(folders);\n', ''),
        'held-folder-counts': (SIBLINGS, 'if (::flock(lock.Get(), LOCK_SH | LOCK_NB) != 0) return false;',
                               '(void)::flock(lock.Get(), LOCK_SH | LOCK_NB);'),
        'held-folder-stays-kept': (SIBLINGS, 'std::erase_if(walks_, [&](const auto& walk) { return !found.contains(walk.first); });',
                                   '(void)found;'),
        'old-count-stays': (SIBLINGS, 'if (walked != walks_.end()) walks_.erase(walked);', ''),
        'removed-folder-stays-kept': (SIBLINGS, 'if (folder.gone) walks_.erase(folder.name);', ''),
        'removed-bytes-count': (SIBLINGS, 'total -= std::min(total, folder.bytes);', ''),
        'reuse-over-the-cap': (SIBLINGS, '!force && !StateBytesOver(budget, own, Bytes(), need);', '!force;'),
    },
    'kv_reload': {
        'caller-leaves-its-item': (AHEAD, 'if (claimed_ <= item) {', 'if (claimed_ < item) {'),
        'window-too-long': (AHEAD, '(head_ ? head_ - 1 : 0) + slots_.size()', 'head_ + slots_.size()'),
        'window-too-short': (AHEAD, '(head_ ? head_ - 1 : 0) + slots_.size()', '(head_ ? head_ - 1 : 0) + slots_.size() - 1'),
        'no-notify-of-free-slot': (AHEAD, 'work_.notify_all();  // the slot', '(void)work_;  // the slot'),
        'no-notify-of-result': (AHEAD, 'done_.notify_one();', '(void)done_;'),
        'no-notify-of-stop': (AHEAD, '    work_.notify_all();\n    for (std::thread', '    for (std::thread'),
        'stop-not-seen': (AHEAD, 'if (stop_ || claimed_ == count_) return;', 'if (claimed_ == count_) return;'),
        'slot-not-marked': (AHEAD, 'slot.state = State::Reading;', '(void)slot;'),
        'failed-read-is-read': (AHEAD, 'slot.state = read ? State::Read : State::NotRead;', 'slot.state = State::Read, (void)read;'),
        'caller-does-not-wait': (AHEAD, 'done_.wait(lock, [&] { return slot.state != State::Reading; });', '(void)done_;'),
        'result-before-lock': (AHEAD, '      lock.lock();\n      slot.state = read ? State::Read : State::NotRead;',
                               '      slot.state = read ? State::Read : State::NotRead;\n      lock.lock();'),
        'evicted-page-is-hit': (SPILL, 'if (file && store_.TouchDiskEntry(store_.PageFileStem(key) + ".kvp")) {', 'if (file) {'),
        'hit-not-counted': (SPILL, '        store_.pages_reloaded_.fetch_add(1, std::memory_order_relaxed);\n        return file',
                            '        return file'),
        'early-read-moves-lru': (SPILL, 'if (!DiskGeneration(name)) return false;', 'if (!TouchDiskEntry(name)) return false;'),
        'touch-keeps-order': (SPILL, 'protected_lru_.splice(protected_lru_.end(), protected_lru_, it->second.it);', ''),
    },
    'cold_pages': {
        'clear-keeps-segment-count': (POOL, '    --SegmentForPage(page_id).pages_expired;\n', ''),
        'clear-keeps-pool-count': (POOL, '    --expired_cold_pages_;\n', ''),
        'clear-keeps-age': (POOL, '    page.cold_since_s = -1.0;\n', ''),
        'clear-keeps-mark': (POOL, '    page.expired = false;\n', ''),
        'age-scan-misses-segment-count': (
            SEGMENTS, 'config_.cold_max_idle_seconds) continue;\n    page.expired = true;\n    ++expired_cold_pages_;\n'
            '    ++SegmentForPage(static_cast<int32_t>(pid)).pages_expired;',
            'config_.cold_max_idle_seconds) continue;\n    page.expired = true;\n    ++expired_cold_pages_;'),
        'reach-scan-misses-segment-count': (
            SEGMENTS, '      ++SegmentForPage(static_cast<int32_t>(pid)).pages_expired;\n      ++found;', '      ++found;'),
        'reach-scan-skips-expired-count': (SEGMENTS, 'seg.pages_cold - (with_expired ? 0 : seg.pages_expired)',
                                           'seg.pages_cold - seg.pages_expired'),
        'age-scan-stops-early': (SEGMENTS, 'for (; left > 0 && next < segment_end; ++next) {',
                                 'for (; left > 1 && next < segment_end; ++next) {'),
        'scan-counts-skipped-pages': (
            SEGMENTS, 'if (page.state != PageState::ColdCached || (page.expired && !with_expired)) continue;\n        --left;',
            'if (--left; page.state != PageState::ColdCached || (page.expired && !with_expired)) continue;'),
        'scan-skips-last-segment': (SEGMENTS, 'if (segment == pool.segments_.size()) return false;',
                                    'if (segment + 1 >= pool.segments_.size()) return false;'),
        'age-one-scan-late': (SEGMENTS, 'if (now_s - page.cold_since_s < config_.cold_max_idle_seconds) continue;',
                              'if (now_s - page.cold_since_s <= config_.cold_max_idle_seconds) continue;'),
        'reach-scan-takes-stored': (SEGMENTS, ' || nodes_[page.tree_node].reach_mark == reach_scan_) continue;', ') continue;'),
        'move-loses-cold-count': (SEGMENTS, '--from.pages_cold, ++to.pages_cold;', '--from.pages_cold;'),
    },
}


def mutate(root, change):
    header, old, new = change
    path = root / header
    text = path.read_text(encoding='utf-8')
    if text.count(old) != 1 or old == new:
        raise ValueError(f'{header}: expected one place, found {text.count(old)}: {old}')
    path.write_text(text.replace(old, new), encoding='utf-8')


def exercise(folder, model, name, change, wire, sanitizer):
    root = Path(folder) / f'{model}-{name}'
    shutil.copytree(REPO / 'engine', root / 'engine', ignore=lambda _, names: [n for n in names if n.endswith('.cpp')])
    try:
        if change:
            mutate(root, change)
        program = root / 'replay'
        build(model, root, program, sanitizer)
        result = run(program, wire)
    finally:
        shutil.rmtree(root)
    lines = result.stderr.splitlines()
    found = next((line for line in lines if line.startswith('MISMATCH ')), None)
    if change and result.returncode == 42 and found:
        print(f'caught {model} {name}: {found[9:]}', flush=True)
        return True
    if result.returncode == 0:
        print(f'SURVIVED {model} {name}' if change else f'unchanged {result.stdout.splitlines()[0]}', flush=True)
        return not change
    raise RuntimeError(f'{model} {name}: unexpected exit {result.returncode}\n{result.stderr[-3000:]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help='a model or a change')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--sanitizer', choices=tuple(SANITIZERS), default='asan')
    options = parser.parse_args()
    known = set(MODELS) | {name for changes in MUTANTS.values() for name in changes}
    if unknown := set(options.names) - known:
        parser.error('unknown: ' + ', '.join(sorted(unknown)))
    chosen = [(model, name, change) for model in MODELS for name, change in MUTANTS[model].items()
              if not options.names or model in options.names or name in options.names]
    models = sorted({model for model, _, _ in chosen}, key=MODELS.index)
    wires = {model: encode(model) for model in models}
    with tempfile.TemporaryDirectory(prefix='storage-reload-mutants.', dir=scratch_parent()) as folder, \
            ThreadPoolExecutor(max_workers=options.jobs) as pool:
        def start(model, name, change):
            return pool.submit(exercise, folder, model, name, change, wires[model], options.sanitizer)
        controls = [start(model, 'control', None) for model in models]
        if not all(job.result() for job in controls):
            return 1
        caught = sum(job.result() for job in [start(*one) for one in chosen])
    print(f'{caught} of {len(chosen)} changes caught')
    return int(caught != len(chosen))


if __name__ == '__main__':
    sys.exit(main())
