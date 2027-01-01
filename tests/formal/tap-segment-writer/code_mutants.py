#!/usr/bin/env python3
"""Changes one place of the real header in a private copy, one change at a time, and checks that the replay finds each.

Usage: python3 tests/formal/tap-segment-writer/code_mutants.py [NAME ...] [--jobs N] [--sanitizer asan|tsan|none]

A change must match the header at exactly one place. A caught change is a MISMATCH line with exit code 42.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from replay import MODELS, REPO, SANITIZERS, build, encode, run, scratch_parent

HEADER = 'engine/runtime/tap_segment_writer.h'
NEEDED = (HEADER, 'engine/runtime/sha256.h')

LOCK = '    io_detail::ScopedFlock lock(dir_fd_.fd);\n'
STUCK = '    needs_recover_ = true;\n    VerifyUnchangedIndexLocked();\n'
CUT = '''    if (cur_size > offset) io_detail::FtruncateRetry(active_seg_fd_.fd, offset);
    try {
      WriteRecordBytes(rec, offset);
'''
CUT_AFTER = '''    const uint64_t end = offset + rec.total_bytes;
    try {
      WriteRecordBytes(rec, offset);
      if (cur_size > end) io_detail::FtruncateRetry(active_seg_fd_.fd, end);
'''
SEGMENT_SYNC = '    if (first_off == 0) io_detail::FsyncRetry(dir_fd_.fd);\n'
NEXT_ENTRIES = '''    std::vector<Tsv2IndexEntry> next_entries;
    next_entries.reserve(committed_.size() + pending_.size());
    next_entries.insert(next_entries.end(), committed_.begin(), committed_.end());
    for (const BufferedRecord& rec : pending_) next_entries.push_back(rec.entry);
    PublishIndexLocked(next_entries);
'''
STAGING_SYNC = ('  FsyncRetry(fd.fd);\n  fd.Close();\n', '  fd.Close();\n')
NAME_SYNC = ('  renamed = true;\n  FsyncRetry(dir_fd);\n', '  renamed = true;\n')

# model: {name: (text of the code, text of the change)}. The names that start with before- are the code of commit 2c66375, which
# the fixes of this suite changed.
MUTANTS = {
    'writers': {
        'before-flush-index': (STUCK, '    needs_recover_ = true;\n'),
        'before-flush-end': ('    VerifyBufferedEndLocked();\n    VerifyBufferedHeadersLocked();\n', '    VerifyBufferedHeadersLocked();\n'),
        'before-flush-headers': ('    VerifyBufferedEndLocked();\n    VerifyBufferedHeadersLocked();\n', '    VerifyBufferedEndLocked();\n'),
        'before-append-end': ('      VerifyUnchangedIndexLocked();\n      VerifyBufferedEndLocked();\n', '      VerifyUnchangedIndexLocked();\n'),
        'before-name-check': ('!ActiveSegmentIsInStoreLocked() ||\n        ', ''),
        'before-reopen': (' && ActiveSegmentIsInStoreLocked()) return;', ') return;'),
        'name-of-another-file': (' &&\n           open_file.st_dev == named_file.st_dev && open_file.st_ino == named_file.st_ino;', ';'),
        'before-reseal': ('    if (first_off == 0 && !committed_.empty()) SealCommittedSegmentLocked(committed_.back());\n', ''),
        'before-cut-first': (CUT, CUT_AFTER),
        'before-failed-write': ('while (::ftruncate(active_seg_fd_.fd, static_cast<off_t>(offset)) != 0 && errno == EINTR) {', 'while (false) {'),
        'before-stuck': (STUCK, '    VerifyUnchangedIndexLocked();\n'),
        'before-staging-name': ('raw.data(), raw.size(), kIndexStagingName);', 'raw.data(), raw.size());'),
        'before-recover-staging': ('    RemoveIndexStagingLocked();\n    io_detail::FsyncRetry', '    io_detail::FsyncRetry'),
        'publish-with-old-staging': ('    RemoveIndexStagingLocked();\n    io_detail::AtomicPublishAt', '    io_detail::AtomicPublishAt'),
        'shared-lock': ('while (::flock(fd, LOCK_EX) != 0) {', 'while (::flock(fd, LOCK_SH) != 0) {'),
        'open-without-lock': (LOCK + '    if (!tsv2_detail::ExistsAtNoFollow', '    if (!tsv2_detail::ExistsAtNoFollow'),
        'append-without-lock': (LOCK + '    RequireRecoveredLocked();\n    if (pending_.empty()) {', '    RequireRecoveredLocked();\n    if (pending_.empty()) {'),
        'flush-without-lock': (LOCK + '    RequireRecoveredLocked();\n    if (pending_.empty()) return;', '    RequireRecoveredLocked();\n    if (pending_.empty()) return;'),
        'recover-without-lock': (LOCK + '    active_seg_fd_.Close();', '    active_seg_fd_.Close();'),
        'append-skips-index-check': ('      VerifyUnchangedIndexLocked();\n      VerifyBufferedEndLocked();\n', '      VerifyBufferedEndLocked();\n'),
        'append-keeps-old-index': ('    if (pending_.empty()) {\n      RefreshLocked();\n    } else {', '    if (!pending_.empty()) {'),
        'append-after-failed-flush': ('    RequireRecoveredLocked();\n    if (pending_.empty()) {', '    if (pending_.empty()) {'),
        'flush-after-failed-flush': ('    RequireRecoveredLocked();\n    if (pending_.empty()) return;', '    if (pending_.empty()) return;'),
        'budget-skips-group': ('stats_.committed_segment_bytes + stats_.pending_segment_bytes;', 'stats_.committed_segment_bytes;'),
        'budget-skips-index': ('data_used + next_record_bytes > options_.max_store_bytes - next_index;', 'data_used + next_record_bytes > options_.max_store_bytes;'),
        'budget-one-row-short': ('(committed_.size() + pending_.size() + 1u) * kTsi2RowBytes + 4u;', '(committed_.size() + pending_.size()) * kTsi2RowBytes + 4u;'),
        'budget-drops-group': ('      if (!pending_.empty()) FlushLocked();\n      throw StoreBudget', '      throw StoreBudget'),
        'full-index-drops-group': ('      if (!pending_.empty()) FlushLocked();\n      throw std::runtime_error("Full', '      throw std::runtime_error("Full'),
        'full-index-one-row-late': ('+ next_count * kTsi2RowBytes + 4u >', '+ (next_count - 1u) * kTsi2RowBytes + 4u >'),
        'rollover-drops-group': ('      if (!pending_.empty()) FlushLocked();\n      return {number', '      return {number'),
        'rollover-too-early': ('if (end + record_size > options_.max_segment_bytes) {', 'if (end + record_size >= options_.max_segment_bytes) {'),
        'recover-keeps-orphan': ('    RemoveOrphanSegmentLocked(next_orphan);\n', '    (void)next_orphan;\n'),
        'recover-keeps-tail': ('      SealCommittedSegmentLocked(committed_.back());\n      next_orphan', '      next_orphan'),
        'recover-removes-committed': ('next_orphan = committed_.back().file_num + 1u;', 'next_orphan = committed_.back().file_num;'),
        'recover-keeps-group': ('    pending_.clear();\n    stats_.pending_segment_bytes = 0;\n    RefreshLocked();\n    uint32_t', '    stats_.pending_segment_bytes = 0;\n    RefreshLocked();\n    uint32_t'),
        'recover-keeps-group-bytes': ('    stats_.pending_segment_bytes = 0;\n    RefreshLocked();\n    uint32_t', '    RefreshLocked();\n    uint32_t'),
        'recover-keeps-file': ('    active_seg_fd_.Close();\n    pending_.clear();', '    pending_.clear();'),
        'recover-keeps-old-index': ('    RefreshLocked();\n    uint32_t', '    uint32_t'),
        'recover-stays-stuck': ('    needs_recover_ = false;\n  }\n\n  // Flushes buffered', '  }\n\n  // Flushes buffered'),
        'group-one-late': ('if (pending_.size() >= options_.sync_group_records ||', 'if (pending_.size() > options_.sync_group_records ||'),
        'flush-keeps-group-bytes': ('    stats_.pending_segment_bytes = 0;\n    RefreshLocked();\n    needs', '    RefreshLocked();\n    needs'),
        'close-keeps-file': ('    Flush();\n    active_seg_fd_.Close();', '    Flush();'),
    },
    'durability': {
        'before-stuck': (STUCK, '    VerifyUnchangedIndexLocked();\n'),
        'before-parent-sync': ('    if (create) SyncParentFolder(fd.fd);\n', ''),
        'before-seal-sync': ('    io_detail::FdatasyncRetry(fd.fd);\n    ++stats_', '    if (size > end) io_detail::FdatasyncRetry(fd.fd);\n    ++stats_'),
        'before-open-sync': ('      io_detail::FsyncRetry(dir_fd_.fd);\n    }\n    RefreshLocked();', '    }\n    RefreshLocked();'),
        'before-recover-sync': ('    io_detail::FsyncRetry(dir_fd_.fd);\n    needs_recover_ = false;', '    needs_recover_ = false;'),
        'before-recover-staging': ('    RemoveIndexStagingLocked();\n    io_detail::FsyncRetry', '    io_detail::FsyncRetry'),
        'before-reseal': ('    if (first_off == 0 && !committed_.empty()) SealCommittedSegmentLocked(committed_.back());\n', ''),
        'no-data-sync': ('    io_detail::FdatasyncRetry(active_seg_fd_.fd);\n', ''),
        'no-segment-sync': (SEGMENT_SYNC, ''),
        'segment-sync-after-publish': (SEGMENT_SYNC + NEXT_ENTRIES, NEXT_ENTRIES + SEGMENT_SYNC),
        'staging-not-synced': STAGING_SYNC,
        'name-not-synced': NAME_SYNC,
        'failed-staging-stays': ('if (!renamed) ::unlinkat(dir_fd, name.c_str(), 0);', '(void)renamed;'),
        'data-sync-error-ignored': ('    ThrowErrno("fdatasync");\n', '    return;\n'),
        'sync-error-ignored': ('    ThrowErrno("fsync");\n', '    return;\n'),
        'open-sync-error-ignored': ('      io_detail::FsyncRetry(dir_fd_.fd);\n    }\n    RefreshLocked();', '      (void)::fsync(dir_fd_.fd);\n    }\n    RefreshLocked();'),
        'parent-sync-error-ignored': ('    if (errno == EINVAL) return;\n    ThrowErrno("fsync(parent)");', '    return;'),
        'seal-without-sync': ('    io_detail::FdatasyncRetry(fd.fd);\n    ++stats_', '    ++stats_'),
        'seal-without-cut': ('    if (size > end) io_detail::FtruncateRetry(fd.fd, end);\n', ''),
        'recover-keeps-orphan': ('    RemoveOrphanSegmentLocked(next_orphan);\n', '    (void)next_orphan;\n'),
        'recover-stays-stuck': ('    needs_recover_ = false;\n  }\n\n  // Flushes buffered', '  }\n\n  // Flushes buffered'),
    },
    'spool': {
        'staging-not-synced': STAGING_SYNC,
        'name-not-synced': NAME_SYNC,
        'one-staging-name': ('const std::string& tmp = RandomPendingName()) {', 'const std::string& tmp = ".pending-spool") {'),
        'recover-removes-all-staging': (
            '    if (::unlinkat(dir_fd_.fd, kIndexStagingName, 0) != 0 && errno != ENOENT) io_detail::ThrowErrno("unlinkat(staging)");\n',
            '    for (const auto& item : std::filesystem::directory_iterator(folder_)) {\n'
            '      if (item.path().filename().string().starts_with(".pending-")) std::filesystem::remove(item.path());\n    }\n'),
        'sync-error-ignored': ('    ThrowErrno("fsync");\n', '    return;\n'),
        'rename-error-ignored': ('  if (::renameat(dir_fd, tmp.c_str(), dir_fd, target_name.c_str()) != 0) ThrowErrno("renameat");\n',
                                 '  (void)::renameat(dir_fd, tmp.c_str(), dir_fd, target_name.c_str());\n'),
        'write-in-place': ('ScopedFd fd(::openat(dir_fd, tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));',
                           'ScopedFd fd(::openat(dir_fd, target_name.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600));'),
    },
}


def changed_header(model, name, change):
    text = (REPO / HEADER).read_text(encoding='utf-8')
    if not change:
        return text
    old, new = change
    if text.count(old) != 1 or old == new:
        raise ValueError(f'{model} {name}: expected one place, found {text.count(old)}: {old}')
    return text.replace(old, new)


def check_distinct(chosen):
    """Two changes of one model with the same result would count one mistake two times."""
    seen = {}
    for model, name, change in chosen:
        other = seen.setdefault((model, changed_header(model, name, change)), name)
        if other != name:
            raise ValueError(f'{model}: {other} and {name} are the same change')


def exercise(folder, model, name, change, wire, sanitizer):
    root = Path(folder) / f'{model}-{name}'
    for part in NEEDED:
        (root / part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / part, root / part)
    try:
        (root / HEADER).write_text(changed_header(model, name, change), encoding='utf-8')
        build(model, root, root / 'replay', sanitizer)
        result = run(root / 'replay', wire, model)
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
    check_distinct(chosen)
    models = sorted({model for model, _, _ in chosen}, key=MODELS.index)
    wires = {model: encode(model) for model in models}
    with tempfile.TemporaryDirectory(prefix='tap-writer-mutants.', dir=scratch_parent()) as folder, \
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
