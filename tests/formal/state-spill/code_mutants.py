#!/usr/bin/env python3
"""Changes one guard at a time in a copy of the headers and shows that the conformance replay finds the change.

Usage: python3 tests/formal/state-spill/code_mutants.py [NAME ...]

The copy is a temporary folder: the repository stays as it is. Two mutants run at a time, each
against the traces of the model that has the guard.
Exit 0: the replay finds each change.
"""
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import REPO, build, run, scratch_parent

SIBLINGS, STORE, POLICY, LEDGER = 'state_siblings.h', 'kv_spill_io.h', 'kv_spill_policy.h', 'kv_write_ledger.h'
OTHER_MODEL = {'trim-before-own-count': 'siblings'}  # the others: see model_of

# name: (file, old text that is in one place, new text)
MUTANTS = {
    'hold-skips-lock-name': (SIBLINGS, 'else if (!StateLockNamed(hold.folder.Get(), lock.Get()))', 'else if (false)'),
    'hold-ignores-busy-lock': (SIBLINGS, 'else if (::flock(lock.Get(), LOCK_EX | LOCK_NB) != 0)',
                               'else if (::flock(lock.Get(), LOCK_EX | LOCK_NB) != 0 && false)'),
    'scan-ignores-hold': (SIBLINGS, 'if (::flock(lock.Get(), LOCK_SH | LOCK_NB) != 0) return false;',
                          '::flock(lock.Get(), LOCK_SH | LOCK_NB);'),
    'hold-ignores-busy-folder': (SIBLINGS, 'else if (::flock(hold.folder.Get(), LOCK_EX | LOCK_NB) != 0)',
                                 'else if (::flock(hold.folder.Get(), LOCK_EX | LOCK_NB) != 0 && false)'),
    'hold-drops-folder-lock': (SIBLINGS, '        hold.lock = std::move(lock);', '        ::flock(hold.folder.Get(), LOCK_UN);\n        hold.lock = std::move(lock);'),
    'failed-hold-keeps-folder-lock': (SIBLINGS, '      ::flock(hold.folder.Get(), LOCK_UN);\n',
                                      '      static std::vector<StateFd> kept;\n      kept.push_back(std::move(hold.folder));\n'),
    'remove-ignores-busy-folder': (SIBLINGS, 'if (::flock(at, LOCK_EX | LOCK_NB) == 0) break;', 'if (::flock(at, LOCK_EX | LOCK_NB) == 0 || true) break;'),
    'remove-ignores-busy-lock': (SIBLINGS, 'if (++held == kHeldTries) return EBUSY;', 'if (++held == kHeldTries) break;'),
    'remove-takes-scan-for-hold': (SIBLINGS, 'if (tries <= 0) return EWOULDBLOCK;', 'if (tries <= 0) return EBUSY;'),
    'remove-skips-lock-name': (SIBLINGS, 'return StateLockNamed(at, lock) ? 0 : ENOENT;', 'return 0;'),
    'removal-counts-old-scan': (SIBLINGS, 'UnlinkTierFiles(at.Get(), folder, folder.removed_files);\n', 'KeepRest(folder);\n'),
    'remove-unlocks-early': (SIBLINGS, 'if (::unlinkat(at.Get(), kStateLockName, 0) != 0',
                             'lock = StateFd();\n      if (::unlinkat(at.Get(), kStateLockName, 0) != 0'),
    'remove-leaves-lock-file': (SIBLINGS, 'if (::unlinkat(at.Get(), kStateLockName, 0) != 0', 'if (errno'),
    'full-disk-takes-two-files': (SIBLINGS, 'UnlinkTierFiles(at, folder, 1)', 'UnlinkTierFiles(at, folder, 2)'),
    'left-bytes-lost': (SIBLINGS, 'if (Remove(folder, "cap")) total += folder.left_bytes;', 'Remove(folder, "cap");'),
    'trim-before-own-count': (STORE, '    ScanExistingFiles();\n    siblings_->Trim(disk_used_bytes_, 0, cfg_.max_disk_bytes, /*force=*/true);\n',
                              '    siblings_->Trim(disk_used_bytes_, 0, cfg_.max_disk_bytes, /*force=*/true);\n    ScanExistingFiles();\n'),
    'start-leaves-staging': (STORE, '        ::unlinkat(dir_fd_.Get(), name.c_str(), 0);\n        continue;', '        continue;'),
    'full-disk-leaves-staging': (STORE, 'if (!ok) {\n      ::unlinkat(dir_fd_.Get(), tmp_name.c_str(), 0);', 'if (!ok) {'),
    'record-skips-cap': (STORE, '    EnforceDiskCapLocked(bytes);\n', ''),
    'success-without-write': (STORE, 'job.aux_ticket, ok, ok ?', 'job.aux_ticket, true, ok ?'),
    'stop-drops-queue': (STORE, 'if (stop_ && (paused_for_test_ || queue_.empty())) return;', 'if (stop_) return;'),
    'reload-skips-digest': (STORE, 'return std::memcmp(digest.data(), ', 'return true || std::memcmp(digest.data(), '),
    'reload-removes-newer-file': (STORE, 'if (it == disk_map_.end() || it->second.it->generation != generation) return;', 'if (it == disk_map_.end()) return;'),
    'read-error-removes-file': (STORE, 'if (state == FileState::GoneOrWrong) RemoveDiskEntry', 'if (state != FileState::Good) RemoveDiskEntry'),
    'ledger-ignores-busy-lock': (LEDGER, 'error != EWOULDBLOCK || !tries', 'error != EWOULDBLOCK || !tries) return lock; else if (false'),
    'ledger-keeps-staging': (LEDGER, '    Sweep();\n', ''),
    'ledger-counts-twice': (LEDGER, '    if (!error) pending_.bytes = 0;\n', ''),
    'ledger-busy-lock-drops-bytes': (LEDGER, '    return error ? KvDayWrites{} : file;', '    if (error) pending_.bytes = 0;\n    return error ? KvDayWrites{} : file;'),
    'ledger-stop-drops-bytes': (LEDGER, '      Stop();\n', ''),
    'ledger-stop-one-charge': (LEDGER, '      if (const int failed = Park()) {', '      if (const int failed = error) {'),
    'ledger-park-ends': (LEDGER, 'if (error != EWOULDBLOCK) return;', 'return;'),
    'ledger-stop-looks-once': (LEDGER, '      if (!error) continue;', '      if (!error) return;'),
    'ledger-idle-stop-does-not-look': (LEDGER, '(pending_.bytes || HasParked())', 'pending_.bytes'),
    'ledger-parked-is-orphan': (LEDGER, ' && parked.day == pending_.day)', ' && false)'),
    'ledger-parked-stays': (LEDGER, '::unlinkat(folder_, name.c_str(), 0) == 0 && parked', '(parked.day || ::unlinkat(folder_, name.c_str(), 0) == 0) && parked'),
    'prune-looks-at-disk-first': (POLICY, '(spill_store->HasPendingPage(*it->last_full_key) || spill_store->HasPage(*it->last_full_key))',
                                  '(spill_store->HasPage(*it->last_full_key) || spill_store->HasPendingPage(*it->last_full_key))'),
    'prune-forgets-recheck': (POLICY, '      prune_recheck = true;\n', ''),
    'touch-moves-to-front': (POLICY, 'lru.splice(lru.end(), lru, it->second.lru_it);', 'lru.splice(lru.begin(), lru, it->second.lru_it);'),
}


def model_of(name):
    return OTHER_MODEL.get(name) or {SIBLINGS: 'siblings', LEDGER: 'ledger'}.get(MUTANTS[name][0], 'store')


def check(name):
    file, old, new = MUTANTS[name]
    with tempfile.TemporaryDirectory(prefix='state-spill-mutant.', dir=scratch_parent()) as folder:
        engine = Path(folder) / 'engine'
        shutil.copytree(REPO / 'engine', engine, ignore=shutil.ignore_patterns('*.cpp', '*.comp', '*.spv', '*.py'))
        path = engine / 'runtime' / file
        text = path.read_text()
        if text.count(old) != 1:
            return name, False, f'the old text is in {text.count(old)} places of {file}'
        path.write_text(text.replace(old, new))
        program = Path(folder) / 'conformance'
        build('conformance.cpp', program, engine, flags=[])
        result = run(program, model_of(name))
        lines = [line for line in result.stderr.splitlines() if 'MISMATCH' in line or 'ERROR' in line]
        return name, result.returncode != 0, lines[0] if lines else f'exit {result.returncode}'


def main():
    names = sys.argv[1:] or list(MUTANTS)
    missed = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, found, detail in pool.map(check, names):
            print(f'{"found " if found else "MISSED"} {name}: {detail}', flush=True)
            missed += not found
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
