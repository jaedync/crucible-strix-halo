#!/usr/bin/env python3
"""Changes one guard at a time in a copy of the engine headers and shows that the conformance replay finds the change.

Usage: python3 tests/formal/pd-usb4-lease/code_mutants.py [NAME ...]

The copy is in a temporary folder: the repository stays as it is. One mutant builds and runs at a time.
Exit 0: the replay finds each change.
"""
import shutil
import sys
import tempfile
from pathlib import Path

from replay import HERE, REPO, build, run, scratch_parent

LANES, WIRE, NATIVE, OPEN = 'pd_usb4.h', 'pd_wire.h', 'pd_native.h', 'batch_session_open.h'

# name: (file in engine/serve, old text that is in one place, new text)
MUTANTS = {
    'lease-never-fences': (LANES, 'if (state == LaneLease::Partial) group->poisoned = true;', ''),
    'lease-always-fences': (LANES, 'if (state == LaneLease::Partial) group->poisoned = true;', 'group->poisoned = true;'),
    'drained-still-fences': (LANES, 'if (state == LaneLease::Partial)', 'if (state != LaneLease::Committed)'),
    'drained-after-callback': (WIRE, '  lease.state = LaneLease::Drained;\n  link.Check();\n  stats.elapsed_ms = Millis(link.start);\n', '  link.Check();\n  stats.elapsed_ms = Millis(link.start);\n'),
    'no-refusal-frame': (WIRE, '      link.Put(7, refusal);\n', ''),
    'refusal-still-fences-producer': (WIRE, '    lease.state = LaneLease::Drained;\n    throw CommitRefused();', '    throw CommitRefused();'),
    'refusal-before-digest-check': (WIRE, '    auto digests = verifier.Finish();\n', '    lease.state = LaneLease::Drained;\n    auto digests = verifier.Finish();\n'),
    'bind-ignores-fence': (WIRE, 'Require(!c.streams->poisoned, "USB4 requires fresh stream endpoints");', ''),
    'no-digest-check': (WIRE, 'Require(std::equal(digests[i].begin(), digests[i].end(),', 'Require(true || std::equal(digests[i].begin(), digests[i].end(),'),
    'ack-before-commit': (WIRE, '  try {\n    if (commit)\n      commit(stats);', '  try {\n    Buffer early{kCommitAccepted};\n    link.Put(7, early);\n    if (commit)\n      commit(stats);'),
    'commit-ignores-cancel': (NATIVE, 'if (!ErasePromise(ticket, promise.generation)) throw std::runtime_error("PD credit cancelled");',
                              'ErasePromise(ticket, promise.generation);'),
    'commit-ignores-generation': (NATIVE, 'if (!ErasePromise(ticket, promise.generation)) throw',
                                  'if (!promised_.erase(ticket)) throw'),
    'commit-keeps-reservation': (NATIVE, 'if (!ErasePromise(ticket, promise.generation)) throw', 'if (!promised_.contains(ticket)) throw'),
    'error-erases-new-reservation': (NATIVE, '          ErasePromise(ticket, promise.generation);\n        }', '          promised_.erase(ticket);\n        }'),
    'prepare-ignores-generation': (NATIVE, 'if (it == promised_.end() || it->second.generation != promise.generation)', 'if (it == promised_.end())'),
    'prepare-keeps-charge': (NATIVE, '      it->second.charge = 0;\n', ''),
    'cancel-keeps-snapshot': (NATIVE, '    if (base_ == it->second) base_.reset();\n    staged_.erase(it);\n    seen_.erase(ticket);', '    seen_.erase(ticket);'),
    'claim-keeps-entry': (NATIVE, '    auto item=std::move(it->second);\n    staged_.erase(it);', '    auto item=it->second;'),
    'reserve-ignores-fence': (NATIVE, 'if (streams_ && streams_->poisoned) throw std::invalid_argument("USB4 group fenced");', ''),
    'open-ignores-fence': (OPEN, 'if (cache_.pd_fenced && cache_.pd_fenced->load())\n    throw', 'if (false)\n    throw'),
}


def check(name):
    file, old, new = MUTANTS[name]
    with tempfile.TemporaryDirectory(prefix='pd-usb4-mutant.', dir=scratch_parent()) as folder:
        root = Path(folder)
        shutil.copytree(REPO / 'engine', root / 'engine', ignore=shutil.ignore_patterns('*.cpp', '*.comp', '*.spv', '*.py'))
        (root / 'tests').mkdir()
        for header in (REPO / 'tests').glob('*.h'):
            shutil.copy(header, root / 'tests')
        shutil.copytree(HERE, root / HERE.relative_to(REPO), ignore=shutil.ignore_patterns('traces', '__pycache__'))
        path = root / 'engine' / 'serve' / file
        text = path.read_text()
        if text.count(old) != 1:
            return False, f'the old text is in {text.count(old)} places of {file}'
        path.write_text(text.replace(old, new))
        build(root, root / 'conformance', flags=['-O1'])
        code, out, _ = run(root / 'conformance', root)
        lines = [line for line in out.splitlines() if 'MISMATCH' in line]
        return code != 0, lines[0] if lines else f'exit {code}'


def main():
    missed = 0
    for name in sys.argv[1:] or list(MUTANTS):
        found, detail = check(name)
        print(f'{"found " if found else "MISSED"} {name}: {detail}', flush=True)
        missed += not found
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
