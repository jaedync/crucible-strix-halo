#!/usr/bin/env python3
"""Checks each platform rule of the models in this folder on a live Linux kernel.

Usage: python3 -I platform_probe.py [FOLDER]   (default: a new folder in ~/.cache)

FOLDER must be on a disk filesystem. P8 also mounts a small tmpfs disk in a private user and mount namespace (unshare -Urm), so a
real ENOSPC comes with no change to the machine. The exit status is 1 when a rule is false. The rules that need a power loss or
a broken disk come from documents, and the program prints them as "documented".
"""
import errno
import fcntl
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile

DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
NEW = os.O_RDWR | os.O_CREAT
results = []
RULES = []
DOCUMENTED = (
    ('D1', 'after a failed fdatasync the pages are clean, and the next fdatasync can give 0 without the data',
     'fsync(2), EIO; Linux v6.12 Documentation/filesystems/vfs.rst, "Handling errors during writeback"; '
     'Rebello et al., "Can Applications Recover from fsync Failures?", USENIX ATC 2020'),
    ('D2', 'a new, renamed or removed name is durable only after an fsync of its folder',
     'fsync(2), "an explicit fsync() on a file descriptor for the directory is also needed"'),
    ('D3', 'after a power loss, a file has any part of the bytes that no fdatasync covered, or its old size',
     'Pillai et al., "All File Systems Are Not Created Equal", USENIX OSDI 2014'),
    ('D4', 'after a failed fdatasync, a new file size still waits for the next one: the journal writes it, or refuses each later sync',
     'Linux v6.12 fs/jbd2/journal.c, jbd2_journal_abort(), "a complete, immediate shutdown of the ENTIRE journal"'),
)


def rule(tag, text, source):
    def wrap(check):
        def run(base):
            folder = os.path.join(base, tag)
            os.mkdir(folder)
            try:
                check(folder)
                results.append((tag, True, text, source, ''))
            except AssertionError as failure:
                results.append((tag, False, text, source, str(failure)))
        RULES.append(run)
        return run
    return wrap


def busy(fd, operation):
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    return False


def killed_child(work):
    """Runs work in a child process and kills it with SIGKILL after that."""
    ready, tell = os.pipe()
    child = os.fork()
    if child == 0:
        work()
        os.write(tell, b'1')
        signal.pause()
    assert os.read(ready, 1) == b'1'
    yield child
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    yield child


@rule('P1', 'flock works on a read-only folder fd and conflicts between two opens, also in one process',
      'flock(2), "these file descriptors are treated independently"')
def p1(folder):
    one, two = os.open(folder, DIR), os.open(folder, DIR)
    fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert busy(two, fcntl.LOCK_EX) and busy(two, fcntl.LOCK_SH)
    fcntl.flock(one, fcntl.LOCK_UN)
    assert not busy(two, fcntl.LOCK_EX)


@rule('P2', 'SIGKILL drops the flock, and each file and each written byte stays, also a staging file',
      'flock(2), "or when all such file descriptors have been closed"; signal(7)')
def p2(folder):
    def work():
        fcntl.flock(os.open(folder, DIR), fcntl.LOCK_EX)
        at = os.open(os.path.join(folder, '.pending-index.tsi2'), NEW | os.O_EXCL, 0o600)
        os.pwrite(at, b'part', 0)

    mine = os.open(folder, DIR)
    steps = killed_child(work)
    next(steps)
    assert busy(mine, fcntl.LOCK_EX), 'the child holds the lock'
    next(steps)
    assert not busy(mine, fcntl.LOCK_EX), 'the lock left with the child'
    with open(os.path.join(folder, '.pending-index.tsi2'), 'rb') as staging:
        assert staging.read() == b'part'


@rule('P3', 'an open file that another process unlinked has a link count of 0. A new file of that name is another file',
      'unlink(2), "the file will remain in existence until the last file descriptor referring to it is closed"')
def p3(folder):
    path = os.path.join(folder, '00000000.tsv2')
    old = os.open(path, NEW, 0o600)
    assert os.fstat(old).st_nlink == 1
    os.pwrite(old, b'old', 0)
    os.unlink(path)
    new = os.open(path, NEW, 0o600)
    assert os.fstat(old).st_nlink == 0 and os.fstat(new).st_size == 0
    os.pwrite(old, b'more', 3)
    assert os.fstat(new).st_size == 0, 'the bytes go to the file without a name'


@rule('P4', 'a rename gives the name to the new file in one step, and an open file keeps its old bytes',
      'rename(2), "there is no point at which another process attempting to access newpath will find it missing"')
def p4(folder):
    path, staging = os.path.join(folder, 'index.tsi2'), os.path.join(folder, '.pending-index.tsi2')
    for name, data in ((path, b'old'), (staging, b'new')):
        with open(name, 'wb') as out:
            out.write(data)
    reader = os.open(path, os.O_RDONLY)
    os.rename(staging, path)
    assert os.pread(reader, 9, 0) == b'old' and not os.path.exists(staging)
    with open(path, 'rb') as now:
        assert now.read() == b'new'


@rule('P5', 'a write in a longer file keeps the bytes behind it. ftruncate cuts them, and a longer size gives zeros',
      'pwrite(2); ftruncate(2), "the extended part reads as null bytes"')
def p5(folder):
    fd = os.open(os.path.join(folder, '00000000.tsv2'), NEW, 0o600)
    os.pwrite(fd, b'x' * 256, 0)
    os.pwrite(fd, b'h' * 64, 0)
    assert os.pread(fd, 999, 0) == b'h' * 64 + b'x' * 192
    os.ftruncate(fd, 64)
    os.ftruncate(fd, 128)
    assert os.pread(fd, 999, 0) == b'h' * 64 + bytes(64)


@rule('P6', 'fsync and fdatasync work on a folder fd that is open for reading', 'fsync(2)')
def p6(folder):
    fd = os.open(folder, DIR)
    os.fsync(fd)
    os.fdatasync(fd)


@rule('P7', 'O_CREAT | O_EXCL on a name that is there gives EEXIST and does not change the file', 'open(2) EEXIST')
def p7(folder):
    path = os.path.join(folder, '.pending-index.tsi2')
    os.pwrite(os.open(path, NEW | os.O_EXCL, 0o600), b'part', 0)
    try:
        os.open(path, NEW | os.O_EXCL, 0o600)
        raise AssertionError('the second open works')
    except FileExistsError:
        assert os.stat(path).st_size == 4


FULL = r'''
import errno, os, sys
fd = os.open(sys.argv[1] + "/00000000.tsv2", os.O_RDWR | os.O_CREAT, 0o600)
wrote, error = 0, 0
while not error:
    try: wrote += os.pwrite(fd, bytes(65536 + 100), wrote)
    except OSError as failure: error = failure.errno
assert error == errno.ENOSPC and 0 < wrote == os.fstat(fd).st_size, "a part of the record stays"
os.ftruncate(fd, 64)
assert os.pwrite(fd, bytes(4096), 64) == 4096, "a cut gives room"
'''


@rule('P8', 'on a full disk a pwrite can write a part and then give ENOSPC. The part stays until an ftruncate',
      'pwrite(2) ENOSPC; a real full tmpfs')
def p8(folder):
    run = subprocess.run(['unshare', '-Urm', 'sh', '-c', 'mount -t tmpfs -o size=256k none "$1" && exec "$2" -I -c "$3" "$1"',
                          'sh', folder, sys.executable, FULL], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-300:]


@rule('P9', 'a new folder is there for each process at once, and a second mkdir gives EEXIST', 'mkdir(2) EEXIST')
def p9(folder):
    path = os.path.join(folder, 'store')
    steps = killed_child(lambda: os.mkdir(path, 0o700))
    next(steps)
    next(steps)
    try:
        os.mkdir(path)
        raise AssertionError('the second mkdir works')
    except OSError as error:
        assert error.errno == errno.EEXIST


def main():
    parent = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/.cache')
    base = tempfile.mkdtemp(prefix='platform-probe.', dir=parent)
    try:
        for run in RULES:
            run(base)
        kind = subprocess.run(['stat', '-f', '-c', '%T', base], capture_output=True, text=True, check=True).stdout.strip()
    finally:
        shutil.rmtree(base)
    print(f'Linux {platform.release()}, filesystem {kind}')
    for tag, good, text, source, why in results:
        print(f"{'ok   ' if good else 'FALSE'} {tag}: {text}\n      source: {source}" + (f'\n      {why}' if why else ''))
    for tag, text, source in DOCUMENTED:
        print(f'documented {tag}: {text}\n      source: {source}')
    return 0 if all(good for _, good, *_ in results) else 1


if __name__ == '__main__':
    sys.exit(main())
