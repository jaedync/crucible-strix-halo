#!/usr/bin/env python3
"""Checks each platform rule of the models in this folder on a live Linux kernel.

Usage: python3 -I platform_probe.py [FOLDER]   (default: a new folder in ~/.cache)

FOLDER must be on a disk filesystem. P9 also mounts small tmpfs disks in a private user and mount namespace
(unshare -Urm), so a real ENOSPC comes with no change to the machine. The exit status is 1 when a rule is false.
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
import threading

DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
LOCK = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
results = []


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
        run.tag = tag
        RULES.append(run)
        return run
    return wrap


RULES = []


def code(call, *args, **named):
    """The errno of a call, or 0."""
    try:
        value = call(*args, **named)
    except OSError as error:
        return error.errno
    if isinstance(value, int) and call is os.open:
        os.close(value)
    return 0


def busy(fd, operation):
    return code(fcntl.flock, fd, operation | fcntl.LOCK_NB) == errno.EWOULDBLOCK


def touch(path):
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))


@rule('P1', 'flock belongs to the open file description: two opens in one process conflict, a dup does not',
      'flock(2), "these file descriptors are treated independently"')
def p1(folder):
    path = os.path.join(folder, '.lock')
    one, two = os.open(path, LOCK, 0o600), os.open(path, LOCK, 0o600)
    fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert busy(two, fcntl.LOCK_EX) and busy(two, fcntl.LOCK_SH)
    assert not busy(os.dup(one), fcntl.LOCK_EX)


@rule('P2', 'the lock goes with the last close, and with the death of the process (SIGKILL)',
      'flock(2), "or when all such file descriptors have been closed"')
def p2(folder):
    path = os.path.join(folder, '.lock')
    one, two = os.open(path, LOCK, 0o600), os.open(path, LOCK, 0o600)
    fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.close(one)
    assert not busy(two, fcntl.LOCK_EX)
    fcntl.flock(two, fcntl.LOCK_UN)
    ready, tell = os.pipe()
    child = os.fork()
    if child == 0:
        fcntl.flock(os.open(path, LOCK, 0o600), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(tell, b'1')
        signal.pause()
    os.read(ready, 1)
    assert busy(two, fcntl.LOCK_EX), 'the child holds the lock'
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    assert not busy(two, fcntl.LOCK_EX), 'the lock left with the child'


@rule('P3', 'two shared locks agree, and a shared lock makes an exclusive request busy',
      'flock(2), LOCK_SH and LOCK_EX')
def p3(folder):
    path = os.path.join(folder, '.lock')
    fds = [os.open(path, LOCK, 0o600) for _ in range(3)]
    fcntl.flock(fds[0], fcntl.LOCK_SH | fcntl.LOCK_NB)
    assert not busy(fds[1], fcntl.LOCK_SH)
    assert busy(fds[2], fcntl.LOCK_EX)


@rule('P4', 'an unlinked inode stays while a fd is open: a new file of that name has another inode and another lock',
      'unlink(2), "the file will remain in existence until the last file descriptor referring to it is closed"')
def p4(folder):
    path = os.path.join(folder, '.lock')
    old = os.open(path, LOCK, 0o600)
    fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.unlink(path)
    new = os.open(path, LOCK, 0o600)
    assert os.fstat(old).st_nlink == 0
    assert os.fstat(old).st_ino != os.stat(path).st_ino == os.fstat(new).st_ino
    assert not busy(new, fcntl.LOCK_EX), 'the lock of the old inode does not cover the new one'


@rule('P5', 'in a removed folder, openat(O_CREAT) and fstatat give ENOENT through the open folder fd',
      'open(2) ENOENT; Linux v6.12 fs/namei.c __lookup_slow() and may_create() give -ENOENT for IS_DEADDIR')
def p5(folder):
    path = os.path.join(folder, 'id')
    os.mkdir(path)
    at = os.open(path, DIR)
    os.rmdir(path)
    assert code(os.open, '.lock', LOCK, 0o600, dir_fd=at) == errno.ENOENT
    assert code(os.stat, '.lock', dir_fd=at, follow_symlinks=False) == errno.ENOENT
    os.mkdir(path)  # a new folder of the same name does not change the old fd
    assert code(os.open, '.lock', LOCK, 0o600, dir_fd=at) == errno.ENOENT


@rule('P6', 'rmdir goes by name: it refuses a folder with any file (ENOTEMPTY) and takes a new empty folder of that name',
      'rmdir(2) ENOTEMPTY; unlink(2) AT_REMOVEDIR')
def p6(folder):
    parent = os.open(folder, DIR)
    path = os.path.join(folder, 'id')
    os.mkdir(path)
    touch(os.path.join(path, '.lock'))
    assert code(os.rmdir, 'id', dir_fd=parent) == errno.ENOTEMPTY
    os.unlink(os.path.join(path, '.lock'))
    os.rmdir(path)
    os.mkdir(path)
    assert code(os.rmdir, 'id', dir_fd=parent) == 0 and not os.path.exists(path)


@rule('P7', 'the walk of a removed folder gives ENOENT or no name, and its link count is 0',
      'getdents(2) ENOENT; Linux v6.12 fs/readdir.c iterate_dir() gives -ENOENT for IS_DEADDIR')
def p7(folder):
    path = os.path.join(folder, 'id')
    os.mkdir(path)
    at = os.open(path, DIR)
    os.rmdir(path)
    try:
        names = os.listdir(os.open('.', os.O_RDONLY | os.O_DIRECTORY, dir_fd=at))
    except OSError as error:
        assert error.errno == errno.ENOENT
        names = []
    assert names == [] and os.fstat(at).st_nlink == 0


@rule('P8', 'renameat replaces a name in one step: each open sees the whole old file or the whole new file',
      'rename(2), "there is no point at which another process attempting to access newpath will find it missing"')
def p8(folder):
    name, size = os.path.join(folder, 'page'), 65536
    bad, stop = [], threading.Event()

    def put(byte):
        with open(name + '.tmp', 'wb') as out:
            out.write(bytes([byte]) * size)
        os.rename(name + '.tmp', name)

    def read():
        while not stop.is_set():
            try:
                with open(name, 'rb') as page:
                    data = page.read()
            except FileNotFoundError:
                bad.append('missing')
                continue
            if len(data) != size or len(set(data)) != 1:
                bad.append('mixed')

    put(0)
    old = os.open(name, os.O_RDONLY)
    readers = [threading.Thread(target=read) for _ in range(2)]
    for reader in readers:
        reader.start()
    for i in range(1, 3000):
        put(i % 251)
    stop.set()
    for reader in readers:
        reader.join()
    assert not bad, bad[:3]
    assert os.read(old, size) == bytes(size), 'an open fd keeps the old bytes'


NO_INODE = r'''
import errno, os, sys
folder = sys.argv[1]
def code(call, *args):
    try: call(*args)
    except OSError as error: return error.errno
    return 0
def new(path): os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
os.mkdir(folder + "/id"); new(folder + "/id/0.kvp"); new(folder + "/id/.lock")
while code(new, folder + "/fill%d" % len(os.listdir(folder))) == 0: pass
assert code(new, folder + "/id/other") == errno.ENOSPC, "a new file"
assert code(os.mkdir, folder + "/id2") == errno.ENOSPC, "a new folder"
assert code(new, folder + "/id/.lock") == 0, "O_CREAT opens a file that is there"
assert code(os.unlink, folder + "/id/0.kvp") == 0, "unlink works"
assert code(new, folder + "/id/other") == 0, "one unlink makes room for one inode"
'''
NO_BLOCK = r'''
import errno, os, sys
folder = sys.argv[1]
fd = os.open(folder + "/page.kvp.tmp.1", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
wrote, error = 0, 0
while not error:
    try: wrote += os.write(fd, bytes(65536))
    except OSError as failure: error = failure.errno
os.close(fd)
assert error == errno.ENOSPC and 0 < wrote == os.stat(folder + "/page.kvp.tmp.1").st_size, "a part of the file stays"
os.unlink(folder + "/page.kvp.tmp.1")
os.close(os.open(folder + "/again", os.O_WRONLY | os.O_CREAT, 0o600))
'''


@rule('P9', 'on a full disk a new file and a new folder give ENOSPC, an open of a file that is there works, an unlink gives '
      'room, and a failed write leaves a part of the file', 'open(2), mkdir(2), write(2) ENOSPC; a real full tmpfs')
def p9(folder):
    for options, script in (('nr_inodes=12,size=1m', NO_INODE), ('size=256k', NO_BLOCK)):
        mount = os.path.join(folder, str(len(os.listdir(folder))))
        os.mkdir(mount)
        run = subprocess.run(['unshare', '-Urm', 'sh', '-c', 'mount -t tmpfs -o "$1" none "$2" && exec "$3" -I -c "$4" "$2"',
                              'sh', options, mount, sys.executable, script], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr[-300:]


@rule('P10', 'O_CREAT | O_EXCL on a name that is there gives EEXIST and does not change the file', 'open(2) EEXIST')
def p10(folder):
    path = os.path.join(folder, 'write-ledger.tmp.2')
    touch(path)
    assert code(os.open, path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600) == errno.EEXIST


@rule('P11', 'flock works on a folder fd, also a read-only one, and conflicts between two opens (the fix of F1)',
      'Linux v6.12 fs/locks.c, the flock system call: no check of the file type')
def p11(folder):
    one, two = os.open(folder, DIR), os.open(folder, DIR)
    fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert busy(two, fcntl.LOCK_EX)
    os.close(one)
    assert not busy(two, fcntl.LOCK_EX)


@rule('P12', 'after a SIGKILL the files that the process made stay, also a staging file', 'signal(7); no cleanup handler runs')
def p12(folder):
    path = os.path.join(folder, 'page.kvp.tmp.1')
    ready, tell = os.pipe()
    child = os.fork()
    if child == 0:
        os.write(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), b'part')
        os.write(tell, b'1')
        signal.pause()
    os.read(ready, 1)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    with open(path, 'rb') as page:
        assert page.read() == b'part'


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
    return 0 if all(good for _, good, *_ in results) else 1


if __name__ == '__main__':
    sys.exit(main())
