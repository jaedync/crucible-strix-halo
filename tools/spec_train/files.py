"""File boundaries for trace data, segments and replay artifacts (Linux)."""
import errno
import os
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

from tools.leak_canary import CANARY_BYTES


def sync_folder(fd):
    """Make the names in a folder durable."""
    try:
        os.fsync(fd)
    except OSError as error:
        if error.errno != errno.EINVAL:  # a file system without an fsync for folders
            raise


@contextmanager
def directory(path, *, create=False, sync_names=False):
    """Open a folder without following links. The names of new folders become durable.

    sync_names does this for each folder of the path: another process can have made one, with a kill
    before its fsync.
    """
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    root, *parts = Path(path).absolute().parts
    fd = os.open(root, flags)
    try:
        for part in parts:
            made = False
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                    made = True
                except FileExistsError:
                    # Another process can create the folder. Check its type in openat.
                    if not stat.S_ISDIR(os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode):
                        raise ValueError("Expected a directory") from None
            if made or sync_names:
                sync_folder(fd)
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


@contextmanager
def regular(path, *, update=False, buffering=-1):
    path = Path(path)
    flags = os.O_RDWR | os.O_CREAT if update else os.O_RDONLY
    with directory(path.parent, create=update) as parent:
        fd = os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent)
        with os.fdopen(fd, "r+b" if update else "rb", buffering=buffering) as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or (update and info.st_nlink != 1):
                raise ValueError("Expected a regular file")
            yield stream


@contextmanager
def atomic(path):
    """Publish only after the new contents reach disk. Refuse special destinations."""
    path = Path(path)
    with directory(path.parent, create=True) as parent:
        try:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            info = None
        if info and not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular destination")
        name = ".pending-" + secrets.token_hex(16)
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "w+b") as stream:
                yield stream
                stream.flush()
                os.fsync(fd)
            os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            os.unlink(name, dir_fd=parent)
            raise
        os.fsync(parent)


def reject_canary(data):
    if CANARY_BYTES in data:
        raise ValueError("Capture canary: private input")


def scan(stream, limit):
    """Scan before returning any records. A marker can cross a read boundary."""
    stream.seek(0)
    size = os.fstat(stream.fileno()).st_size
    if size > limit:
        raise ValueError("Input exceeds the size limit")
    tail = b""
    remaining = size
    while remaining:
        block = exact(stream, min(remaining, 4 << 20))
        reject_canary(tail + block)
        tail = block[-(len(CANARY_BYTES) - 1):]
        remaining -= len(block)
    if stream.read(1):
        raise ValueError("Input changed during the scan")
    stream.seek(0)
    return size


def exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated input")
    return data
