"""A .npy file read and written in row blocks with plain I/O, and its pages dropped from the page cache.

The stream stack of all chunks is 2.7 GB and the full log-softmax 7.1 GB. Through a memory map, their pages
count against the run's memory limit (a systemd MemoryMax counts the page cache too). np.load still reads the
files, because the header is a normal .npy header.
"""
import os

import numpy as np

_STEP = 1 << 30


class NpyFile:
    def __init__(self, path, shape=None, dtype=np.float32, create=False):
        self.path = path
        if create:
            self.shape, self.dtype = tuple(shape), np.dtype(dtype)
            with open(path, "wb") as f:
                np.lib.format.write_array_header_1_0(
                    f, dict(descr=np.lib.format.dtype_to_descr(self.dtype), fortran_order=False, shape=self.shape))
                self.base = f.tell()
            os.truncate(path, self.base + int(np.prod(self.shape)) * self.dtype.itemsize)
        else:
            with open(path, "rb") as f:
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dt = read(f)
                if fortran:
                    raise ValueError(f"{path}: Fortran order")
                self.shape, self.dtype, self.base = tuple(shape), np.dtype(dt), f.tell()
        self.row = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.fd = os.open(path, os.O_RDWR if create else os.O_RDONLY)

    def read(self, start, count=1):
        out = np.empty((count,) + self.shape[1:], self.dtype)
        view = memoryview(out.reshape(-1)).cast("B")
        offset, size, done = self.base + start * self.row, count * self.row, 0
        while done < size:
            got = os.preadv(self.fd, [view[done:done + _STEP]], offset + done)
            if got <= 0:
                raise IOError(f"{self.path}: short read")
            done += got
        os.posix_fadvise(self.fd, offset, size, os.POSIX_FADV_DONTNEED)
        return out

    def write(self, start, rows):
        rows = np.ascontiguousarray(rows, dtype=self.dtype)
        view = memoryview(rows.reshape(-1)).cast("B")
        offset, done = self.base + start * self.row, 0
        while done < len(view):
            done += os.pwritev(self.fd, [view[done:done + _STEP]], offset + done)
        # Dirty pages cannot be dropped; write them out first, then drop them.
        os.fdatasync(self.fd)
        os.posix_fadvise(self.fd, offset, len(view), os.POSIX_FADV_DONTNEED)

    def commit(self, final_path=None):
        os.fsync(self.fd)
        self.close()
        if final_path:
            os.replace(self.path, final_path)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
