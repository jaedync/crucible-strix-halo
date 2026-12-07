"""Read tensors from safetensors files without loading whole files (BF16 reference run, task 112).

The fused expert tensors hold 512 experts in one 3.4 GB tensor, and the n-gram table is 102 GB. A memory map
`get` reads one expert (or one tensor) with plain I/O and drops its pages from the page cache; `rows` gathers a
few table rows through a read-only memory map. So the resident set stays small.
BF16 values widen to fp32 exactly (the low 16 mantissa bits are zero).
"""
import json
import os
import struct

import numpy as np

_DTYPES = {"BF16": np.int16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64,
           "I32": np.int32, "U8": np.uint8, "BOOL": np.bool_}


def read_header(path):
    """The safetensors header (a dict) and the byte offset where the tensor data starts."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def data_size(header):
    """The number of payload bytes that the header promises (a short file is a cut transfer)."""
    return max((v["data_offsets"][1] for v in header.values()), default=0)


class Store:
    """Name to tensor over a folder of safetensors files and their index. Files may come and go (staging)."""

    def __init__(self, folder, weight_map):
        self.folder = folder
        self.weight_map = dict(weight_map)
        self._headers = {}

    @classmethod
    def from_index(cls, folder, index_path=None):
        index_path = index_path or os.path.join(folder, "model.safetensors.index.json")
        with open(index_path) as f:
            return cls(folder, json.load(f)["weight_map"])

    def _entry(self, name):
        fname = self.weight_map[name]
        path = os.path.join(self.folder, fname)
        if path not in self._headers:
            self._headers[path] = read_header(path)
        header, base = self._headers[path]
        return path, header[name], base

    def forget(self, fname):
        """Drop the cached header of a file that the stager deletes."""
        self._headers.pop(os.path.join(self.folder, fname), None)

    def shape(self, name):
        return tuple(self._entry(name)[1]["shape"])

    def raw(self, name):
        """A read-only memory map of the stored tensor (BF16 as int16 bits)."""
        path, e, base = self._entry(name)
        dt = _DTYPES[e["dtype"]]
        shape = tuple(e["shape"])
        count = int(np.prod(shape)) if shape else 1
        if e["data_offsets"][1] - e["data_offsets"][0] != count * np.dtype(dt).itemsize:
            raise ValueError(f"{name}: byte size does not match shape {shape} {e['dtype']}")
        return np.memmap(path, dtype=dt, mode="r", offset=base + e["data_offsets"][0], shape=shape), e["dtype"]

    def get(self, name, index=None, dtype=None):
        """The tensor (or tensor[index] along dim 0, index an int or a slice) as `dtype`; integers keep their type.

        A plain read, not a memory map, and the pages leave the page cache after the read: one MoE layer is
        5 GB, and mapped or cached pages would count against the run's memory limit.
        """
        import torch  # here, so the stager and its CPU tests run without torch

        dtype = dtype or torch.float32
        path, e, base = self._entry(name)
        dt = np.dtype(_DTYPES[e["dtype"]])
        shape = tuple(e["shape"])
        start, stop = 0, shape[0] if shape else 1
        if index is not None:
            start, stop, step = slice(index, index + 1).indices(shape[0]) if isinstance(index, int) \
                else index.indices(shape[0])
            if step != 1:
                raise ValueError("only contiguous rows")
        row = int(np.prod(shape[1:])) * dt.itemsize if shape else dt.itemsize
        offset, size = base + e["data_offsets"][0] + start * row, (stop - start) * row
        if e["data_offsets"][1] - e["data_offsets"][0] != (int(np.prod(shape)) if shape else 1) * dt.itemsize:
            raise ValueError(f"{name}: byte size does not match shape {shape} {e['dtype']}")
        part = np.empty(size // dt.itemsize, dt)
        view = memoryview(part).cast("B")
        with open(path, "rb", buffering=0) as f:
            done = 0
            while done < size:  # one read returns at most about 2 GB on Linux
                got = os.preadv(f.fileno(), [view[done:done + (1 << 30)]], offset + done)
                if got <= 0:
                    raise IOError(f"{name}: short read {done} of {size}")
                done += got
            os.posix_fadvise(f.fileno(), offset, size, os.POSIX_FADV_DONTNEED)
        out_shape = shape[1:] if isinstance(index, int) else ((stop - start),) + shape[1:] if shape else ()
        t = torch.from_numpy(part.reshape(out_shape))
        if e["dtype"] == "BF16":
            t = t.view(torch.bfloat16)
        if t.is_floating_point():
            t = t.to(dtype)
        return t

    def rows(self, name, rows, dtype=None):
        """Selected rows (sorted unique int64 numpy array) of a 2-D tensor."""
        import torch

        dtype = dtype or torch.float32
        arr, kind = self.raw(name)
        t = torch.from_numpy(np.ascontiguousarray(arr[rows]))
        if kind == "BF16":
            t = t.view(torch.bfloat16)
        return t.to(dtype)
