# SPDX-License-Identifier: Apache-2.0
"""Strict local safetensors inventory and bounded reads for the MXFP4 converter."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import BinaryIO, Iterator

import numpy as np

from tools.spec_train.files import regular

INDEX = "model.safetensors.index.json"
# Match the input and output limits in engine/exl3/safetensors.h.
MAX_INDEX_BYTES = 64 << 20
MAX_HEADER_BYTES = 100 << 20
MAX_TENSORS = 1_000_000
MAX_NAME_BYTES = 4096
CHUNK_BYTES = 4 << 20
DTYPES = {"U8": "u1", "BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8",
          "I16": "<i2", "I32": "<i4"}
DENSE_TYPES = {"BF16", "F16", "F32", "F64"}


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def _json(raw: bytes, path: Path) -> dict:
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return doc


def _exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated checkpoint file")
    return data


def _stamp(stream: BinaryIO) -> tuple[int, ...]:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size


@dataclass(frozen=True, slots=True)
class Tensor:
    path: Path
    stamp: tuple[int, ...]
    dtype: str
    shape: tuple[int, ...]
    offset: int
    size: int

    def _check(self, stream: BinaryIO) -> None:
        if _stamp(stream) != self.stamp:
            raise ValueError(f"Shard changed since preflight: {self.path.name}")

    def blocks(self, block_size: int) -> Iterator[bytes]:
        with regular(self.path) as stream:
            self._check(stream)
            stream.seek(self.offset)
            for start in range(0, self.size, block_size):
                yield _exact(stream, min(block_size, self.size - start))
            self._check(stream)

    def u8(self) -> np.ndarray:
        # Only packed tensors with a checked matrix size can take this path.
        data, = self.blocks(self.size)
        return np.frombuffer(data, dtype=np.uint8).reshape(self.shape)

    def dense_chunks(self) -> Iterator[bytes]:
        for block in self.blocks(CHUNK_BYTES):
            values = np.frombuffer(block, dtype=DTYPES[self.dtype])
            if self.dtype == "BF16":
                finite = (values & 0x7F80) != 0x7F80
            else:
                finite = np.isfinite(values)
            if not finite.all():
                raise ValueError(f"Non-finite {self.dtype} tensor in {self.path.name}")
            yield block


def _index(root: Path) -> tuple[dict[str, set[str]], int | None]:
    path = root / INDEX
    with regular(path) as stream:
        size = _stamp(stream)[-1]
        if size > MAX_INDEX_BYTES:
            raise ValueError("Checkpoint index exceeds the byte limit")
        doc = _json(_exact(stream, size), path)
    wm = doc.get("weight_map")
    meta = doc.get("metadata", {})
    if not isinstance(wm, dict) or not 0 < len(wm) <= MAX_TENSORS or not isinstance(meta, dict):
        raise ValueError("Invalid safetensors index")
    if set(doc) - {"weight_map", "metadata"} or set(meta) - {"total_size", "total_parameters"}:
        raise ValueError("Unsupported checkpoint index metadata")
    if any(type(value) is not int or value < 0 for value in meta.values()):
        raise ValueError("Invalid size in index")
    shards: dict[str, set[str]] = {}
    for name, shard in wm.items():
        if not isinstance(shard, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors", shard):
            raise ValueError(f"Invalid shard filename for {name!r}")
        shards.setdefault(shard, set()).add(name)
    return shards, meta.get("total_size")


def _entry(name: str, entry: dict, path: Path, stamp: tuple[int, ...], base: int) -> Tensor:
    if len(name) > MAX_NAME_BYTES or not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", name):
        raise ValueError(f"Invalid tensor name in {path.name}")
    if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
        raise ValueError(f"Invalid tensor header: {name}")
    dtype, shape, span = entry["dtype"], entry["shape"], entry["data_offsets"]
    if (not isinstance(dtype, str) or dtype not in DTYPES
            or not isinstance(shape, list) or len(shape) > 8
            or any(type(x) is not int or not 0 < x < 2**63 for x in shape)
            or not isinstance(span, list) or len(span) != 2
            or any(type(x) is not int or x < 0 for x in span)):
        raise ValueError(f"Invalid dtype, shape or offsets: {name}")
    start, end = span
    size = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
    if end - start != size or base + end > stamp[-1]:
        raise ValueError(f"Invalid tensor extent: {name}")
    return Tensor(path, stamp, dtype, tuple(shape), base + start, size)


def _header(path: Path) -> dict[str, Tensor]:
    with regular(path) as stream:
        stamp = _stamp(stream)
        length = int.from_bytes(_exact(stream, 8), "little")
        if not 2 <= length <= min(MAX_HEADER_BYTES, stamp[-1] - 8):
            raise ValueError(f"Invalid header length in {path.name}")
        raw = _exact(stream, length)
    if not raw.startswith(b"{"):
        raise ValueError(f"Invalid safetensors header in {path.name}")
    header = _json(raw, path)
    meta = header.pop("__metadata__", {})
    # No row permutations, padding or backend-specific layout declarations.
    if (not isinstance(meta, dict) or set(meta) - {"format"}
            or meta.get("format", "pt") not in ("pt", "np", "mxfp4-pack-quantized")):
        raise ValueError(f"Unsupported checkpoint metadata in {path.name}")
    if not 0 < len(header) <= MAX_TENSORS:
        raise ValueError(f"Invalid tensor count in {path.name}")
    base = 8 + length
    tensors = {name: _entry(name, entry, path, stamp, base) for name, entry in header.items()}
    cursor = base
    for tensor in sorted(tensors.values(), key=lambda item: item.offset):
        if tensor.offset != cursor:
            raise ValueError(f"Gap or overlap in {path.name}")
        cursor += tensor.size
    if cursor != stamp[-1]:
        raise ValueError(f"Trailing bytes in {path.name}")
    return tensors


def inventory(source: Path) -> dict[str, Tensor]:
    """Validate all shard headers and their exact index membership before any payload read."""
    if not source.is_dir():
        return _header(source)
    shards, expected = _index(source)
    tensors = {}
    for shard, names in sorted(shards.items()):
        entries = _header(source / shard)
        if entries.keys() != names:
            raise ValueError(f"Index disagrees with the header of {shard}")
        tensors.update(entries)
    if expected is not None and sum(t.size for t in tensors.values()) != expected:
        raise ValueError("Checkpoint size disagrees with the index")
    return tensors
