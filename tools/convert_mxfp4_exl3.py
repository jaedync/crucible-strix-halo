#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a local MXFP4 checkpoint to EXL3 mul1 shards on the CPU.

Example: python3 tools/convert_mxfp4_exl3.py --source input --output pack
    --source-revision REV --bits 2.5 --calibration-id none --seed 42

Use an indexed directory or a single safetensors file. Supply only canonical
[output, input] rows, without padding or runtime permutations. The converter
keeps the original projection prefixes. It copies dense floats unchanged and
stores unaligned MX matrices as FP32. Half widths apply only to routed experts.
This converts weights, not a model configuration or a fused kernel plan.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import BinaryIO

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ref import exl3_ref
from tools.exl3_encoder import (
    HAD_SIZE, SUPPORTED_DENSE_K, SUPPORTED_EXPERT_K, QuantizeError, quantize_matrix_cpu,
)
from tools.mxfp4_checkpoint import (
    DENSE_TYPES, DTYPES, INDEX, MAX_HEADER_BYTES, MAX_INDEX_BYTES, MAX_TENSORS, Tensor, inventory,
)
from tools.ngram16.common import encode_header
from tools.spec_train.files import atomic, directory, sync_folder

# A single expanded FP32 matrix takes at most 256 MiB, plus encoder workspace.
MAX_MATRIX_ELEMENTS = 1 << 26
MAX_BEAM = 32
PACKED = ".weight_packed"
SCALE = ".weight_scale"
EXPERT_ROLES = {"w1": "gate", "w3": "up", "w2": "down",
                "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], np.float32)


def _shape(packed: tuple[int, ...], scales: tuple[int, ...]) -> tuple[int, int]:
    if len(packed) != 2 or min(packed) <= 0 or packed[1] % 16 or scales != (packed[0], packed[1] // 16):
        raise ValueError(f"Expected MXFP4 [O,I/2] and [O,I/32], got {packed} and {scales}")
    if math.prod(packed) * 2 > MAX_MATRIX_ELEMENTS:
        raise ValueError(f"MXFP4 matrix exceeds {MAX_MATRIX_ELEMENTS} elements")
    return packed[0], packed[1] * 2


def decode_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Expand canonical low-nibble-first E2M1 and one E8M0 byte per 32 weights."""
    if packed.dtype != np.uint8 or scales.dtype != np.uint8:
        raise ValueError("MXFP4 codes and scales must both be U8")
    rows, cols = _shape(packed.shape, scales.shape)
    if (scales == 255).any():
        raise ValueError("Invalid E8M0 exponent 255")
    values = np.empty((rows, cols), dtype=np.float32)
    values[:, 0::2] = E2M1[packed & 15]
    values[:, 1::2] = E2M1[packed >> 4]
    blocks = values.reshape(rows, -1, 32)
    # Exponent zero means 2**-127, not zero. Use a signed exponent to avoid U8 wrap.
    with np.errstate(over="ignore", under="ignore"):
        np.ldexp(blocks, scales.astype(np.int16)[:, :, None] - 127, out=blocks)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite MXFP4 expansion")
    return values


@dataclass(frozen=True, slots=True)
class Projection:
    prefix: str
    codes: Tensor
    scales: Tensor
    bits: float | None
    seed: int

    def schema(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        o, half = self.codes.shape
        i = half * 2
        if self.bits is None:
            return {"weight": ("F32", (o, i))}
        return {"trellis": ("I16", (i // 16, o // 16, int(self.bits * 16))),
                "suh": ("F16", (i,)), "svh": ("F16", (o,)), "mul1": ("I32", ())}

    def write(self, stream: BinaryIO, beam_width: int) -> None:
        try:
            w = decode_mxfp4(self.codes.u8(), self.scales.u8())
            if self.bits is None:
                stream.write(w.astype("<f4", copy=False))
                return
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                q = quantize_matrix_cpu(w.T, bits=self.bits, seed=self.seed, beam_width=beam_width)
                active_inputs, active_outputs = w.any(axis=0), w.any(axis=1)
                del w
                schema = self.schema()
                if q.keys() != schema.keys() or exl3_ref.stored_codebook(q) != "mul1":
                    raise ValueError("Invalid EXL3 mul1 output")
                for key, (dtype, shape) in schema.items():
                    if q[key].shape != shape or q[key].dtype != np.dtype(DTYPES[dtype]).newbyteorder("="):
                        raise ValueError(f"Invalid EXL3 tensor {key}")
                reconstructed = exl3_ref.reconstruct(q)
                if not np.isfinite(reconstructed).all():
                    raise ValueError("Non-finite EXL3 reconstruction")
                # Scale underflow can erase a complete channel even when each
                # input weight fits FP16. Compare in the transposed basis.
                if ((active_inputs & ~reconstructed.any(axis=1)).any()
                        or (active_outputs & ~reconstructed.any(axis=0)).any()):
                    raise ValueError("FP16 underflow erased a nonzero channel")
            for key, (dtype, _) in schema.items():
                stream.write(q[key].astype(DTYPES[dtype], copy=False))
        except (FloatingPointError, QuantizeError, ValueError) as exc:
            raise ValueError(f"Cannot convert {self.prefix}: {exc}") from exc


def _projection(prefix: str, tensors: dict[str, Tensor], bits: float, seed: int) -> Projection:
    codes, scales = tensors[prefix + PACKED], tensors.get(prefix + SCALE)
    if scales is None or codes.dtype != "U8" or scales.dtype != "U8":
        raise ValueError(f"Expected paired U8 weights and scales for {prefix}")
    if not prefix or prefix + ".weight" in tensors:
        raise ValueError(f"Conflicting weight names for {prefix}")
    rows, cols = _shape(codes.shape, scales.shape)
    if rows % HAD_SIZE or cols % HAD_SIZE:
        return Projection(prefix, codes, scales, None, seed)
    return Projection(prefix, codes, scales, bits, seed)


def _check_expert(prefix: str, shape: tuple[int, ...], bits: float | None,
                  experts: dict[str, dict[str, tuple[int, ...]]]) -> None:
    parent, _, label = prefix.rpartition(".")
    if not re.search(r"(?:^|\.)experts\.(?:0|[1-9][0-9]*)$", parent):
        if bits is not None and bits not in SUPPORTED_DENSE_K:
            raise ValueError(f"K{bits} requires a routed expert: {prefix}")
        return
    role = EXPERT_ROLES.get(label)
    shapes = experts.setdefault(parent, {})
    if not role or role in shapes or len(shape) != 2:
        raise ValueError(f"Invalid or duplicate expert projection: {prefix}")
    # Gate and up project to the intermediate width. Down goes the other way.
    normalized = shape[::-1] if role == "down" else shape
    if any(other != normalized for other in shapes.values()):
        raise ValueError(f"Inconsistent expert shapes: {parent}")
    shapes[role] = normalized


def _plan(tensors: dict[str, Tensor], bits: float, seed: int) -> dict[Path, dict[str, Tensor | Projection]]:
    shards: dict[Path, dict[str, Tensor | Projection]] = {}
    experts: dict[str, dict[str, tuple[int, ...]]] = {}
    count = 0
    for name, tensor in sorted(tensors.items()):
        if name.endswith(SCALE):
            if name.removesuffix(SCALE) + PACKED not in tensors:
                raise ValueError(f"Unpaired scale: {name}")
            continue
        job: Tensor | Projection = tensor
        if name.endswith(PACKED):
            job = _projection(name.removesuffix(PACKED), tensors, bits, seed + count)
            rows, half = job.codes.shape
            _check_expert(job.prefix, (rows, 2 * half), job.bits, experts)
            count += 1
        elif tensor.dtype not in DENSE_TYPES or name.endswith((
            ".trellis", ".suh", ".svh", ".mul1", ".mcg", ".weight_scale_inv", ".weight_shape",
        )):
            raise ValueError(f"Unexpected tensor: {name} ({tensor.dtype})")
        elif name.endswith(".weight"):
            _check_expert(name.removesuffix(".weight"), tensor.shape, None, experts)
        shards.setdefault(tensor.path, {})[name] = job
    if not count:
        raise ValueError("No MXFP4 matrices in checkpoint")
    return shards


def _output_header(jobs: dict[str, Tensor | Projection]) -> tuple[bytes, int, list[str]]:
    header = {}
    offset = 0
    for name, job in jobs.items():
        if isinstance(job, Tensor):
            entries = {name: (job.dtype, job.shape)}
        else:
            entries = {f"{job.prefix}.{k}": spec for k, spec in job.schema().items()}
        for key, (dtype, shape) in entries.items():
            end = offset + math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
            header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
            offset = end
    raw = encode_header(header)
    if len(raw) - 8 > MAX_HEADER_BYTES:
        raise ValueError("Output shard header exceeds the safetensors limit")
    return raw, offset, list(header)


def _write_json(path: Path, doc: dict) -> None:
    with atomic(path) as stream:
        for chunk in json.JSONEncoder(separators=(",", ":"), allow_nan=False).iterencode(doc):
            stream.write(chunk.encode())


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_pack(stage: Path, shards: dict[Path, dict[str, Tensor | Projection]], manifest: dict) -> dict:
    # One MX pair can generate four entries. Check the expanded index against
    # the engine limits before spending time or memory on the first matrix.
    wm = {}
    prepared = []
    total = 0
    for i, (_, jobs) in enumerate(sorted(shards.items()), 1):
        filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        header, size, names = _output_header(jobs)
        if len(wm) + len(names) > MAX_TENSORS:
            raise ValueError("Too many output tensors for the engine index")
        wm.update(dict.fromkeys(names, filename))
        total += size
        prepared.append((filename, header, size, jobs))
    _write_json(stage / INDEX, {"metadata": {"total_size": total}, "weight_map": wm})
    if (stage / INDEX).stat().st_size > MAX_INDEX_BYTES:
        raise ValueError("Output index exceeds the engine byte limit")
    del wm
    digests = {INDEX: _digest(stage / INDEX)}
    encoded = fallback = 0
    for filename, header, size, jobs in prepared:
        with atomic(stage / filename) as stream:
            stream.write(header)
            for job in jobs.values():
                if isinstance(job, Tensor):
                    stream.writelines(job.dense_chunks())
                else:
                    job.write(stream, manifest["beam_width"])
                    encoded += job.bits is not None
                    fallback += job.bits is None
            if stream.tell() != len(header) + size:
                raise ValueError(f"Output size mismatch in {filename}")
        digests[filename] = _digest(stage / filename)
    result = dict(manifest, sha256=digests, payload_bytes=total, quantized=encoded, dense_fallbacks=fallback)
    _write_json(stage / "manifest.json", result)
    return result


def _publish(stage: Path, parent: int, name: str) -> None:
    # POSIX rename can overwrite an empty directory created after preflight.
    # Linux renameat2 makes the existence check part of the rename.
    rename_noreplace = 1
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError:
        raise OSError(errno.ENOSYS, "Atomic publication requires Linux renameat2") from None
    with directory(stage.parent) as src:
        if rename(src, os.fsencode(stage.name), parent, os.fsencode(name), rename_noreplace):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), name)
        sync_folder(parent)
        sync_folder(src)


def convert(source: Path, output: Path, *, source_revision: str, calibration_id: str = "none",
            bits: float = 2.5, seed: int = 42, beam_width: int = 8) -> dict:
    """Publish the verified shards, index and provenance together in a new directory."""
    if type(bits) not in (int, float) or bits not in SUPPORTED_EXPERT_K:
        raise ValueError(f"Unsupported EXL3 rate {bits!r}")
    if type(seed) is not int or seed < 0 or type(beam_width) is not int or not 1 <= beam_width <= MAX_BEAM:
        raise ValueError(f"Use a nonnegative seed and a beam width from 1 to {MAX_BEAM}")
    for label in (source_revision, calibration_id):
        if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9_.:+-]{1,256}", label):
            raise ValueError("Use a source revision and calibration ID without paths or spaces")
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new output directory: {output}")
    shards = _plan(inventory(source), bits, seed)
    manifest = dict(format="exl3-mul1", source_revision=source_revision, calibration_id=calibration_id,
                    bits=bits, seed=seed, seed_rule="seed + zero-based sorted weight_packed index",
                    beam_width=beam_width, scale_convention="E8M0: 2^(e-127) per 32 input weights",
                    packing="E2M1 low nibble first", expert_roles=EXPERT_ROLES.copy())
    # A failed conversion, even in the last shard, must not expose a partial pack.
    with directory(output.parent, create=True) as parent:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "pack"
            stage.mkdir()
            result = _write_pack(stage, shards, manifest)
            _publish(stage, parent, output.name)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the converted weights")
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--calibration-id", default="none", help="Provenance label only; this tool does not calibrate")
    parser.add_argument("--bits", type=float, choices=sorted(SUPPORTED_EXPERT_K), default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam-width", type=int, default=8)
    try:
        manifest = convert(**vars(parser.parse_args(argv)))
    except (OSError, ValueError) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
