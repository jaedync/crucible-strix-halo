#!/usr/bin/env python3
# Copyright 2026 Crucible Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantize a Qwen4-35B-A3B BF16/FP8 MTP sidecar (e.g. Dec 7 1207) to Crucible EXL3.

Reads an official Qwen4-35B-A3B BF16/FP8 `mtp4.safetensors` sidecar, a local Hugging Face
Qwen4-35B-A3B checkpoint directory (`model.safetensors.index.json`), or fetches the exact
pinned `mtp.*` byte ranges from Hugging Face (`--from-hf 1207|pre-1207`), quantizes the
MTP layer's linear projections to Crucible-compatible EXL3 (`trellis`/`suh`/`svh`/`mul1`
with codebook marker `0x83DCD12D`), preserves all unquantized norms/routers/hyper-connections
and revision fingerprints verbatim, and writes a verified standalone `mtp4.safetensors`.

By default:
  - Routed MoE experts (`256 x 3`): EXL3 K=4
  - Shared MoE expert (`3`): EXL3 K=6
  - QSA self-attention projections (`5`): EXL3 K=6
  - `mtp.fc_embedding` and `mtp.fc_hidden`: kept in BF16 (`weight` `[2048, 2048]`)
    Keeping both pre-layer projections in BF16 preserves full precision on the near-identity
    `mtp.fc_hidden` matrix, removes any need for `mtp_fc_hidden_bf16.safetensors`, and lets
    Crucible unlock `MtpMaxRows = 32` for batched multi-stream MTP passes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

# Ensure sibling repo imports work when invoked as `python3 tools/quantize_qwen4_mtp_exl3.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.fetch_qwen4_mtp_bf16 import (
    DEFAULT_BASE_URL as PRE_1207_BASE_URL,
    EXPECTED_TENSOR_SHA256 as PRE_1207_FC_HIDDEN_SHA256,
    MTP_1207_BASE_URL,
    MTP_1207_NORM_SHA256,
    MTP_1207_TENSOR_SHA256 as MTP_1207_FC_HIDDEN_SHA256,
    MTP_NORM_TENSOR_NAME,
    PRE_1207_NORM_SHA256,
)

HAD_SIZE = 128
HAD_SCALE = np.float32(0.088388347648)
MUL1_MARKER = 0x83DCD12D
MUL1_MARKER_I32 = np.int32(MUL1_MARKER - (1 << 32))  # -2082680531
CODEBOOK_SCALE = np.float32(1.24371088)
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 100 * 1024 * 1024
MAX_RANGE_BYTES = 2 << 30
MAX_BEAM_WIDTH = 32767

# Matches engine/exl3/decode_support.h (`kSupportedDecodeK` + `kWideDecodeK` and `kSupportedMoeWidths`).
SUPPORTED_DENSE_K = frozenset({2, 3, 4, 5, 6, 7, 8})
SUPPORTED_MOE_WIDTHS: tuple[tuple[float, int], ...] = (
    (3, 5),
    (4, 6),
    (4, 8),
    (5, 8),
    (3, 7),
    (3.5, 7),
    (4, 7),
    (2, 6),
    (2.5, 6),
    (3, 6),
    (6, 8),
)

REVISION_PINS = {
    "pre-1207": {
        "base_url": PRE_1207_BASE_URL,
        "norm_sha256": PRE_1207_NORM_SHA256,
        "fc_hidden_sha256": PRE_1207_FC_HIDDEN_SHA256,
    },
    "1207": {
        "base_url": MTP_1207_BASE_URL,
        "norm_sha256": MTP_1207_NORM_SHA256,
        "fc_hidden_sha256": MTP_1207_FC_HIDDEN_SHA256,
    },
}

NORM_SHA_TO_REVISION = {
    PRE_1207_NORM_SHA256: "pre-1207",
    MTP_1207_NORM_SHA256: "1207",
}

DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class QuantizeError(Exception):
    """Fail-closed error for invalid inputs, parameters, or verification checks."""


@dataclass(frozen=True)
class MtpGeometry:
    """Geometry for a Qwen4-35B-A3B MTP layer (matches engine/model/flashnext/geometry.h)."""

    hidden: int = 2048
    streams: int = 4
    rank: int = 256
    qsa_q_width: int = 8192
    qsa_kv_width: int = 512
    qsa_idx_width: int = 640
    qsa_out_width: int = 4096
    head_dim: int = 256
    idx_dim: int = 128
    experts: int = 256
    moe_inter: int = 512

    @property
    def wide(self) -> int:
        return self.streams * self.hidden


QWEN4_GEOMETRY = MtpGeometry()


def _parse_k_value(text: str | float | int) -> float | int:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        val = float(text)
    else:
        try:
            val = float(str(text).strip())
        except ValueError as exc:
            raise QuantizeError(f"Invalid EXL3 bit width {text!r}.") from exc
    if not np.isfinite(val) or val * 2 != int(val * 2):
        raise QuantizeError(f"EXL3 bit width must be integer or half-integer, got {text!r}.")
    return int(val) if val == int(val) else val


def _format_k_value(k: float | int) -> str:
    return str(int(k)) if float(k) == int(k) else f"{float(k):.1f}"


def _parse_fc_mode(value: str) -> str | int:
    clean = str(value).strip().lower()
    if clean == "bf16":
        return "bf16"
    if clean.startswith("k"):
        clean = clean[1:]
    k = _parse_k_value(clean)
    if not isinstance(k, int) or k not in SUPPORTED_DENSE_K:
        raise QuantizeError(f"Unsupported FC projection mode {value!r}; expected 'bf16' or integer K in 2..8.")
    return k


def _is_nonneg_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_shard_filename(shard: object, context: str) -> str:
    if (
        not isinstance(shard, str)
        or shard in ("", ".", "..")
        or ".." in shard
        or any(c in shard for c in ("/", "\\", "?", "#", "%"))
        or any(ch.isspace() for ch in shard)
    ):
        raise QuantizeError(f"Invalid shard filename {shard!r} in {context}.")
    return shard


def _validate_beam_width(beam_width: int) -> int:
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or not (1 <= beam_width <= MAX_BEAM_WIDTH):
        raise QuantizeError(f"Beam width must be an integer in 1..{MAX_BEAM_WIDTH} (got {beam_width!r}).")
    return beam_width


def _resolve_backend(backend: str, routed_k: float | int) -> str:
    if backend not in ("auto", "exllamav3", "torch", "cpu"):
        raise QuantizeError(f"Unsupported backend {backend!r}; expected 'auto', 'exllamav3', 'torch', or 'cpu'.")
    if backend == "auto":
        if _exllamav3_available() and isinstance(routed_k, int):
            return "exllamav3"
        if _torch_gpu_available():
            return "torch"
        return "cpu"
    if backend == "exllamav3" and not _exllamav3_available():
        raise QuantizeError(
            "Backend 'exllamav3' requested, but exllamav3 quantization extension with CUDA/ROCm GPU is not available."
        )
    if backend == "torch" and not _torch_gpu_available():
        raise QuantizeError("Backend 'torch' requested, but PyTorch with CUDA/ROCm GPU is not available.")
    return backend


def validate_quant_plan(
    *,
    routed_k: float | int,
    shared_k: float | int,
    dense_k: float | int,
    fc_embedding: str | int = "bf16",
    fc_hidden: str | int = "bf16",
) -> tuple[float | int, int, int, str | int, str | int]:
    """Validate bit-width choices against Crucible's supported kernel table."""
    rk = _parse_k_value(routed_k)
    sk = _parse_k_value(shared_k)
    dk = _parse_k_value(dense_k)
    if not isinstance(sk, int) or (rk, sk) not in SUPPORTED_MOE_WIDTHS:
        pairs = ", ".join(f"K{_format_k_value(r)}+K{s}" for r, s in SUPPORTED_MOE_WIDTHS)
        raise QuantizeError(
            f"Unsupported routed+shared EXL3 pair K{_format_k_value(rk)}+K{_format_k_value(sk)}; "
            f"Crucible supports: {pairs}."
        )
    if not isinstance(dk, int) or dk not in SUPPORTED_DENSE_K:
        raise QuantizeError(f"Unsupported dense EXL3 width K{_format_k_value(dk)}; Crucible supports integer K in 2..8.")
    fe = _parse_fc_mode(str(fc_embedding))
    fh = _parse_fc_mode(str(fc_hidden))
    return rk, sk, dk, fe, fh


_FP8_E4M3FN_LUT: np.ndarray | None = None


def fp8_e4m3fn_lut() -> np.ndarray:
    """Return the exact 256-entry OCP FP8 E4M3FN -> float32 lookup table."""
    global _FP8_E4M3FN_LUT
    if _FP8_E4M3FN_LUT is not None:
        return _FP8_E4M3FN_LUT
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = sign * (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = np.nan
        else:
            val = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[code] = np.float32(val)
    _FP8_E4M3FN_LUT = lut
    return lut


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequant_fp8_block128(codes_u8: np.ndarray, scale_inv: np.ndarray) -> np.ndarray:
    """Dequantize OCP FP8 E4M3FN tensor [O, I] with 128x128 block scale_inv [ceil(O/128), ceil(I/128)]."""
    codes = np.asarray(codes_u8, dtype=np.uint8)
    if codes.ndim != 2:
        raise QuantizeError(f"Expected 2D FP8 weight tensor, got shape {codes.shape}.")
    out_dim, in_dim = codes.shape
    go = (out_dim + 127) // 128
    gi = (in_dim + 127) // 128
    scales = np.asarray(scale_inv, dtype=np.float32)
    if scales.shape != (go, gi):
        raise QuantizeError(f"Expected FP8 weight_scale_inv shape {(go, gi)}, got {scales.shape}.")
    lut = fp8_e4m3fn_lut()
    vals = lut[codes]
    if not np.all(np.isfinite(vals)):
        raise QuantizeError("Encountered non-finite FP8 E4M3FN weight code (NaN).")
    if not np.all(np.isfinite(scales)):
        raise QuantizeError("Encountered non-finite FP8 weight_scale_inv value.")
    expanded = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:out_dim, :in_dim]
    return (vals * expanded).astype(np.float32, copy=False)


class SafetensorsReader:
    """Minimal zero-dependency safetensors reader supporting single files and sharded HF dirs."""

    def __init__(self, entries: dict[str, tuple[Path, int, str, list[int], int, int]], metadata: dict[str, str]):
        self._entries = entries
        self._metadata = metadata

    @classmethod
    def _parse_file_header(cls, path: Path) -> tuple[int, dict[str, object]]:
        if not path.is_file():
            raise QuantizeError(f"Missing safetensors file: {path}")
        size = path.stat().st_size
        if size < 8:
            raise QuantizeError(f"Truncated safetensors file: {path}")
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES or 8 + hdr_len > size:
                raise QuantizeError(f"Invalid safetensors header length {hdr_len} in {path}.")
            try:
                header = json.loads(f.read(hdr_len).decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise QuantizeError(f"Corrupt safetensors header in {path}: {exc}") from None
        if not isinstance(header, dict):
            raise QuantizeError(f"Invalid safetensors header in {path}: expected JSON object.")
        return hdr_len, header

    @classmethod
    def from_file(cls, path: Path) -> "SafetensorsReader":
        hdr_len, header = cls._parse_file_header(path)
        size = path.stat().st_size
        meta_raw = header.get("__metadata__")
        metadata = {str(k): str(v) for k, v in meta_raw.items()} if isinstance(meta_raw, dict) else {}
        entries: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
        data_base = 8 + hdr_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise QuantizeError(f"Invalid tensor entry {name!r} in {path}.")
            dtype = info.get("dtype")
            shape = info.get("shape")
            offsets = info.get("data_offsets")
            if dtype not in DTYPE_ITEMSIZE:
                raise QuantizeError(f"Unsupported dtype {dtype!r} for tensor {name!r} in {path}.")
            if not isinstance(shape, list) or not all(_is_nonneg_int(d) for d in shape):
                raise QuantizeError(f"Invalid shape {shape!r} for tensor {name!r} in {path}.")
            if not (isinstance(offsets, list) and len(offsets) == 2 and all(_is_nonneg_int(x) for x in offsets)):
                raise QuantizeError(f"Invalid data_offsets {offsets!r} for tensor {name!r} in {path}.")
            start, end = offsets
            expected = DTYPE_ITEMSIZE[dtype]
            for d in shape:
                expected *= d
            if end < start or (end - start) != expected or data_base + end > size:
                raise QuantizeError(f"Tensor {name!r} byte range [{start}, {end}) does not match shape/file size in {path}.")
            entries[name] = (path, data_base, dtype, shape, start, end)
        return cls(entries, metadata)

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir: Path, prefix: str = "mtp.") -> "SafetensorsReader":
        sidecar = ckpt_dir / "mtp4.safetensors"
        if sidecar.is_file():
            return cls.from_file(sidecar)
        index_path = ckpt_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise QuantizeError(f"Directory {ckpt_dir} has neither mtp4.safetensors nor model.safetensors.index.json.")
        try:
            if index_path.stat().st_size > MAX_INDEX_BYTES:
                raise QuantizeError(f"{index_path} exceeds {MAX_INDEX_BYTES} byte limit.")
            doc = json.loads(index_path.read_text(encoding="utf-8"))
            wm = doc["weight_map"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise QuantizeError(f"Invalid model.safetensors.index.json in {ckpt_dir}: {exc}") from None
        if not isinstance(wm, dict):
            raise QuantizeError(f"Invalid weight_map in {index_path}.")
        shards_needed: dict[str, list[str]] = {}
        for name, shard in wm.items():
            if not name.startswith(prefix):
                continue
            shard_clean = _validate_shard_filename(shard, str(index_path))
            shards_needed.setdefault(shard_clean, []).append(name)
        if not shards_needed:
            raise QuantizeError(f"No tensors with prefix {prefix!r} found in {index_path}.")
        entries: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
        metadata: dict[str, str] = {}
        for shard_name, names in sorted(shards_needed.items()):
            shard_reader = cls.from_file(ckpt_dir / shard_name)
            metadata.update(shard_reader.metadata())
            for name in names:
                if name not in shard_reader._entries:
                    raise QuantizeError(f"Indexed tensor {name!r} missing from shard {shard_name}.")
                entries[name] = shard_reader._entries[name]
        return cls(entries, metadata)

    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    def has(self, name: str) -> bool:
        return name in self._entries

    def tensor_names(self) -> list[str]:
        return sorted(self._entries.keys())

    def info(self, name: str) -> tuple[str, list[int], int]:
        if name not in self._entries:
            raise QuantizeError(f"Required tensor {name!r} is missing.")
        _, _, dtype, shape, start, end = self._entries[name]
        return dtype, list(shape), end - start

    def total_bytes(self) -> int:
        return sum(e[5] - e[4] for e in self._entries.values())

    def read_raw(self, name: str) -> bytes:
        if name not in self._entries:
            raise QuantizeError(f"Required tensor {name!r} is missing.")
        path, data_base, _, _, start, end = self._entries[name]
        with open(path, "rb") as f:
            f.seek(data_base + start)
            raw = f.read(end - start)
        if len(raw) != end - start:
            raise QuantizeError(f"Short read for tensor {name!r} in {path}.")
        return raw

    def read_numpy(self, name: str) -> np.ndarray:
        dtype, shape, _ = self.info(name)
        raw = self.read_raw(name)
        np_map = {
            "U8": "<u1",
            "I8": "<i1",
            "F8_E4M3": "<u1",
            "I16": "<i2",
            "U16": "<u2",
            "F16": "<f2",
            "I32": "<i4",
            "U32": "<u4",
            "F32": "<f4",
            "I64": "<i8",
            "U64": "<u8",
            "F64": "<f8",
        }
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, tuple(shape))
        if dtype not in np_map:
            raise QuantizeError(f"Cannot decode dtype {dtype!r} for {name!r} into NumPy.")
        return np.frombuffer(raw, dtype=np_map[dtype]).reshape(tuple(shape)).copy()


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise QuantizeError(f"Refused non-HTTPS URL: {url}")


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_https_url(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            if urllib.parse.urlparse(req.full_url).hostname != urllib.parse.urlparse(newurl).hostname:
                new_req.remove_header("Authorization")
        return new_req


def _http_get(url: str, *, byte_range: tuple[int, int] | None = None, max_bytes: int | None = None, timeout: int = 120) -> bytes:
    _validate_https_url(url)
    headers = {"User-Agent": "crucible-quantize-qwen4-mtp-exl3/1"}
    if byte_range is not None:
        if byte_range[0] < 0 or byte_range[1] < byte_range[0]:
            raise QuantizeError(f"Invalid HTTP byte range {byte_range!r} for {url}.")
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_HttpsOnlyRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if byte_range is not None:
                if status != 206:
                    raise QuantizeError(f"Server returned HTTP {status} instead of 206 for Range request on {url}.")
                expected_cr = f"bytes {byte_range[0]}-{byte_range[1]}/"
                content_range = resp.headers.get("Content-Range", "")
                if not content_range.startswith(expected_cr):
                    raise QuantizeError(
                        f"Unexpected Content-Range {content_range!r} (expected prefix {expected_cr!r}) for {url}."
                    )
            buf = bytearray()
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                buf.extend(chunk)
                if max_bytes is not None and len(buf) > max_bytes:
                    raise QuantizeError(f"Response exceeded {max_bytes} bytes for {url}.")
            return bytes(buf)
    except (OSError, urllib.error.URLError) as exc:
        raise QuantizeError(f"HTTP fetch failed for {url}: {exc}") from None


def fetch_mtp_sidecar_from_hf(revision: str, out_path: Path, *, verbose: bool = True) -> Path:
    """Download only the pinned `mtp.*` byte ranges from Hugging Face into a standalone safetensors file."""
    if revision not in REVISION_PINS:
        raise QuantizeError(f"Unsupported HF revision {revision!r}; expected '1207' or 'pre-1207'.")
    pin = REVISION_PINS[revision]
    base_url = pin["base_url"].rstrip("/")
    idx_bytes = _http_get(f"{base_url}/model.safetensors.index.json", max_bytes=MAX_INDEX_BYTES)
    try:
        doc = json.loads(idx_bytes.decode("utf-8"))
        if not isinstance(doc, dict):
            raise TypeError("index JSON root must be an object")
        wm = doc["weight_map"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        raise QuantizeError(f"Invalid HF model.safetensors.index.json: {exc}") from None
    if not isinstance(wm, dict):
        raise QuantizeError("Invalid HF model.safetensors.index.json: weight_map must be an object.")
    by_shard: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if isinstance(k, str) and k.startswith("mtp."):
            shard_clean = _validate_shard_filename(shard, "HF index")
            by_shard.setdefault(shard_clean, []).append(k)
    if not by_shard:
        raise QuantizeError("No mtp.* tensors found in Hugging Face index.")

    tensors_out: dict[str, tuple[str, list[int], bytes]] = {}
    for shard, keys in sorted(by_shard.items()):
        shard_url = f"{base_url}/{urllib.parse.quote(shard, safe='')}"
        hl_raw = _http_get(shard_url, byte_range=(0, 7), max_bytes=8)
        if len(hl_raw) != 8:
            raise QuantizeError(f"Short header length read for {shard}: got {len(hl_raw)} bytes, expected 8.")
        hdr_len = struct.unpack("<Q", hl_raw)[0]
        if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            raise QuantizeError(f"Invalid header length {hdr_len} in {shard}.")
        hdr_raw = _http_get(shard_url, byte_range=(8, 8 + hdr_len - 1), max_bytes=hdr_len)
        if len(hdr_raw) != hdr_len:
            raise QuantizeError(f"Short header read for {shard}: got {len(hdr_raw)} bytes, expected {hdr_len}.")
        try:
            hdr = json.loads(hdr_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise QuantizeError(f"Corrupt safetensors header in {shard}: {exc}") from None
        if not isinstance(hdr, dict):
            raise QuantizeError(f"Invalid safetensors header in {shard}: expected JSON object.")

        ranges: list[tuple[int, int, str]] = []
        for k in keys:
            info = hdr.get(k)
            if not isinstance(info, dict):
                raise QuantizeError(f"Missing or invalid tensor metadata for {k!r} in {shard}.")
            dtype = info.get("dtype")
            shape = info.get("shape")
            offsets = info.get("data_offsets")
            if dtype not in DTYPE_ITEMSIZE:
                raise QuantizeError(f"Unsupported dtype {dtype!r} for {k!r} in {shard}.")
            if not isinstance(shape, list) or not all(_is_nonneg_int(d) for d in shape):
                raise QuantizeError(f"Invalid shape {shape!r} for {k!r} in {shard}.")
            if not (isinstance(offsets, list) and len(offsets) == 2 and all(_is_nonneg_int(x) for x in offsets)):
                raise QuantizeError(f"Invalid data_offsets {offsets!r} for {k!r} in {shard}.")
            a, b = offsets
            expected = DTYPE_ITEMSIZE[dtype]
            for d in shape:
                expected *= d
            if b <= a or (b - a) != expected:
                raise QuantizeError(
                    f"Invalid or empty data_offsets [{a}, {b}) for {k!r} in {shard} (expected {expected} bytes)."
                )
            ranges.append((a, b, k))
        ranges.sort()

        # Merge adjacent/close ranges (<= 64 KiB gap) to minimize HTTP round trips.
        merged: list[tuple[int, int, list[tuple[int, int, str]]]] = []
        for a, b, k in ranges:
            if merged and a - merged[-1][1] <= 65536 and (max(merged[-1][1], b) - merged[-1][0]) <= MAX_RANGE_BYTES:
                merged[-1][2].append((a, b, k))
                merged[-1] = (merged[-1][0], max(merged[-1][1], b), merged[-1][2])
            else:
                merged.append((a, b, [(a, b, k)]))
        data_base = 8 + hdr_len
        for m_start, m_end, items in merged:
            nbytes = m_end - m_start
            if nbytes <= 0 or nbytes > MAX_RANGE_BYTES:
                raise QuantizeError(f"Invalid merged range size {nbytes} bytes on {shard}.")
            if verbose:
                print(f"Fetching {shard}: {len(items)} tensors ({nbytes / 1e6:.2f} MB)...", file=sys.stderr)
            blob = _http_get(shard_url, byte_range=(data_base + m_start, data_base + m_end - 1), max_bytes=nbytes)
            if len(blob) != nbytes:
                raise QuantizeError(f"Short range read on {shard}: got {len(blob)}, expected {nbytes}.")
            for a, b, k in items:
                info = hdr[k]
                tensors_out[k] = (info["dtype"], list(info["shape"]), blob[a - m_start : b - m_start])

    norm_raw = tensors_out.get(MTP_NORM_TENSOR_NAME, (None, None, None))[2]
    fh_raw = tensors_out.get("mtp.fc_hidden.weight", (None, None, None))[2]
    if norm_raw is None or hashlib.sha256(norm_raw).hexdigest() != pin["norm_sha256"]:
        raise QuantizeError(f"Fetched {MTP_NORM_TENSOR_NAME} SHA-256 mismatch for revision {revision}.")
    if fh_raw is None or hashlib.sha256(fh_raw).hexdigest() != pin["fc_hidden_sha256"]:
        raise QuantizeError(f"Fetched mtp.fc_hidden.weight SHA-256 mismatch for revision {revision}.")

    write_safetensors_atomic(
        out_path,
        tensors_out,
        metadata={"crucible_mtp_revision": revision, "crucible_mtp_source": base_url},
    )
    return out_path


# ---- Pure-NumPy EXL3 mul1 encoder (CPU backend & unit-test oracle) ----

_HAD128_CACHE: np.ndarray | None = None
_MUL1_CB_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_TC_PERM_CACHE: np.ndarray | None = None


def _had128() -> np.ndarray:
    global _HAD128_CACHE
    if _HAD128_CACHE is None:
        h = np.ones((1, 1), dtype=np.float32)
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        _HAD128_CACHE = h * HAD_SCALE
    return _HAD128_CACHE


def _tensor_core_perm() -> np.ndarray:
    global _TC_PERM_CACHE
    if _TC_PERM_CACHE is None:
        lane = np.arange(32)
        rows = 2 * (lane % 4)
        cols = lane // 4
        _TC_PERM_CACHE = np.stack(
            [
                rows * 16 + cols,
                (rows + 1) * 16 + cols,
                (rows + 8) * 16 + cols,
                (rows + 9) * 16 + cols,
                rows * 16 + cols + 8,
                (rows + 1) * 16 + cols + 8,
                (rows + 8) * 16 + cols + 8,
                (rows + 9) * 16 + cols + 8,
            ],
            axis=-1,
        ).reshape(256)
    return _TC_PERM_CACHE


def _mul1_codebook_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cb_f32[65536], sorted_vals[65536], sorted_states[65536]) for exact mul1 FP16 codebook."""
    global _MUL1_CB_CACHE
    if _MUL1_CB_CACHE is not None:
        return _MUL1_CB_CACHE
    states = np.arange(65536, dtype=np.uint64)
    prod = (states * np.uint64(MUL1_MARKER)) & np.uint64(0xFFFFFFFF)
    byte_sum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (np.uint16(0x6400) + byte_sum.astype(np.uint16)).view(np.float16)
    inv = np.array(0x1EEE, dtype=np.uint16).view(np.float16).astype(np.float64)
    bias = np.array(0xC931, dtype=np.uint16).view(np.float16).astype(np.float64)
    cb_f16 = (h.astype(np.float64) * inv + bias).astype(np.float16)
    cb_f32 = cb_f16.astype(np.float32)
    order = np.argsort(cb_f32)
    _MUL1_CB_CACHE = (cb_f32, cb_f32[order], order.astype(np.uint16))
    return _MUL1_CB_CACHE


def _bit_widths_for_k(bits: float | int) -> np.ndarray:
    whole = int(bits)
    half = float(bits) != whole
    if half:
        return whole + (np.arange(256, dtype=np.int32) % 2)
    return np.full(256, whole, dtype=np.int32)


def _pack_tile_symbols(syms: np.ndarray, bits: float | int) -> np.ndarray:
    """Pack [T, 256] variable/fixed-width symbols MSB-first into EXL3 SWAP16 int16 [T, 16*K]."""
    num_tiles = syms.shape[0]
    widths = _bit_widths_for_k(bits)
    total_bits = int(256 * float(bits))
    if total_bits % 32 != 0:
        raise QuantizeError(f"Unsupported bit count {total_bits} for EXL3 tile packing.")
    n_u32 = total_bits // 32
    words = np.zeros((num_tiles, n_u32), dtype=np.uint32)
    bit_pos = 0
    for i in range(256):
        w = int(widths[i])
        val = syms[:, i].astype(np.uint32) & np.uint32((1 << w) - 1)
        q0 = bit_pos // 32
        off = bit_pos % 32
        if off + w <= 32:
            words[:, q0] |= val << np.uint32(32 - off - w)
        else:
            hi_bits = 32 - off
            lo_bits = w - hi_bits
            words[:, q0] |= val >> np.uint32(lo_bits)
            words[:, q0 + 1] |= (val & np.uint32((1 << lo_bits) - 1)) << np.uint32(32 - lo_bits)
        bit_pos += w
    out_u16 = np.empty((num_tiles, n_u32 * 2), dtype=np.uint16)
    out_u16[:, 0::2] = (words & np.uint32(0xFFFF)).astype(np.uint16)
    out_u16[:, 1::2] = (words >> np.uint32(16)).astype(np.uint16)
    return out_u16.view(np.int16)


def _beam_pass_cpu(
    tiles_tc: np.ndarray,
    widths: np.ndarray,
    ends: np.ndarray,
    s_init: np.ndarray,
    eff_beam: int,
    *,
    constrain_tail: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one 256-step beam pass starting from s_init[T], returning (syms[T,256], end_state[T], mse[T])."""
    cb, _, _ = _mul1_codebook_tables()
    t_count = tiles_tc.shape[0]
    total_bits = int(ends[-1])
    states = s_init[:, None].astype(np.int32)
    costs = np.zeros((t_count, 1), dtype=np.float32)
    parent_idx = np.empty((256, t_count, eff_beam), dtype=np.int16)
    chosen_sym = np.empty((256, t_count, eff_beam), dtype=np.uint16)
    tile_ar = np.arange(t_count)[:, None]

    for i in range(256):
        d = int(widths[i])
        rem = total_bits - int(ends[i])
        cur_b = states.shape[1]
        tgt = tiles_tc[:, i][:, None, None]

        if not constrain_tail or rem >= 16:
            n_cand = 1 << d
            cand_syms = np.arange(n_cand, dtype=np.int32)[None, None, :]
            next_s = ((states[:, :, None] << d) | cand_syms) & 0xFFFF
            sym_flat = np.broadcast_to(cand_syms, (t_count, cur_b, n_cand)).reshape(t_count, cur_b * n_cand)
        else:
            constrained = min(d, 16 - rem)
            free = d - constrained
            n_cand = 1 << free
            fixed_lo = ((s_init.astype(np.int32) >> rem) & ((1 << constrained) - 1))[:, None, None]
            if free > 0:
                hi_vals = (np.arange(n_cand, dtype=np.int32) << constrained)[None, None, :]
                cand_syms = hi_vals | fixed_lo
            else:
                cand_syms = fixed_lo
            next_s = ((states[:, :, None] << d) | cand_syms) & 0xFFFF
            sym_flat = np.broadcast_to(cand_syms, (t_count, cur_b, n_cand)).reshape(t_count, cur_b * n_cand)

        err = cb[next_s] - tgt
        cand_costs = (costs[:, :, None] + err * err).reshape(t_count, cur_b * n_cand)
        next_flat = next_s.reshape(t_count, cur_b * n_cand)

        total_c = cur_b * n_cand
        keep = min(eff_beam, total_c)
        if keep < total_c:
            top = np.argpartition(cand_costs, keep - 1, axis=1)[:, :keep]
        else:
            top = np.broadcast_to(np.arange(total_c)[None, :], (t_count, total_c))

        costs = cand_costs[tile_ar, top]
        states = next_flat[tile_ar, top]
        parent_idx[i, :, :keep] = (top // n_cand).astype(np.int16)
        chosen_sym[i, :, :keep] = sym_flat[tile_ar, top].astype(np.uint16)

    ar_t = np.arange(t_count)
    best_slot = np.argmin(costs, axis=1)
    end_states = states[ar_t, best_slot].astype(np.uint16)
    mses = costs[ar_t, best_slot] / np.float32(256.0)
    syms = np.empty((t_count, 256), dtype=np.uint16)
    slot = best_slot
    for i in range(255, -1, -1):
        syms[:, i] = chosen_sym[i, ar_t, slot]
        slot = parent_idx[i, ar_t, slot]
    return syms, end_states, mses


def _encode_tiles_beam_cpu(
    tiles_tc: np.ndarray,
    bits: float | int,
    *,
    beam_width: int = 8,
) -> tuple[np.ndarray, float]:
    """Wrap-around tail-biting beam search over the mul1 codebook for tiles [T, 256] in tensor-core order."""
    widths = _bit_widths_for_k(bits)
    ends = np.cumsum(widths)
    _validate_beam_width(beam_width)
    max_w = int(np.max(widths))
    eff_beam = max(1, min(beam_width, 4 if max_w >= 7 else 8 if max_w >= 5 else beam_width))

    # Warm-up 16 tail positions (240..255) to obtain an optimal circular start state without a full second pass.
    cb, _, _ = _mul1_codebook_tables()
    t_count = tiles_tc.shape[0]
    w_states = np.zeros((t_count, 1), dtype=np.int32)
    w_costs = np.zeros((t_count, 1), dtype=np.float32)
    tile_ar = np.arange(t_count)[:, None]
    for i in range(240, 256):
        d = int(widths[i])
        n_cand = 1 << d
        cand_syms = np.arange(n_cand, dtype=np.int32)[None, None, :]
        next_s = ((w_states[:, :, None] << d) | cand_syms) & 0xFFFF
        err = cb[next_s] - tiles_tc[:, i][:, None, None]
        cand_costs = (w_costs[:, :, None] + err * err).reshape(t_count, w_states.shape[1] * n_cand)
        next_flat = next_s.reshape(t_count, w_states.shape[1] * n_cand)
        keep = min(eff_beam, cand_costs.shape[1])
        top = np.argpartition(cand_costs, keep - 1, axis=1)[:, :keep] if keep < cand_costs.shape[1] else np.broadcast_to(
            np.arange(cand_costs.shape[1])[None, :], (t_count, cand_costs.shape[1])
        )
        w_costs = cand_costs[tile_ar, top]
        w_states = next_flat[tile_ar, top]
    s_init = w_states[np.arange(t_count), np.argmin(w_costs, axis=1)].astype(np.uint16)

    syms, end_s, mses = _beam_pass_cpu(tiles_tc, widths, ends, s_init, eff_beam, constrain_tail=False)

    # Any tile whose end state drifted from s_init gets one wrap-around retry, then a constrained-tail fallback.
    unconverged = np.nonzero(end_s != s_init)[0]
    if unconverged.size > 0:
        s_next = end_s[unconverged]
        syms2, end_s2, mses2 = _beam_pass_cpu(
            tiles_tc[unconverged], widths, ends, s_next, eff_beam, constrain_tail=False
        )
        syms[unconverged] = syms2
        mses[unconverged] = mses2
        still = unconverged[end_s2 != s_next]
        if still.size > 0:
            s_fix = end_s2[end_s2 != s_next]
            syms3, _, mses3 = _beam_pass_cpu(
                tiles_tc[still], widths, ends, s_fix, eff_beam, constrain_tail=True
            )
            syms[still] = syms3
            mses[still] = mses3

    return syms, float(np.mean(mses))


def quantize_matrix_cpu(
    weight_io: np.ndarray,
    *,
    bits: float | int,
    seed: int = 0,
    beam_width: int = 8,
) -> dict[str, np.ndarray]:
    """Quantize float32 matrix W [I, O] to Crucible EXL3 mul1 tensors on CPU."""
    _validate_beam_width(beam_width)
    w = np.asarray(weight_io, dtype=np.float32).copy()
    if w.ndim != 2:
        raise QuantizeError(f"Expected 2D matrix [I, O], got {w.shape}.")
    in_dim, out_dim = w.shape
    if in_dim % HAD_SIZE != 0 or out_dim % HAD_SIZE != 0:
        raise QuantizeError(f"Matrix dimensions {(in_dim, out_dim)} must be multiples of {HAD_SIZE}.")

    rng = np.random.default_rng(seed)
    su_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)
    sv_sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=out_dim)

    # Output-channel RMS scaling (`out_scales: always`).
    out_rms = np.sqrt(np.mean(w * w, axis=0))
    mean_out = float(np.mean(out_rms))
    if mean_out > 1e-30:
        out_scales = out_rms / mean_out
    else:
        out_scales = np.zeros_like(out_rms)
    zero_out = np.abs(out_scales) < 1e-30
    safe_out = np.where(zero_out, np.float32(0.1), out_scales)
    sv = (sv_sign * safe_out).astype(np.float32)
    w /= sv[None, :]
    sv[zero_out] = np.float32(0.0)

    # Right 128-point Sylvester Hadamard.
    h = _had128()
    w = (w.reshape(in_dim, out_dim // HAD_SIZE, HAD_SIZE) @ h).reshape(in_dim, out_dim)

    # Input-channel RMS scaling (zero input channels stay exact zero in suh).
    in_rms = np.sqrt(np.mean(w * w, axis=1))
    zero_in = np.abs(in_rms) < 1e-30
    safe_in = np.where(zero_in, np.float32(0.1), in_rms)
    su = (su_sign * (safe_in / CODEBOOK_SCALE)).astype(np.float32)
    w /= su[:, None]
    su[zero_in] = np.float32(0.0)

    # Left 128-point Sylvester Hadamard.
    w = (h @ w.reshape(in_dim // HAD_SIZE, HAD_SIZE, out_dim)).reshape(in_dim, out_dim)

    # Permute tiles to tensor-core fragment order.
    ti, to = in_dim // 16, out_dim // 16
    perm = _tensor_core_perm()
    tiles_tc = w.reshape(ti, 16, to, 16).transpose(0, 2, 1, 3).reshape(ti * to, 256)[:, perm]

    # Global scale search on a wrapped-diagonal tile sample.
    sample_n = min(tiles_tc.shape[0], 16)
    sample_idx = np.linspace(0, tiles_tc.shape[0] - 1, sample_n, dtype=np.int64)
    sample_tiles = tiles_tc[sample_idx]
    best_scale = 1.0
    best_loss = float("inf")
    search_beam = min(beam_width, 4)
    for sc in (0.75, 0.88, 1.0, 1.12, 1.25):
        _, mse = _encode_tiles_beam_cpu(sample_tiles * np.float32(sc), bits, beam_width=search_beam)
        loss = mse / (sc * sc)
        if loss < best_loss:
            best_loss = loss
            best_scale = sc
    # Fine refinement around best_scale.
    for delta in (-0.06, -0.03, 0.03, 0.06):
        sc = max(0.2, best_scale + delta)
        _, mse = _encode_tiles_beam_cpu(sample_tiles * np.float32(sc), bits, beam_width=search_beam)
        loss = mse / (sc * sc)
        if loss < best_loss:
            best_loss = loss
            best_scale = sc

    tiles_scaled = tiles_tc * np.float32(best_scale)
    su = su / np.float32(best_scale)

    with np.errstate(over="ignore"):
        suh = su.astype(np.float16)
        svh = sv.astype(np.float16)
    if not np.all(np.isfinite(suh)) or not np.all(np.isfinite(svh)):
        raise QuantizeError("Non-finite suh/svh scale value after FP16 cast (weight magnitude overflows FP16).")

    syms, _ = _encode_tiles_beam_cpu(tiles_scaled, bits, beam_width=beam_width)
    trellis = _pack_tile_symbols(syms, bits).reshape(ti, to, int(16 * float(bits)))
    return {
        "trellis": trellis,
        "suh": suh,
        "svh": svh,
        "mul1": np.array(MUL1_MARKER_I32, dtype=np.int32),
    }


# ---- PyTorch GPU backend (ROCm / CUDA, zero custom C++ extensions required) ----


def _torch_gpu_available() -> bool:
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _torch_pack_tile_symbols(syms_u16, bits: float | int):
    """Pack GPU tensor syms [T, 256] (int32/int64) MSB-first into EXL3 SWAP16 int16 [T, 16*K]."""
    import torch  # noqa: PLC0415

    device = syms_u16.device
    num_tiles = syms_u16.shape[0]
    widths = _bit_widths_for_k(bits)
    total_bits = int(256 * float(bits))
    n_u32 = total_bits // 32
    words = torch.zeros((num_tiles, n_u32), dtype=torch.int64, device=device)
    bit_pos = 0
    for i in range(256):
        w = int(widths[i])
        val = syms_u16[:, i].to(torch.int64) & ((1 << w) - 1)
        q0 = bit_pos // 32
        off = bit_pos % 32
        if off + w <= 32:
            words[:, q0] |= val << (32 - off - w)
        else:
            hi_bits = 32 - off
            lo_bits = w - hi_bits
            words[:, q0] |= val >> lo_bits
            words[:, q0 + 1] |= (val & ((1 << lo_bits) - 1)) << (32 - lo_bits)
        bit_pos += w
    out_u16 = torch.empty((num_tiles, n_u32 * 2), dtype=torch.int32, device=device)
    out_u16[:, 0::2] = (words & 0xFFFF).to(torch.int32)
    out_u16[:, 1::2] = ((words >> 16) & 0xFFFF).to(torch.int32)
    return out_u16.to(torch.int16)


def _torch_beam_pass(
    tiles_tc,
    cb_gpu,
    widths: np.ndarray,
    ends: np.ndarray,
    s_init,
    eff_beam: int,
    *,
    constrain_tail: bool,
):
    """One GPU-vectorized 256-step beam search pass over [T, 256] tiles."""
    import torch  # noqa: PLC0415

    device = tiles_tc.device
    t_count = tiles_tc.shape[0]
    total_bits = int(ends[-1])
    states = s_init.to(torch.int32).unsqueeze(1)  # [T, 1]
    costs = torch.zeros((t_count, 1), dtype=torch.float32, device=device)
    parent_idx = torch.empty((256, t_count, eff_beam), dtype=torch.int16, device=device)
    chosen_sym = torch.empty((256, t_count, eff_beam), dtype=torch.uint8, device=device)
    tile_ar = torch.arange(t_count, device=device).unsqueeze(1)
    cand_cache: dict[int, object] = {}

    for i in range(256):
        d = int(widths[i])
        rem = total_bits - int(ends[i])
        cur_b = states.shape[1]
        tgt = tiles_tc[:, i].view(t_count, 1, 1)

        if not constrain_tail or rem >= 16:
            n_cand = 1 << d
            cand_syms = cand_cache.get(d)
            if cand_syms is None:
                cand_syms = torch.arange(n_cand, dtype=torch.int32, device=device).view(1, 1, n_cand)
                cand_cache[d] = cand_syms
            next_s = ((states.unsqueeze(2) << d) | cand_syms) & 0xFFFF
            sym_flat = cand_syms.expand(t_count, cur_b, n_cand).reshape(t_count, cur_b * n_cand)
        else:
            constrained = min(d, 16 - rem)
            free = d - constrained
            n_cand = 1 << free
            fixed_lo = ((s_init.to(torch.int32) >> rem) & ((1 << constrained) - 1)).view(t_count, 1, 1)
            if free > 0:
                hi_vals = (torch.arange(n_cand, dtype=torch.int32, device=device) << constrained).view(1, 1, n_cand)
                cand_syms = hi_vals | fixed_lo
            else:
                cand_syms = fixed_lo
            next_s = ((states.unsqueeze(2) << d) | cand_syms) & 0xFFFF
            sym_flat = cand_syms.expand(t_count, cur_b, n_cand).reshape(t_count, cur_b * n_cand)

        err = cb_gpu[next_s] - tgt
        cand_costs = (costs.unsqueeze(2) + err * err).reshape(t_count, cur_b * n_cand)
        next_flat = next_s.reshape(t_count, cur_b * n_cand)

        total_c = cur_b * n_cand
        keep = min(eff_beam, total_c)
        if keep < total_c:
            costs, top = torch.topk(cand_costs, k=keep, dim=1, largest=False, sorted=False)
            states = next_flat.gather(1, top)
            parent_idx[i, :, :keep] = (top // n_cand).to(torch.int16)
            chosen_sym[i, :, :keep] = sym_flat.gather(1, top).to(torch.uint8)
        else:
            costs = cand_costs
            states = next_flat
            top = torch.arange(total_c, device=device).view(1, total_c).expand(t_count, total_c)
            parent_idx[i, :, :keep] = (top // n_cand).to(torch.int16)
            chosen_sym[i, :, :keep] = sym_flat.to(torch.uint8)

    ar_t = tile_ar.squeeze(1)
    best_slot = torch.argmin(costs, dim=1)
    end_states = states[ar_t, best_slot].to(torch.int32)
    mses = costs[ar_t, best_slot] / 256.0
    syms = torch.empty((t_count, 256), dtype=torch.int32, device=device)
    slot = best_slot
    for i in range(255, -1, -1):
        syms[:, i] = chosen_sym[i, ar_t, slot].to(torch.int32)
        slot = parent_idx[i, ar_t, slot].to(torch.int64)
    return syms, end_states, mses


def _torch_encode_tiles_beam(
    tiles_tc,
    cb_gpu,
    bits: float | int,
    *,
    beam_width: int = 8,
    chunk_tiles: int = 16384,
    return_per_tile_mse: bool = False,
):
    """Wrap-around tail-biting GPU beam search returning (syms[T, 256], mean_mse or per_tile_mse[T])."""
    import torch  # noqa: PLC0415

    device = tiles_tc.device
    t_total = tiles_tc.shape[0]
    widths = _bit_widths_for_k(bits)
    ends = np.cumsum(widths)
    _validate_beam_width(beam_width)
    max_w = int(np.max(widths))
    eff_beam = max(1, min(beam_width, 4 if max_w >= 7 else 8 if max_w >= 5 else beam_width))

    syms_all = torch.empty((t_total, 256), dtype=torch.int32, device=device)
    mses_all = torch.empty((t_total,), dtype=torch.float32, device=device) if return_per_tile_mse else None
    mse_sum = 0.0
    cand_cache: dict[int, object] = {}

    for start in range(0, t_total, chunk_tiles):
        end = min(start + chunk_tiles, t_total)
        chunk = tiles_tc[start:end]
        tc = chunk.shape[0]
        # 16-step warm-up (240..255) to obtain optimal circular start state.
        w_states = torch.zeros((tc, 1), dtype=torch.int32, device=device)
        w_costs = torch.zeros((tc, 1), dtype=torch.float32, device=device)
        for i in range(240, 256):
            d = int(widths[i])
            n_cand = 1 << d
            cand_syms = cand_cache.get(d)
            if cand_syms is None:
                cand_syms = torch.arange(n_cand, dtype=torch.int32, device=device).view(1, 1, n_cand)
                cand_cache[d] = cand_syms
            next_s = ((w_states.unsqueeze(2) << d) | cand_syms) & 0xFFFF
            err = cb_gpu[next_s] - chunk[:, i].view(tc, 1, 1)
            cand_costs = (w_costs.unsqueeze(2) + err * err).reshape(tc, w_states.shape[1] * n_cand)
            next_flat = next_s.reshape(tc, w_states.shape[1] * n_cand)
            keep = min(eff_beam, cand_costs.shape[1])
            if keep < cand_costs.shape[1]:
                w_costs, top = torch.topk(cand_costs, k=keep, dim=1, largest=False, sorted=False)
                w_states = next_flat.gather(1, top)
            else:
                w_costs = cand_costs
                w_states = next_flat
        ar_c = torch.arange(tc, device=device)
        s_init = w_states[ar_c, torch.argmin(w_costs, dim=1)]

        syms, end_s, mses = _torch_beam_pass(chunk, cb_gpu, widths, ends, s_init, eff_beam, constrain_tail=False)
        unconv = torch.nonzero(end_s != s_init, as_tuple=False).squeeze(1)
        if unconv.numel() > 0:
            s_next = end_s[unconv]
            syms2, end_s2, mses2 = _torch_beam_pass(
                chunk[unconv], cb_gpu, widths, ends, s_next, eff_beam, constrain_tail=False
            )
            syms[unconv] = syms2
            mses[unconv] = mses2
            still_mask = end_s2 != s_next
            if bool(still_mask.any().item()):
                still = unconv[still_mask]
                syms3, _, mses3 = _torch_beam_pass(
                    chunk[still], cb_gpu, widths, ends, end_s2[still_mask], eff_beam, constrain_tail=True
                )
                syms[still] = syms3
                mses[still] = mses3
        syms_all[start:end] = syms
        if mses_all is not None:
            mses_all[start:end] = mses
        mse_sum += float(mses.sum().item())
    return syms_all, (mses_all if mses_all is not None else mse_sum / max(t_total, 1))


def _quantize_group_torch(
    weights_io: list[np.ndarray],
    *,
    bits: float | int,
    seeds: list[int],
    device_str: str = "cuda:0",
    beam_width: int = 8,
    batch_size: int = 32,
) -> list[dict[str, np.ndarray]]:
    """Quantize a list of [I, O] float32 matrices to EXL3 mul1 using pure PyTorch GPU ops."""
    import torch  # noqa: PLC0415

    device = torch.device(device_str)
    cb_np, _, _ = _mul1_codebook_tables()
    cb_gpu = torch.from_numpy(cb_np).to(device=device, dtype=torch.float32)
    h_gpu = torch.from_numpy(_had128()).to(device=device, dtype=torch.float32)
    perm_gpu = torch.from_numpy(_tensor_core_perm()).to(device=device, dtype=torch.long)

    # Larger tile chunks keep gfx1151 saturated while keeping peak scratch under 1.5 GiB.
    max_w = int(np.max(_bit_widths_for_k(bits)))
    chunk_tiles = 16384 if max_w >= 7 else 32768 if max_w >= 5 else 65536
    search_beam = min(beam_width, 4)
    coarse_scales = (0.72, 0.86, 1.0, 1.14, 1.28)
    fine_deltas = (-0.06, -0.03, 0.03, 0.06)

    results: list[dict[str, np.ndarray]] = []
    with torch.no_grad():
        for g_start in range(0, len(weights_io), max(1, batch_size)):
            sub_w = weights_io[g_start : g_start + max(1, batch_size)]
            sub_s = seeds[g_start : g_start + max(1, batch_size)]
            raw_tiles_list = []
            sample_list = []
            su_list = []
            meta_list = []

            for w_np, s in zip(sub_w, sub_s):
                in_dim, out_dim = w_np.shape
                w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(device)
                gen = torch.Generator(device=device)
                gen.manual_seed(int(s))
                su_sign = torch.where(torch.rand(in_dim, generator=gen, device=device) < 0.5, -1.0, 1.0)
                sv_sign = torch.where(torch.rand(out_dim, generator=gen, device=device) < 0.5, -1.0, 1.0)

                out_rms = torch.sqrt(torch.mean(w * w, dim=0))
                mean_out = float(out_rms.mean().item())
                out_scales = (out_rms / mean_out) if mean_out > 1e-30 else torch.zeros_like(out_rms)
                zero_out = out_scales.abs() < 1e-30
                safe_out = torch.where(zero_out, torch.full_like(out_scales, 0.1), out_scales)
                sv = sv_sign * safe_out
                w = w / sv.unsqueeze(0)
                sv = torch.where(zero_out, torch.zeros_like(sv), sv)

                w = (w.reshape(in_dim, out_dim // HAD_SIZE, HAD_SIZE) @ h_gpu).reshape(in_dim, out_dim)

                in_rms = torch.sqrt(torch.mean(w * w, dim=1))
                zero_in = in_rms.abs() < 1e-30
                safe_in = torch.where(zero_in, torch.full_like(in_rms, 0.1), in_rms)
                su = su_sign * (safe_in / float(CODEBOOK_SCALE))
                w = w / su.unsqueeze(1)
                su = torch.where(zero_in, torch.zeros_like(su), su)

                w = (h_gpu @ w.reshape(in_dim // HAD_SIZE, HAD_SIZE, out_dim)).reshape(in_dim, out_dim)

                ti, to = in_dim // 16, out_dim // 16
                tiles_tc = w.reshape(ti, 16, to, 16).permute(0, 2, 1, 3).reshape(ti * to, 256)[:, perm_gpu].contiguous()
                sample_n = min(tiles_tc.shape[0], 32)
                sample_idx = torch.linspace(0, tiles_tc.shape[0] - 1, sample_n, device=device).long()
                raw_tiles_list.append(tiles_tc)
                sample_list.append(tiles_tc[sample_idx])
                su_list.append(su)
                meta_list.append((ti, to, sv.to(torch.float16).cpu().numpy()))

            # Batched global scale search: 2 GPU calls for the entire batch of matrices instead of 9*B calls!
            n_sub = len(sub_w)
            s_n = sample_list[0].shape[0]
            samples_stack = torch.stack(sample_list, dim=0)  # [B, s_n, 256]
            c_scales_t = torch.tensor(coarse_scales, dtype=torch.float32, device=device)  # [C]
            coarse_in = (samples_stack.unsqueeze(1) * c_scales_t.view(1, -1, 1, 1)).reshape(-1, 256)
            _, coarse_mses = _torch_encode_tiles_beam(
                coarse_in, cb_gpu, bits, beam_width=search_beam, chunk_tiles=chunk_tiles, return_per_tile_mse=True
            )
            coarse_loss = coarse_mses.view(n_sub, len(coarse_scales), s_n).mean(dim=2) / (c_scales_t.view(1, -1) ** 2)
            best_c_idx = torch.argmin(coarse_loss, dim=1)
            best_scales = c_scales_t[best_c_idx]  # [B]
            best_losses = coarse_loss[torch.arange(n_sub, device=device), best_c_idx]

            f_deltas_t = torch.tensor(fine_deltas, dtype=torch.float32, device=device)  # [F]
            cand_f = torch.clamp(best_scales.unsqueeze(1) + f_deltas_t.view(1, -1), min=0.2)  # [B, F]
            fine_in = (samples_stack.unsqueeze(1) * cand_f.view(n_sub, -1, 1, 1)).reshape(-1, 256)
            _, fine_mses = _torch_encode_tiles_beam(
                fine_in, cb_gpu, bits, beam_width=search_beam, chunk_tiles=chunk_tiles, return_per_tile_mse=True
            )
            fine_loss = fine_mses.view(n_sub, len(fine_deltas), s_n).mean(dim=2) / (cand_f ** 2)
            best_f_loss, best_f_idx = torch.min(fine_loss, dim=1)
            use_fine = best_f_loss < best_losses
            final_scales = torch.where(use_fine, cand_f[torch.arange(n_sub, device=device), best_f_idx], best_scales)
            final_scales_cpu = final_scales.cpu().tolist()

            reg_tiles_list = []
            final_meta = []
            for m_i in range(n_sub):
                sc = float(final_scales_cpu[m_i])
                reg_tiles_list.append(raw_tiles_list[m_i] * sc)
                ti, to, svh_np = meta_list[m_i]
                suh_np = (su_list[m_i] / sc).to(torch.float16).cpu().numpy()
                if not np.all(np.isfinite(suh_np)) or not np.all(np.isfinite(svh_np)):
                    raise QuantizeError("Non-finite suh/svh scale value after FP16 cast (weight magnitude overflows FP16).")
                final_meta.append((ti, to, suh_np, svh_np))

            # Encode in large batches of tiles across matrices so GPU stays saturated.
            m_idx = 0
            while m_idx < n_sub:
                batch_tiles = []
                batch_counts = []
                acc = 0
                while m_idx < n_sub and (acc == 0 or acc + reg_tiles_list[m_idx].shape[0] <= chunk_tiles):
                    t_mat = reg_tiles_list[m_idx]
                    batch_tiles.append(t_mat)
                    batch_counts.append((m_idx, t_mat.shape[0]))
                    acc += t_mat.shape[0]
                    m_idx += 1
                cat_tiles = batch_tiles[0] if len(batch_tiles) == 1 else torch.cat(batch_tiles, dim=0)
                syms_cat, _ = _torch_encode_tiles_beam(
                    cat_tiles, cb_gpu, bits, beam_width=beam_width, chunk_tiles=chunk_tiles
                )
                packed_cat = _torch_pack_tile_symbols(syms_cat, bits).cpu().numpy()
                offset = 0
                for orig_i, count in batch_counts:
                    ti, to, suh_np, svh_np = final_meta[orig_i]
                    trellis_np = packed_cat[offset : offset + count].reshape(ti, to, int(16 * float(bits)))
                    offset += count
                    results.append(
                        {
                            "trellis": trellis_np.astype(np.int16, copy=False),
                            "suh": suh_np.astype(np.float16, copy=False),
                            "svh": svh_np.astype(np.float16, copy=False),
                            "mul1": np.array(MUL1_MARKER_I32, dtype=np.int32),
                        }
                    )
    return results


# ---- ExLlamaV3 GPU backend ----


def _exllamav3_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        from exllamav3.modules.quant.exl3_lib import quantize as exl3_q  # noqa: PLC0415
    except ImportError:
        return False
    ext = getattr(exl3_q, "ext", None)
    return bool(
        torch.cuda.is_available()
        and hasattr(exl3_q, "quantize_exl3")
        and ext is not None
        and hasattr(ext, "quantize_tiles")
        and hasattr(ext, "quantize_tiles_scratch")
        and hasattr(ext, "pack_trellis")
    )


def _quantize_group_exllamav3(
    weights_io: list[np.ndarray],
    *,
    bits: float | int,
    seeds: list[int],
    device_str: str = "cuda:0",
    batch_size: int = 32,
) -> list[dict[str, np.ndarray]]:
    """Quantize a list of same-shape [I, O] float32 matrices via ExLlamaV3 GPU LDLQ/Viterbi."""
    if not isinstance(bits, int):
        raise QuantizeError(
            f"ExLlamaV3 GPU backend requires integer K (got K={bits}); "
            "use an integer K, --backend torch, or --backend cpu."
        )
    import torch  # noqa: PLC0415
    from exllamav3.modules.quant.exl3_lib import quantize as exl3_q  # noqa: PLC0415

    quantize_exl3 = exl3_q.quantize_exl3
    quantize_exl3_batch = getattr(exl3_q, "quantize_exl3_batch", None)

    device = torch.device(device_str)
    results: list[dict[str, np.ndarray]] = []
    in_dim = weights_io[0].shape[0]

    # Identity Hessian H = I enables ExLlamaV3's batched GPU scale search and batched Viterbi trellis encoding.
    def make_h_data() -> dict[str, object]:
        return {
            "H": torch.eye(in_dim, dtype=torch.float32, device=device),
            "count": 1,
            "finalized": False,
            "first_key": "mtp",
        }

    def _pack_result(out_t: dict[str, object]) -> dict[str, np.ndarray]:
        suh_np = out_t["suh"].detach().cpu().numpy().astype(np.float16, copy=False)
        svh_np = out_t["svh"].detach().cpu().numpy().astype(np.float16, copy=False)
        if not np.all(np.isfinite(suh_np)) or not np.all(np.isfinite(svh_np)):
            raise QuantizeError("Non-finite suh/svh scale value after FP16 cast (weight magnitude overflows FP16).")
        return {
            "trellis": out_t["trellis"].detach().cpu().numpy().astype(np.int16, copy=False),
            "suh": suh_np,
            "svh": svh_np,
            "mul1": np.array(MUL1_MARKER_I32, dtype=np.int32),
        }

    if len(weights_io) == 1 or quantize_exl3_batch is None:
        for w_np, s in zip(weights_io, seeds):
            w_t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
            qa = {
                "K": bits,
                "seed": int(s),
                "sigma_reg": 0.025,
                "apply_out_scales": True,
                "mul1": True,
                "devices": [device_str],
            }
            _, _, out_t = quantize_exl3(w_t, make_h_data(), qa, return_weight_q=False)
            results.append(_pack_result(out_t))
        return results

    h_shared = make_h_data()
    for start in range(0, len(weights_io), batch_size):
        chunk_w = [torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)) for w in weights_io[start : start + batch_size]]
        chunk_s = seeds[start : start + batch_size]
        qa_list = [
            {
                "K": bits,
                "seed": int(s),
                "sigma_reg": 0.025,
                "apply_out_scales": True,
                "mul1": True,
                "devices": [device_str],
            }
            for s in chunk_s
        ]
        batch_out = quantize_exl3_batch(chunk_w, [h_shared] * len(chunk_w), qa_list, verbose=False)
        for _, out_t in batch_out:
            results.append(_pack_result(out_t))
    return results


# ---- Tensor specs, schema validation, atomic write, and post-write verification ----


def _preserved_tensor_specs(geom: MtpGeometry) -> list[tuple[str, list[int]]]:
    mp = "mtp.layers.0."
    specs: list[tuple[str, list[int]]] = [
        ("mtp.pre_fc_norm_embedding.weight", [geom.hidden]),
        ("mtp.pre_fc_norm_hidden.weight", [geom.wide]),
        (f"{mp}attn_hyper_connection.hc_norm.weight", [geom.wide]),
        (f"{mp}attn_hyper_connection.input_mix_weight_down.weight", [geom.rank, geom.wide]),
        (f"{mp}attn_hyper_connection.input_mix_weight_up.weight", [geom.wide, geom.rank]),
        (f"{mp}attn_hyper_connection.block_inject_weight.weight", [geom.streams, geom.wide]),
        (f"{mp}mlp_hyper_connection.hc_norm.weight", [geom.wide]),
        (f"{mp}mlp_hyper_connection.input_mix_weight_down.weight", [geom.rank, geom.wide]),
        (f"{mp}mlp_hyper_connection.input_mix_weight_up.weight", [geom.wide, geom.rank]),
        (f"{mp}mlp_hyper_connection.block_inject_weight.weight", [geom.streams, geom.wide]),
        (f"{mp}self_attn.q_norm.weight", [geom.head_dim]),
        (f"{mp}self_attn.k_norm.weight", [geom.head_dim]),
        (f"{mp}self_attn.indexer.q_layernorm.weight", [geom.idx_dim]),
        (f"{mp}self_attn.indexer.k_layernorm.weight", [geom.idx_dim]),
        (f"{mp}mlp.gate.weight", [geom.experts, geom.hidden]),
        (f"{mp}mlp.shared_expert_gate.weight", [1, geom.hidden]),
        ("mtp.hyper_connection_mixer.hc_norm.weight", [geom.wide]),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [geom.rank, geom.wide]),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [geom.wide, geom.rank]),
    ]
    return specs


def _linear_specs(
    geom: MtpGeometry,
    *,
    routed_k: float | int,
    shared_k: int,
    dense_k: int,
    fc_embedding: str | int,
    fc_hidden: str | int,
) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int, float | int, str]]]:
    """Return (bf16_kept_linears, quantized_linears) where each entry holds (prefix, I, O, [K, group])."""
    bf16_kept: list[tuple[str, int, int]] = []
    quantized: list[tuple[str, int, int, float | int, str]] = []

    if fc_embedding == "bf16":
        bf16_kept.append(("mtp.fc_embedding", geom.hidden, geom.hidden))
    else:
        quantized.append(("mtp.fc_embedding", geom.hidden, geom.hidden, fc_embedding, "fc"))
    if fc_hidden == "bf16":
        bf16_kept.append(("mtp.fc_hidden", geom.hidden, geom.hidden))
    else:
        quantized.append(("mtp.fc_hidden", geom.hidden, geom.hidden, fc_hidden, "fc"))

    a = "mtp.layers.0.self_attn."
    quantized.extend(
        [
            (f"{a}q_proj", geom.hidden, geom.qsa_q_width, dense_k, "dense"),
            (f"{a}k_proj", geom.hidden, geom.qsa_kv_width, dense_k, "dense"),
            (f"{a}v_proj", geom.hidden, geom.qsa_kv_width, dense_k, "dense"),
            (f"{a}indexer.index_qk_proj", geom.hidden, geom.qsa_idx_width, dense_k, "dense"),
            (f"{a}o_proj", geom.qsa_out_width, geom.hidden, dense_k, "dense"),
        ]
    )

    m = "mtp.layers.0.mlp."
    quantized.extend(
        [
            (f"{m}shared_expert.gate_proj", geom.hidden, geom.moe_inter, shared_k, "shared_gu"),
            (f"{m}shared_expert.up_proj", geom.hidden, geom.moe_inter, shared_k, "shared_gu"),
            (f"{m}shared_expert.down_proj", geom.moe_inter, geom.hidden, shared_k, "shared_down"),
        ]
    )
    for e in range(geom.experts):
        ep = f"{m}experts.{e}."
        quantized.append((f"{ep}gate_proj", geom.hidden, geom.moe_inter, routed_k, "routed_gu"))
        quantized.append((f"{ep}up_proj", geom.hidden, geom.moe_inter, routed_k, "routed_gu"))
        quantized.append((f"{ep}down_proj", geom.moe_inter, geom.hidden, routed_k, "routed_down"))
    return bf16_kept, quantized


def _read_linear_weight_io(reader: SafetensorsReader, prefix: str, in_dim: int, out_dim: int) -> np.ndarray:
    """Read BF16/F16/F32 or 128x128 block-scaled FP8 linear [O, I] and return float32 [I, O]."""
    w_name = f"{prefix}.weight"
    dtype, shape, _ = reader.info(w_name)
    if shape != [out_dim, in_dim]:
        raise QuantizeError(f"{w_name} has shape {shape}, expected {[out_dim, in_dim]}.")
    if dtype == "F8_E4M3":
        sc_name = f"{prefix}.weight_scale_inv"
        sc_dtype, _, _ = reader.info(sc_name)
        if sc_dtype not in ("F32", "BF16", "F16"):
            raise QuantizeError(f"{sc_name} has unsupported dtype {sc_dtype!r}.")
        codes = reader.read_numpy(w_name)
        scales = reader.read_numpy(sc_name).astype(np.float32, copy=False)
        w_oi = dequant_fp8_block128(codes, scales)
    elif dtype in ("BF16", "F16", "F32"):
        w_oi = reader.read_numpy(w_name).astype(np.float32, copy=False)
    else:
        raise QuantizeError(f"{w_name} has unsupported dtype {dtype!r} for quantization.")
    if not np.all(np.isfinite(w_oi)):
        raise QuantizeError(f"{w_name} contains non-finite values.")
    return np.ascontiguousarray(w_oi.T, dtype=np.float32)


def _validate_source_tensors(
    reader: SafetensorsReader,
    geom: MtpGeometry,
    bf16_kept: list[tuple[str, int, int]],
    quantized: list[tuple[str, int, int, float | int, str]],
) -> None:
    if reader.has("mtp.layers.0.self_attn.q_proj.trellis"):
        raise QuantizeError("Source already contains EXL3 trellis tensors; expected an unquantized BF16/FP8 MTP input.")
    for name, expected_shape in _preserved_tensor_specs(geom):
        dtype, shape, _ = reader.info(name)
        if dtype not in ("BF16", "F16"):
            raise QuantizeError(f"Preserved tensor {name!r} has dtype {dtype!r}, expected BF16 or F16.")
        if shape != expected_shape:
            raise QuantizeError(f"Preserved tensor {name!r} has shape {shape}, expected {expected_shape}.")
    for prefix, in_dim, out_dim in bf16_kept:
        w_name = f"{prefix}.weight"
        dtype, shape, _ = reader.info(w_name)
        if dtype != "BF16":
            raise QuantizeError(f"BF16-kept linear {w_name!r} has dtype {dtype!r}, expected BF16.")
        if shape != [out_dim, in_dim]:
            raise QuantizeError(f"BF16-kept linear {w_name!r} has shape {shape}, expected {[out_dim, in_dim]}.")
    for prefix, in_dim, out_dim, _, _ in quantized:
        w_name = f"{prefix}.weight"
        dtype, shape, _ = reader.info(w_name)
        if shape != [out_dim, in_dim]:
            raise QuantizeError(f"Linear {w_name!r} has shape {shape}, expected {[out_dim, in_dim]}.")
        if dtype == "F8_E4M3":
            sc_name = f"{prefix}.weight_scale_inv"
            sc_dtype, sc_shape, _ = reader.info(sc_name)
            if sc_dtype not in ("F32", "BF16", "F16"):
                raise QuantizeError(f"{sc_name!r} has unsupported dtype {sc_dtype!r}.")
            exp_sc = [(out_dim + 127) // 128, (in_dim + 127) // 128]
            if sc_shape != exp_sc:
                raise QuantizeError(f"{sc_name!r} has shape {sc_shape}, expected {exp_sc}.")
        elif dtype not in ("BF16", "F16", "F32"):
            raise QuantizeError(f"Linear {w_name!r} has unsupported dtype {dtype!r}.")


def write_safetensors_atomic(
    out_path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a safetensors file atomically via a unique temporary sibling file and os.replace."""
    if out_path.is_dir():
        raise QuantizeError(f"Output path is a directory, not a file: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    names = sorted(tensors.keys())
    offset = 0
    for name in names:
        dtype, shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for name in names:
                f.write(tensors[name][2])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return 8 + len(hdr_bytes) + offset


def _verify_output_file(
    out_path: Path,
    *,
    geom: MtpGeometry,
    bf16_kept: list[tuple[str, int, int]],
    quantized: list[tuple[str, int, int, float | int, str]],
    expected_norm_sha256: str,
) -> None:
    """Read back the written safetensors file and fail closed on any schema or fingerprint drift."""
    reader = SafetensorsReader.from_file(out_path)
    norm_sha = hashlib.sha256(reader.read_raw(MTP_NORM_TENSOR_NAME)).hexdigest()
    if norm_sha != expected_norm_sha256:
        raise QuantizeError(f"Output {MTP_NORM_TENSOR_NAME} SHA-256 drift: {norm_sha} != {expected_norm_sha256}.")
    for name, expected_shape in _preserved_tensor_specs(geom):
        dtype, shape, _ = reader.info(name)
        if dtype not in ("BF16", "F16") or shape != expected_shape:
            raise QuantizeError(f"Output verification failed for preserved tensor {name!r}.")
    for prefix, in_dim, out_dim in bf16_kept:
        dtype, shape, _ = reader.info(f"{prefix}.weight")
        if dtype != "BF16" or shape != [out_dim, in_dim]:
            raise QuantizeError(f"Output verification failed for BF16 linear {prefix!r}.")
    for prefix, in_dim, out_dim, k, _ in quantized:
        if reader.has(f"{prefix}.weight") or reader.has(f"{prefix}.weight_scale_inv") or reader.has(f"{prefix}.mcg"):
            raise QuantizeError(f"Output contains disallowed legacy/FP8/mcg tensor for {prefix!r}.")
        t_dtype, t_shape, _ = reader.info(f"{prefix}.trellis")
        su_dtype, su_shape, _ = reader.info(f"{prefix}.suh")
        sv_dtype, sv_shape, _ = reader.info(f"{prefix}.svh")
        m_dtype, m_shape, _ = reader.info(f"{prefix}.mul1")
        if t_dtype != "I16" or t_shape != [in_dim // 16, out_dim // 16, int(16 * float(k))]:
            raise QuantizeError(f"Output trellis shape/dtype mismatch for {prefix!r}: {t_dtype} {t_shape}.")
        if su_dtype != "F16" or su_shape != [in_dim] or sv_dtype != "F16" or sv_shape != [out_dim]:
            raise QuantizeError(f"Output suh/svh shape/dtype mismatch for {prefix!r}.")
        suh_vals = reader.read_numpy(f"{prefix}.suh")
        svh_vals = reader.read_numpy(f"{prefix}.svh")
        if not np.all(np.isfinite(suh_vals)) or not np.all(np.isfinite(svh_vals)):
            raise QuantizeError(f"Output suh/svh contains non-finite values for {prefix!r}.")
        if m_dtype != "I32" or m_shape != []:
            raise QuantizeError(f"Output mul1 shape/dtype mismatch for {prefix!r}.")
        marker = struct.unpack("<I", reader.read_raw(f"{prefix}.mul1"))[0]
        if marker != MUL1_MARKER:
            raise QuantizeError(f"Output mul1 marker mismatch for {prefix!r}: {marker:#010x}.")


def quantize_mtp_sidecar(
    *,
    source: Path,
    output: Path,
    routed_k: float | int = 4,
    shared_k: int = 6,
    dense_k: int = 6,
    fc_embedding: str | int = "bf16",
    fc_hidden: str | int = "bf16",
    backend: str = "auto",
    device: str = "cuda:0",
    revision: str = "auto",
    verify_sha256: bool = True,
    seed: int = 0,
    batch_size: int = 32,
    dry_run: bool = False,
    verbose: bool = False,
    geometry: MtpGeometry = QWEN4_GEOMETRY,
    cpu_beam_width: int = 8,
) -> dict[str, object]:
    """Validate, quantize, and verify a Qwen4 MTP sidecar into EXL3 format."""
    _validate_beam_width(cpu_beam_width)
    if not dry_run and output.is_dir():
        raise QuantizeError(f"Output path is a directory, not a file: {output}")
    rk, sk, dk, fe, fh = validate_quant_plan(
        routed_k=routed_k,
        shared_k=shared_k,
        dense_k=dense_k,
        fc_embedding=fc_embedding,
        fc_hidden=fc_hidden,
    )
    resolved_backend = _resolve_backend(backend, rk)

    reader = SafetensorsReader.from_checkpoint_dir(source) if source.is_dir() else SafetensorsReader.from_file(source)
    bf16_kept, quantized = _linear_specs(
        geometry,
        routed_k=rk,
        shared_k=sk,
        dense_k=dk,
        fc_embedding=fe,
        fc_hidden=fh,
    )
    _validate_source_tensors(reader, geometry, bf16_kept, quantized)

    norm_raw = reader.read_raw(MTP_NORM_TENSOR_NAME)
    norm_sha = hashlib.sha256(norm_raw).hexdigest()
    fc_hidden_sha = hashlib.sha256(reader.read_raw("mtp.fc_hidden.weight")).hexdigest()
    detected_rev = NORM_SHA_TO_REVISION.get(norm_sha, "unknown")

    if verify_sha256:
        if revision == "auto":
            if detected_rev not in REVISION_PINS:
                raise QuantizeError(
                    f"Unrecognized {MTP_NORM_TENSOR_NAME} SHA-256 {norm_sha} "
                    "(matches neither pre-1207 nor 1207). Pass --no-verify-sha256 for custom weights."
                )
            resolved_rev = detected_rev
        else:
            if revision not in REVISION_PINS:
                raise QuantizeError(f"Unsupported --revision {revision!r}; expected auto, 1207, or pre-1207.")
            resolved_rev = revision
            expected_norm = REVISION_PINS[resolved_rev]["norm_sha256"]
            if norm_sha != expected_norm:
                raise QuantizeError(
                    f"{MTP_NORM_TENSOR_NAME} SHA-256 mismatch for revision {resolved_rev}: "
                    f"expected {expected_norm}, got {norm_sha}."
                )
        expected_fh = REVISION_PINS[resolved_rev]["fc_hidden_sha256"]
        if fc_hidden_sha != expected_fh:
            raise QuantizeError(
                f"mtp.fc_hidden.weight SHA-256 mismatch for revision {resolved_rev}: "
                f"expected {expected_fh}, got {fc_hidden_sha}."
            )
    else:
        resolved_rev = detected_rev if revision == "auto" else revision

    # Estimate output payload size before quantizing.
    est_bytes = 0
    for name, _ in _preserved_tensor_specs(geometry):
        _, _, nbytes = reader.info(name)
        est_bytes += nbytes
    for prefix, _, _ in bf16_kept:
        _, _, nbytes = reader.info(f"{prefix}.weight")
        est_bytes += nbytes
    for _, in_dim, out_dim, k, _ in quantized:
        trellis_bytes = (in_dim // 16) * (out_dim // 16) * int(16 * float(k)) * 2
        est_bytes += trellis_bytes + in_dim * 2 + out_dim * 2 + 4

    input_bytes = reader.total_bytes()
    plan_summary: dict[str, object] = {
        "revision": resolved_rev,
        "backend": resolved_backend,
        "routed_k": rk,
        "shared_k": sk,
        "dense_k": dk,
        "fc_embedding": fe,
        "fc_hidden": fh,
        "input_bytes": input_bytes,
        "estimated_output_bytes": est_bytes,
        "preserved_tensors": len(_preserved_tensor_specs(geometry)) + len(bf16_kept),
        "quantized_linears": len(quantized),
        "norm_sha256": norm_sha,
        "fc_hidden_sha256": fc_hidden_sha,
        "mtp_max_rows_32_eligible": (fe == "bf16" and fh == "bf16"),
    }
    if dry_run:
        return plan_summary

    t0 = time.monotonic()
    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for name, _ in _preserved_tensor_specs(geometry):
        dtype, shape, _ = reader.info(name)
        out_tensors[name] = (dtype, shape, reader.read_raw(name))
    for prefix, _, _ in bf16_kept:
        w_name = f"{prefix}.weight"
        dtype, shape, _ = reader.info(w_name)
        out_tensors[w_name] = (dtype, shape, reader.read_raw(w_name))

    # Group same-shape, same-K linears so ExLlamaV3 can batch routed experts on GPU.
    groups: dict[tuple[str, int, int, float | int], list[tuple[int, str, int, int, float | int]]] = {}
    for idx, (prefix, in_dim, out_dim, k, group_tag) in enumerate(quantized):
        groups.setdefault((group_tag, in_dim, out_dim, k), []).append((idx, prefix, in_dim, out_dim, k))

    done = 0
    total_q = len(quantized)
    for (group_tag, in_dim, out_dim, k), items in groups.items():
        if verbose:
            print(
                f"Quantizing group {group_tag} ({len(items)} x [{in_dim}, {out_dim}] @ K{_format_k_value(k)}) "
                f"via {resolved_backend}...",
                file=sys.stderr,
            )
        w_list = [_read_linear_weight_io(reader, prefix, in_dim, out_dim) for _, prefix, _, _, _ in items]
        seeds = [seed + idx * 1009 for idx, _, _, _, _ in items]
        try:
            if resolved_backend == "exllamav3":
                encoded_list = _quantize_group_exllamav3(
                    w_list, bits=k, seeds=seeds, device_str=device, batch_size=batch_size
                )
            elif resolved_backend == "torch":
                encoded_list = _quantize_group_torch(
                    w_list, bits=k, seeds=seeds, device_str=device, beam_width=cpu_beam_width, batch_size=batch_size
                )
            else:
                encoded_list = [
                    quantize_matrix_cpu(w, bits=k, seed=s, beam_width=cpu_beam_width) for w, s in zip(w_list, seeds)
                ]
        except RuntimeError as exc:
            raise QuantizeError(f"{resolved_backend} backend failed on group {group_tag}: {exc}") from None
        for (_, prefix, _, _, _), enc in zip(items, encoded_list):
            trellis = np.ascontiguousarray(enc["trellis"], dtype="<i2")
            suh = np.ascontiguousarray(enc["suh"], dtype="<f2")
            svh = np.ascontiguousarray(enc["svh"], dtype="<f2")
            if not np.all(np.isfinite(suh)) or not np.all(np.isfinite(svh)):
                raise QuantizeError(f"Non-finite suh/svh scale value produced for {prefix!r}.")
            mul1 = np.array(MUL1_MARKER_I32, dtype="<i4")
            out_tensors[f"{prefix}.trellis"] = ("I16", list(trellis.shape), trellis.tobytes())
            out_tensors[f"{prefix}.suh"] = ("F16", list(suh.shape), suh.tobytes())
            out_tensors[f"{prefix}.svh"] = ("F16", list(svh.shape), svh.tobytes())
            out_tensors[f"{prefix}.mul1"] = ("I32", [], mul1.tobytes())
        done += len(items)
        if verbose:
            print(f"  completed {done}/{total_q} linears ({time.monotonic() - t0:.1f}s)", file=sys.stderr)

    metadata = {
        "crucible_mtp_format": "exl3",
        "crucible_mtp_revision": str(resolved_rev),
        "crucible_mtp_routed_k": _format_k_value(rk),
        "crucible_mtp_shared_k": str(sk),
        "crucible_mtp_dense_k": str(dk),
        "crucible_mtp_fc_embedding": str(fe),
        "crucible_mtp_fc_hidden": str(fh),
        "crucible_mtp_backend": resolved_backend,
        "crucible_mtp_source_norm_sha256": norm_sha,
        "crucible_mtp_source_fc_hidden_sha256": fc_hidden_sha,
    }
    output_bytes = write_safetensors_atomic(output, out_tensors, metadata=metadata)
    _verify_output_file(
        output,
        geom=geometry,
        bf16_kept=bf16_kept,
        quantized=quantized,
        expected_norm_sha256=norm_sha,
    )
    elapsed_s = time.monotonic() - t0
    plan_summary["output_bytes"] = output_bytes
    plan_summary["elapsed_s"] = elapsed_s
    return plan_summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=None,
        help="Input BF16/FP8 mtp4.safetensors file or local HF Qwen4-35B-A3B checkpoint directory",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination path for the quantized EXL3 mtp4.safetensors sidecar",
    )
    ap.add_argument(
        "--from-hf",
        choices=("1207", "pre-1207"),
        default=None,
        help="Fetch pinned official mtp.* byte ranges from Hugging Face instead of reading a local source",
    )
    ap.add_argument(
        "--save-raw-mtp",
        type=Path,
        default=None,
        help="Optional path to keep the fetched BF16/FP8 mtp4.safetensors when using --from-hf",
    )
    ap.add_argument(
        "--routed-k",
        default="4",
        help="EXL3 bit width for the 256 routed MoE experts (default: 4; Crucible supports 2, 2.5, 3, 3.5, 4, 5, 6)",
    )
    ap.add_argument(
        "--shared-k",
        type=int,
        default=6,
        help="EXL3 bit width for the shared MoE expert (default: 6; must pair with --routed-k)",
    )
    ap.add_argument(
        "--dense-k",
        type=int,
        default=6,
        help="EXL3 bit width for MTP self-attention projections (default: 6; integer 2..8)",
    )
    ap.add_argument(
        "--fc-embedding",
        default="bf16",
        help="Format for mtp.fc_embedding: 'bf16' (default, keeps MtpMaxRows=32) or EXL3 K in 2..8",
    )
    ap.add_argument(
        "--fc-hidden",
        default="bf16",
        help="Format for mtp.fc_hidden: 'bf16' (default, lossless near-identity & MtpMaxRows=32) or EXL3 K in 2..8",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "exllamav3", "torch", "cpu"),
        default="auto",
        help="Quantization backend (default: auto -> exllamav3, then PyTorch GPU, else NumPy CPU)",
    )
    ap.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch GPU device for --backend exllamav3|torch (default: cuda:0)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Routed expert batch size for --backend exllamav3 (default: 32)",
    )
    ap.add_argument(
        "--revision",
        choices=("auto", "1207", "pre-1207"),
        default="auto",
        help="Expected MTP revision for SHA-256 verification (default: auto-detect from norm tensor)",
    )
    ap.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Skip pinned SHA-256 verification of source norm and fc_hidden tensors (custom weights only)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic base seed for Hadamard sign vectors (default: 0)",
    )
    ap.add_argument(
        "--cpu-beam-width",
        type=int,
        default=8,
        help="Beam width for pure-NumPy CPU trellis encoder (default: 8)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the quantization plan and size estimate without writing output",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it already exists",
    )
    ap.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages on stderr",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.from_hf is None and args.source is None:
        print("error: provide a source path or --from-hf 1207|pre-1207", file=sys.stderr)
        return 2
    if args.from_hf is not None and args.source is not None:
        print("error: source path and --from-hf are mutually exclusive", file=sys.stderr)
        return 2
    if not args.dry_run and args.output.is_dir():
        print(f"error: output path is a directory, not a file: {args.output}", file=sys.stderr)
        return 1
    if not args.dry_run and args.output.exists() and not args.force:
        print(f"error: output already exists: {args.output} (pass --force to overwrite)", file=sys.stderr)
        return 1
    if args.batch_size < 1:
        print("error: --batch-size must be >= 1", file=sys.stderr)
        return 2
    if not (1 <= args.cpu_beam_width <= MAX_BEAM_WIDTH):
        print(f"error: --cpu-beam-width must be in 1..{MAX_BEAM_WIDTH}", file=sys.stderr)
        return 2

    temp_raw: Path | None = None
    try:
        # Validate quantization plan and backend before spending network bandwidth on --from-hf.
        rk, _, _, _, _ = validate_quant_plan(
            routed_k=args.routed_k,
            shared_k=args.shared_k,
            dense_k=args.dense_k,
            fc_embedding=args.fc_embedding,
            fc_hidden=args.fc_hidden,
        )
        _resolve_backend(args.backend, rk)

        if args.from_hf is not None:
            if args.save_raw_mtp is not None:
                if args.save_raw_mtp.is_dir():
                    raise QuantizeError(f"--save-raw-mtp is a directory, not a file: {args.save_raw_mtp}")
                source_path = args.save_raw_mtp
                if not source_path.is_file() or args.force:
                    fetch_mtp_sidecar_from_hf(args.from_hf, source_path, verbose=not args.quiet)
            else:
                if args.dry_run:
                    tmp_dir: Path | None = None
                else:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    tmp_dir = args.output.parent
                with tempfile.NamedTemporaryFile(
                    dir=tmp_dir,
                    prefix=".crucible_mtp_raw_",
                    suffix=".safetensors",
                    delete=False,
                ) as tf:
                    temp_raw = Path(tf.name)
                source_path = fetch_mtp_sidecar_from_hf(args.from_hf, temp_raw, verbose=not args.quiet)
            revision = args.from_hf if args.revision == "auto" else args.revision
        else:
            source_path = args.source
            revision = args.revision

        stats = quantize_mtp_sidecar(
            source=source_path,
            output=args.output,
            routed_k=args.routed_k,
            shared_k=args.shared_k,
            dense_k=args.dense_k,
            fc_embedding=args.fc_embedding,
            fc_hidden=args.fc_hidden,
            backend=args.backend,
            device=args.device,
            revision=revision,
            verify_sha256=not args.no_verify_sha256,
            seed=args.seed,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            verbose=not args.quiet,
            cpu_beam_width=args.cpu_beam_width,
        )
    except (QuantizeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if temp_raw is not None:
            try:
                temp_raw.unlink(missing_ok=True)
            except OSError:
                pass

    if args.dry_run:
        print(
            f"Dry run OK: rev={stats['revision']} backend={stats['backend']} "
            f"routed=K{_format_k_value(stats['routed_k'])} shared=K{stats['shared_k']} dense=K{stats['dense_k']} "
            f"fc_emb={stats['fc_embedding']} fc_hid={stats['fc_hidden']} "
            f"in={stats['input_bytes'] / (1 << 20):.1f} MiB -> est={stats['estimated_output_bytes'] / (1 << 20):.1f} MiB "
            f"mtp_max_rows_32={stats['mtp_max_rows_32_eligible']}"
        )
    else:
        print(
            f"Wrote {args.output}: rev={stats['revision']} backend={stats['backend']} "
            f"routed=K{_format_k_value(stats['routed_k'])} shared=K{stats['shared_k']} dense=K{stats['dense_k']} "
            f"fc_emb={stats['fc_embedding']} fc_hid={stats['fc_hidden']} "
            f"size={stats['output_bytes'] / (1 << 20):.1f} MiB (from {stats['input_bytes'] / (1 << 20):.1f} MiB) "
            f"in {stats['elapsed_s']:.1f}s norm_sha256={stats['norm_sha256'][:16]}..."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
