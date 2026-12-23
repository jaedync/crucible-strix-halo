#!/usr/bin/env python3
"""Convert satellitedown/Inkling-2-Mini-abliterated-ingine gated sidecar to Crucible crucible.ablate.4.

The source file (inkling-2-mini-abliterated.safetensors, Apache-2.0) stores 48 per-visit
detector-gated post-ShortConv ablation vectors for Inkling-2-Mini:
  if dot(d, y) > t:
      y' = y - w * r * max(dot(r, y) - c, 0)

This pure-stdlib tool validates the source SHA-256 and tensor geometry fail-closed and writes a
deterministic Crucible `crucible.ablate.4` safetensors sidecar (index_space=visit, visits=48,
abl_post_attn and abl_post_mlp). Use `--ungated` to omit the detector vectors (`d == nullptr`,
t = 0) while preserving the exact same directions `r`, weights `w`, offsets `c`, and clamp mode
for clean gated vs ungated A/B evaluation.

Usage:
  tools/inkling2_gated_sidecar.py convert SOURCE.safetensors OUT_PATH [--ungated] [--identity]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import stat
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crucible_cli.files import new_file  # noqa: E402

TOOL = "tools/inkling2_gated_sidecar.py"
FORMAT = "crucible.ablate.4"
FAMILY = "inkling2"
HIDDEN = 2304
VISITS = 48
UNIT_TOLERANCE = 1e-3
MAX_WEIGHT = 16.0
MAX_ABS_OFFSET = 1e4
MAX_ABS_THRESHOLD = 1e4
MAX_SOURCE_BYTES = 16 * 1024 * 1024  # Matches kAblationMaxBytes in engine/layers/ablation_core.h.

SATELLITEDOWN_SHA256 = "45686f11454c98c9e393aac4129695d0c2b86e90327e7f61421eff470bc0dcb9"
SATELLITEDOWN_SOURCE = (
    "satellitedown/Inkling-2-Mini-abliterated-ingine@cea73d67cd inkling-2-mini-abliterated.safetensors"
)
SATELLITEDOWN_LICENSE = "Apache-2.0"

REPO_ROOT = Path(__file__).resolve().parents[1]


class SidecarError(ValueError):
    """Bad input, or an output path this tool must not write."""


def _refuse_in_repo(path: Path) -> None:
    try:
        candidates = (path.resolve(), path.parent.resolve())
    except OSError as exc:
        raise SidecarError(f"cannot resolve output path {path}: {exc}") from exc
    for candidate in candidates:
        if candidate == REPO_ROOT or REPO_ROOT in candidate.parents:
            raise SidecarError(f"{path} ({candidate}) is inside the repository {REPO_ROOT}; sidecars stay out of git")


def _read_source_bytes(path: Path) -> bytes:
    try:
        st = path.stat()
    except OSError as exc:
        raise SidecarError(f"cannot stat source file {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise SidecarError(f"source path {path} is not a regular file")
    if st.st_size > MAX_SOURCE_BYTES:
        raise SidecarError(
            f"source file {path} is {st.st_size} bytes, which exceeds the {MAX_SOURCE_BYTES}-byte limit"
        )
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SidecarError(f"cannot read source file {path}: {exc}") from exc


def _parse_safetensors(data: bytes) -> tuple[dict[str, str], dict[str, tuple[str, list[int], bytes]]]:
    if len(data) < 8:
        raise SidecarError("file is too short for a safetensors header")
    (hlen,) = struct.unpack("<Q", data[:8])
    if hlen > len(data) - 8:
        raise SidecarError("header length exceeds the file size")
    try:
        header = json.loads(data[8:8 + hlen].decode("utf-8"))
    except Exception as exc:
        raise SidecarError(f"malformed safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SidecarError("safetensors header must be a JSON object")
    payload = data[8 + hlen:]
    metadata: dict[str, str] = {}
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            if isinstance(info, dict):
                metadata = {str(k): str(v) for k, v in info.items()}
            continue
        if not isinstance(info, dict):
            raise SidecarError(f"malformed tensor entry for {name}")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise SidecarError(f"missing or invalid dtype/shape/data_offsets for {name}")
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape):
            raise SidecarError(f"shape entries must be non-negative integers for {name}")
        begin, end = offsets
        if (
            isinstance(begin, bool)
            or isinstance(end, bool)
            or not isinstance(begin, int)
            or not isinstance(end, int)
            or begin < 0
            or end < begin
            or end > len(payload)
        ):
            raise SidecarError(f"data_offsets out of bounds for {name}")
        tensors[name] = (dtype, shape, payload[begin:end])
    return metadata, tensors


def _read_f32(tensors: dict[str, tuple[str, list[int], bytes]], name: str, expected_shape: list[int]) -> list[float]:
    if name not in tensors:
        raise SidecarError(f"missing required tensor {name}")
    dtype, shape, raw = tensors[name]
    if dtype != "F32":
        raise SidecarError(f"{name}: expected F32, got {dtype}")
    if shape != expected_shape:
        raise SidecarError(f"{name}: expected shape {expected_shape}, got {shape}")
    elems = 1
    for dim in expected_shape:
        elems *= dim
    if len(raw) != elems * 4:
        raise SidecarError(f"{name}: byte length {len(raw)} does not match shape {expected_shape}")
    vals = list(struct.unpack(f"<{elems}f", raw))
    for v in vals:
        if not math.isfinite(v):
            raise SidecarError(f"{name}: contains non-finite value")
    return vals


def convert_bytes(
    source_bytes: bytes,
    *,
    ungated: bool = False,
    identity: bool = False,
    no_offset: bool = False,
    no_clamp: bool = False,
    keep_zero_weight: bool = False,
    verify_sha256: bool = True,
    visits: int = VISITS,
    hidden: int = HIDDEN,
) -> tuple[bytes, dict[str, int | str]]:
    """Convert satellitedown safetensors bytes to Crucible crucible.ablate.4 safetensors bytes."""
    if visits <= 0 or hidden <= 0:
        raise SidecarError("visits and hidden must be positive")
    src_sha = hashlib.sha256(source_bytes).hexdigest()
    if verify_sha256 and src_sha != SATELLITEDOWN_SHA256:
        raise SidecarError(
            f"source sha256 is {src_sha}, expected pinned satellitedown sidecar {SATELLITEDOWN_SHA256}"
        )
    _, tensors = _parse_safetensors(source_bytes)
    gate_vals = _read_f32(tensors, "gate", [1])
    if gate_vals[0] not in (0.0, 1.0):
        raise SidecarError(f"gate: expected 0.0 or 1.0, got {gate_vals[0]}")
    clamp_flag = 0.0 if no_clamp else (1.0 if gate_vals[0] != 0.0 else 0.0)

    loaded: dict[str, dict[str, list[float]]] = {}
    for kind in ("attn", "mlp"):
        loaded[kind] = {
            "dirs": _read_f32(tensors, f"{kind}_dirs", [visits, hidden]),
            "weight": _read_f32(tensors, f"{kind}_weight", [visits]),
            "offset": _read_f32(tensors, f"{kind}_offset", [visits]),
            "det": _read_f32(tensors, f"{kind}_det", [visits, hidden]),
            "threshold": _read_f32(tensors, f"{kind}_threshold", [visits]),
        }

    entries: list[tuple[str, list[int], list[float]]] = []
    site_count = 0
    detector_count = 0

    for v in range(visits):
        for kind, site_tag in (("attn", "abl_post_attn"), ("mlp", "abl_post_mlp")):
            data = loaded[kind]
            w_raw = data["weight"][v]
            if not (0.0 <= w_raw <= MAX_WEIGHT):
                raise SidecarError(f"{kind}_weight[{v}] = {w_raw} out of range [0, {MAX_WEIGHT}]")
            if w_raw == 0.0 and not keep_zero_weight and not identity:
                continue
            r_row = data["dirs"][v * hidden:(v + 1) * hidden]
            r_norm = math.sqrt(sum(x * x for x in r_row))
            if abs(r_norm - 1.0) > UNIT_TOLERANCE:
                raise SidecarError(f"{kind}_dirs[{v}] is not a unit vector (norm={r_norm})")
            d_row = data["det"][v * hidden:(v + 1) * hidden]
            d_norm = math.sqrt(sum(x * x for x in d_row))
            if not (d_norm > 0.0):
                raise SidecarError(f"{kind}_det[{v}] must be non-zero")

            w_out = 0.0 if identity else w_raw
            c_out = 0.0 if no_offset else data["offset"][v]
            if abs(c_out) > MAX_ABS_OFFSET:
                raise SidecarError(f"{kind}_offset[{v}] = {c_out} out of range")
            t_raw = data["threshold"][v]
            if abs(t_raw) > MAX_ABS_THRESHOLD:
                raise SidecarError(f"{kind}_threshold[{v}] = {t_raw} out of range")
            t_out = 0.0 if ungated else t_raw

            prefix = f"model.language_model.layers.{v}.{site_tag}"
            entries.append((f"{prefix}.r", [hidden], r_row))
            if not ungated:
                entries.append((f"{prefix}.d", [hidden], d_row))
                detector_count += 1
            entries.append((f"{prefix}.params", [4], [w_out, c_out, t_out, clamp_flag]))
            site_count += 1

    if site_count == 0:
        raise SidecarError("converted sidecar would have zero active sites")

    mode_label = (
        "identity"
        if identity
        else ("ungated-same-directions" if ungated else "detector-gated")
    )
    meta = {
        "format": FORMAT,
        "family": FAMILY,
        "hidden": str(hidden),
        "index_space": "visit",
        "visits": str(visits),
        "mode": mode_label,
        "clamp_positive": "1" if clamp_flag == 1.0 else "0",
        "site_count": str(site_count),
        "detector_count": str(detector_count),
        "original_sha256": src_sha,
        "original_source": SATELLITEDOWN_SOURCE,
        "original_license": SATELLITEDOWN_LICENSE,
        "generator": TOOL,
    }
    header: dict[str, object] = {"__metadata__": meta}
    payload = bytearray()
    for name, shape, vals in entries:
        begin = len(payload)
        payload += struct.pack(f"<{len(vals)}f", *vals)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [begin, len(payload)]}
    text = json.dumps(header, separators=(",", ":"), sort_keys=False).encode("utf-8")
    out_bytes = struct.pack("<Q", len(text)) + text + bytes(payload)
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    stats: dict[str, int | str] = {
        "sha256": out_sha,
        "bytes": len(out_bytes),
        "sites": site_count,
        "detectors": detector_count,
        "mode": mode_label,
    }
    return out_bytes, stats


def command_convert(args: argparse.Namespace) -> int:
    out_path = Path(args.out_path)
    _refuse_in_repo(out_path)
    src_bytes = _read_source_bytes(Path(args.source))
    out_bytes, stats = convert_bytes(
        src_bytes,
        ungated=args.ungated,
        identity=args.identity,
        no_offset=args.no_offset,
        no_clamp=args.no_clamp,
        keep_zero_weight=args.keep_zero_weight,
        verify_sha256=not args.allow_unverified_source,
    )
    if (out_path.exists() or out_path.is_symlink()) and not args.overwrite:
        raise SidecarError(f"output file {out_path} already exists (pass --overwrite to replace)")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with new_file(out_path) as handle:
            handle.write(out_bytes)
    except OSError as exc:
        raise SidecarError(f"cannot write output file {out_path}: {exc}") from exc
    print(
        f"SIDECAR {out_path} sha256={stats['sha256']} bytes={stats['bytes']} "
        f"sites={stats['sites']} detectors={stats['detectors']} mode={stats['mode']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    conv = sub.add_parser("convert", help="Convert satellitedown sidecar to crucible.ablate.4")
    conv.add_argument("source", help="path to inkling-2-mini-abliterated.safetensors")
    conv.add_argument("out_path", help="output .safetensors path (must be outside the repository)")
    conv.add_argument("--ungated", action="store_true", help="omit detectors (d=nullptr, t=0) for A/B comparison")
    conv.add_argument("--identity", action="store_true", help="zero all weights (w=0) for 0-ULP stock identity test")
    conv.add_argument("--no-offset", action="store_true", help="zero affine offsets c=0 (diagnostic)")
    conv.add_argument("--no-clamp", action="store_true", help="disable max(..., 0) clamp (signed affine diagnostic)")
    conv.add_argument("--keep-zero-weight", action="store_true", help="keep visits where source weight == 0")
    conv.add_argument("--allow-unverified-source", action="store_true", help="skip pinned SHA-256 check")
    conv.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    conv.set_defaults(func=command_convert)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SidecarError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
