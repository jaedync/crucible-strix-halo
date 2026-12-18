#!/usr/bin/env python3
"""Build a Crucible-ready routed-expert sidecar from Mia's 1214 EXL3 pack.

Each expert becomes one O_DIRECT-friendly record containing w1/w2/w3 tiles
already repacked to Crucible's [out/16, in/16, tile_dwords] layout, followed by
their F16 input/output scales. A JSON manifest records the sections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ALIGN = 256
RECORD_ALIGN = 4096
MUL1_MARKER = 0x83DCD12D
FORMAT = "crucible-dsv41-expert-sidecar"
VERSION = 2


def file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "-"
    except OSError:
        return "-"


def checkpoint_fingerprint(root: Path) -> str:
    names = ("config.json", "quantization_config.json", "model.safetensors.index.json")
    text = "".join(f"{name}:{file_sha256(root / name)}\n" for name in names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def width_code(words_u16: int) -> int:
    if words_u16 == 24:
        return 15
    if words_u16 == 40:
        return 25
    if words_u16 == 56:
        return 35
    if 16 <= words_u16 <= 128 and words_u16 % 16 == 0:
        return words_u16 // 16
    raise ValueError(f"unsupported trellis I16 words: {words_u16}")


def open_shard(path: Path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n = struct.unpack_from("<Q", mm, 0)[0]
    header = json.loads(mm[8 : 8 + n].decode("utf-8"))
    header.pop("__metadata__", None)
    base = 8 + n
    return f, mm, header, base


def info(header, base, name):
    try:
        t = header[name]
    except KeyError as e:
        raise KeyError(f"missing tensor {name}") from e
    begin, end = t["data_offsets"]
    return t["dtype"], tuple(t["shape"]), base + begin, base + end


def check_scale(header, base, name, length):
    dtype, shape, off, end = info(header, base, name)
    if dtype != "F16" or shape != (length,):
        raise ValueError(f"bad scale {name}: {dtype} {shape}, expected F16 ({length},)")
    if end - off != length * 2:
        raise ValueError(f"bad scale byte size {name}: {end - off}")
    return off, end


def pad_to(pos: int, start: int, align: int) -> int:
    rel = pos - start
    return pos + ((-rel) % align)


def align_abs(pos: int, align: int) -> int:
    return pos + ((-pos) % align)


def build(root: Path, out_dir: Path, layers: int, experts: int, hidden: int, inter: int):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("model.safetensors.index.json has no weight_map")
    fingerprint = checkpoint_fingerprint(root)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "experts.bin"
    manifest_path = out_dir / "manifest.json"

    records = []
    shard_cache = {}
    written = 0

    def shard(name):
        if name not in shard_cache:
            shard_cache[name] = open_shard(root / name)
        return shard_cache[name]

    def shard_for(tensor_name):
        try:
            return weight_map[tensor_name]
        except KeyError as e:
            raise KeyError(f"index has no {tensor_name}") from e

    with open(bin_path, "wb", buffering=8 * 1024 * 1024) as out:
        for layer in range(layers):
            prefix = f"layers.{layer}.ffn.experts."
            t0 = prefix + "0.w1.trellis"
            layer_shards = {shard_for(t0)}
            for e in range(experts):
                for p in ("w1", "w2", "w3"):
                    layer_shards.add(shard_for(f"{prefix}{e}.{p}.trellis"))
            loaded = [(n, shard(n)) for n in sorted(layer_shards)]
            layer_t0 = time.time()

            for e in range(experts):
                ep = f"{prefix}{e}"
                record = {
                    "layer": layer,
                    "expert": e,
                    "offset": align_abs(out.tell(), RECORD_ALIGN),
                    "w1": None,
                    "w2": None,
                    "w3": None,
                }
                if record["offset"] != out.tell():
                    out.write(b"\0" * (record["offset"] - out.tell()))
                start = out.tell()

                for p, in_dim, out_dim in (
                    ("w1", hidden, inter),
                    ("w2", inter, hidden),
                    ("w3", hidden, inter),
                ):
                    tn = f"{ep}.{p}.trellis"
                    sn = shard_for(tn)
                    _, (_, mm, header, base) = next(x for x in loaded if x[0] == sn)

                    dtype, shape, off, end = info(header, base, tn)
                    if dtype != "I16" or len(shape) != 3:
                        raise ValueError(f"bad trellis {tn}: {dtype} {shape}")
                    a_blocks, b_blocks, words = shape
                    if a_blocks != in_dim // 16 or b_blocks != out_dim // 16:
                        raise ValueError(f"bad trellis shape {tn}: {shape} for {in_dim}x{out_dim}")
                    k = width_code(words)
                    tile_bytes = a_blocks * b_blocks * words * 2
                    if end - off != tile_bytes:
                        raise ValueError(f"bad trellis byte count {tn}")

                    mdtype, mshape, moff, mend = info(header, base, f"{ep}.{p}.mul1")
                    if mdtype != "I32" or mshape != () or mend - moff != 4:
                        raise ValueError(f"bad mul1 marker {ep}.{p}.mul1: {mdtype} {mshape}")
                    marker = struct.unpack_from("<I", mm, moff)[0]
                    if marker != MUL1_MARKER:
                        raise ValueError(f"unexpected mul1 marker {marker:#x} on {ep}.{p}")

                    suh_off, suh_end = check_scale(header, base, f"{ep}.{p}.suh", in_dim)
                    svh_off, svh_end = check_scale(header, base, f"{ep}.{p}.svh", out_dim)

                    pos = pad_to(out.tell(), start, ALIGN)
                    if pos != out.tell():
                        out.write(b"\0" * (pos - out.tell()))
                    tiles_rel = out.tell() - start
                    raw = np.frombuffer(
                        mm, dtype=np.uint8, count=tile_bytes, offset=off
                    ).reshape(a_blocks, b_blocks, words * 2)
                    repacked = np.ascontiguousarray(raw.transpose(1, 0, 2))
                    out.write(memoryview(repacked).cast("B"))
                    del raw, repacked
                    tiles_len = tile_bytes

                    pos = pad_to(out.tell(), start, ALIGN)
                    if pos != out.tell():
                        out.write(b"\0" * (pos - out.tell()))
                    in_rel = out.tell() - start
                    out.write(mm[suh_off:suh_end])

                    pos = pad_to(out.tell(), start, ALIGN)
                    if pos != out.tell():
                        out.write(b"\0" * (pos - out.tell()))
                    out_rel = out.tell() - start
                    out.write(mm[svh_off:svh_end])

                    record[p] = {
                        "k": k,
                        "in_dim": in_dim,
                        "out_dim": out_dim,
                        "tiles_off": tiles_rel,
                        "tiles_bytes": tiles_len,
                        "in_scale_off": in_rel,
                        "in_scale_bytes": in_dim * 2,
                        "out_scale_off": out_rel,
                        "out_scale_bytes": out_dim * 2,
                    }

                end = align_abs(out.tell(), RECORD_ALIGN)
                if end != out.tell():
                    out.write(b"\0" * (end - out.tell()))
                record["length"] = end - start
                records.append(record)
                written += 1

            dt = time.time() - layer_t0
            print(
                f"layer {layer + 1}/{layers}: {experts} experts in {dt:.1f}s "
                f"({written} total, {out.tell() / 2**30:.2f} GiB written)",
                flush=True,
            )
            for _, (f, mm, _h, _b) in loaded:
                mm.close()
                f.close()
            shard_cache.clear()

    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "source": "Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark",
        "bin": "experts.bin",
        "alignment": ALIGN,
        "record_alignment": RECORD_ALIGN,
        "layers": layers,
        "experts_per_layer": experts,
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "checkpoint_fingerprint": fingerprint,
        "records": written,
        "bin_bytes": bin_path.stat().st_size,
        "experts": records,
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, separators=(",", ":")))
    tmp.replace(manifest_path)

    cols = ["layer", "expert", "offset", "length"]
    for p in ("w1", "w2", "w3"):
        cols += [p + "_k", p + "_tiles_off", p + "_tiles_bytes", p + "_in_off", p + "_in_bytes",
                 p + "_out_off", p + "_out_bytes"]
    tsv_tmp = (out_dir / "manifest.tsv.tmp")
    with open(tsv_tmp, "w") as f:
        f.write(f"# format={FORMAT}\n")
        f.write(f"# version={VERSION}\n")
        f.write(f"# layers={layers}\n")
        f.write(f"# experts={experts}\n")
        f.write(f"# hidden={hidden}\n")
        f.write(f"# inter={inter}\n")
        f.write(f"# checkpoint_fingerprint={fingerprint}\n")
        f.write("\t".join(cols) + "\n")
        for r in records:
            row = [r["layer"], r["expert"], r["offset"], r["length"]]
            for p in ("w1", "w2", "w3"):
                s = r[p]
                row += [s["k"], s["tiles_off"], s["tiles_bytes"], s["in_scale_off"], s["in_scale_bytes"],
                        s["out_scale_off"], s["out_scale_bytes"]]
            f.write("\t".join(map(str, row)) + "\n")
    tsv_tmp.replace(out_dir / "manifest.tsv")
    print(f"done: {written} experts, {manifest['bin_bytes']} bytes -> {bin_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=2304)
    args = ap.parse_args()
    build(args.root, args.out, args.layers, args.experts, args.hidden, args.inter)


if __name__ == "__main__":
    main()
