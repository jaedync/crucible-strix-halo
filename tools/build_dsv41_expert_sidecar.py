#!/usr/bin/env python3
"""Build a Crucible-ready routed-expert sidecar from Mia's 1214 EXL3 pack.

Each expert becomes one O_DIRECT-friendly record containing w1/w2/w3 tiles
already repacked to Crucible's [out/16, in/16, tile_dwords] layout, followed by
their F16 input/output scales. A manifest records the sections and per-record
payload digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ALIGN = 256
RECORD_ALIGN = 4096
MUL1_MARKER = 0x83DCD12D
FORMAT = "crucible-dsv41-expert-sidecar"
VERSION = 3


def file_sha256(path: Path) -> str:
    if not path.is_file():
        return "-"
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "-"


def is_engram_sidecar(name: str) -> bool:
    suffix = ".safetensors"
    if not name.endswith(suffix):
        return False
    stem = name[: -len(suffix)]
    return (
        stem == "ngram_embedding"
        or (stem.startswith("ngram_embedding-") and len(stem) > len("ngram_embedding-"))
        or (stem.startswith("engram-") and len(stem) > len("engram-"))
    )


def checkpoint_fingerprint(root: Path) -> str:
    names = ("config.json", "quantization_config.json", "model.safetensors.index.json")
    text = "".join(f"{name}:{file_sha256(root / name)}\n" for name in names)
    try:
        weights = sorted(
            p.name
            for p in root.iterdir()
            if not p.name.startswith(".")
            and p.name.endswith(".safetensors")
            and not is_engram_sidecar(p.name)
            and p.is_file()
        )
    except OSError:
        weights = []
    for name in weights:
        text += f"{name}:{file_sha256(root / name)}\n"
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
    mm = None
    try:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        size = len(mm)
        if size < 8:
            raise ValueError(f"safetensors shard too short: {path}")
        (n,) = struct.unpack_from("<Q", mm, 0)
        if n > size - 8:
            raise ValueError(f"safetensors header length out of range: {path}")
        header = json.loads(mm[8 : 8 + n].decode("utf-8"))
        header.pop("__metadata__", None)
        base = 8 + n
        return f, mm, header, base
    except BaseException:
        if mm is not None:
            mm.close()
        f.close()
        raise


def info(header, base, file_size, name):
    try:
        t = header[name]
    except KeyError as e:
        raise KeyError(f"missing tensor {name}") from e
    if not isinstance(t, dict) or "data_offsets" not in t or "dtype" not in t or "shape" not in t:
        raise ValueError(f"bad tensor metadata for {name}")
    begin, end = t["data_offsets"]
    if (
        not isinstance(begin, int)
        or not isinstance(end, int)
        or begin < 0
        or end < begin
        or base > file_size
        or end > file_size - base
    ):
        raise ValueError(f"tensor {name} data_offsets outside shard payload")
    return t["dtype"], tuple(t["shape"]), base + begin, base + end


def check_scale(header, base, file_size, name, length):
    dtype, shape, off, end = info(header, base, file_size, name)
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
    tsv_path = out_dir / "manifest.tsv"
    tmp_paths = set()

    def cleanup_temps():
        for path in list(tmp_paths):
            try:
                path.unlink()
            except OSError:
                pass
            tmp_paths.discard(path)

    def write_text_temp(prefix, write_fn):
        fd, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=out_dir)
        path = Path(name)
        tmp_paths.add(path)
        file_obj = None
        try:
            file_obj = os.fdopen(fd, "w")
            with file_obj:
                write_fn(file_obj)
                file_obj.flush()
                os.fsync(file_obj.fileno())
            return path
        except BaseException:
            if file_obj is None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            cleanup_temps()
            raise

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

    bin_fd, bin_tmp_name = tempfile.mkstemp(prefix=f".{bin_path.name}.", suffix=".tmp", dir=out_dir)
    bin_tmp = Path(bin_tmp_name)
    tmp_paths.add(bin_tmp)
    out = None
    try:
        out = os.fdopen(bin_fd, "wb", buffering=8 * 1024 * 1024)
        with out:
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
                    record_offset = align_abs(out.tell(), RECORD_ALIGN)
                    if record_offset != out.tell():
                        out.write(b"\0" * (record_offset - out.tell()))
                    start = out.tell()
                    hasher = hashlib.sha256()

                    def emit(data):
                        hasher.update(data)
                        out.write(data)

                    record = {
                        "layer": layer,
                        "expert": e,
                        "offset": record_offset,
                        "w1": None,
                        "w2": None,
                        "w3": None,
                    }

                    for p, in_dim, out_dim in (
                        ("w1", hidden, inter),
                        ("w2", inter, hidden),
                        ("w3", hidden, inter),
                    ):
                        tn = f"{ep}.{p}.trellis"
                        sn = shard_for(tn)
                        _, (_, mm, header, base) = next(x for x in loaded if x[0] == sn)
                        mm_size = len(mm)

                        dtype, shape, off, end = info(header, base, mm_size, tn)
                        if dtype != "I16" or len(shape) != 3:
                            raise ValueError(f"bad trellis {tn}: {dtype} {shape}")
                        a_blocks, b_blocks, words = shape
                        if a_blocks != in_dim // 16 or b_blocks != out_dim // 16:
                            raise ValueError(f"bad trellis shape {tn}: {shape} for {in_dim}x{out_dim}")
                        k = width_code(words)
                        tile_bytes = a_blocks * b_blocks * words * 2
                        if end - off != tile_bytes:
                            raise ValueError(f"bad trellis byte count {tn}")

                        mdtype, mshape, moff, mend = info(header, base, mm_size, f"{ep}.{p}.mul1")
                        if mdtype != "I32" or mshape not in ((), (1,)) or mend - moff != 4:
                            raise ValueError(f"bad mul1 marker {ep}.{p}.mul1: {mdtype} {mshape}")
                        marker = struct.unpack_from("<I", mm, moff)[0]
                        if marker != MUL1_MARKER:
                            raise ValueError(f"unexpected mul1 marker {marker:#x} on {ep}.{p}")

                        suh_off, suh_end = check_scale(
                            header, base, mm_size, f"{ep}.{p}.suh", in_dim
                        )
                        svh_off, svh_end = check_scale(
                            header, base, mm_size, f"{ep}.{p}.svh", out_dim
                        )

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        tiles_rel = out.tell() - start
                        if off + tile_bytes > mm_size:
                            raise ValueError(f"trellis slice outside shard for {tn}")
                        raw = np.frombuffer(mm, dtype=np.uint8, count=tile_bytes, offset=off).reshape(
                            a_blocks, b_blocks, words * 2
                        )
                        repacked = np.ascontiguousarray(raw.transpose(1, 0, 2))
                        emit(memoryview(repacked).cast("B"))
                        del raw, repacked
                        tiles_len = tile_bytes

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        in_rel = out.tell() - start
                        in_data = mm[suh_off:suh_end]
                        if len(in_data) != suh_end - suh_off:
                            raise ValueError(f"short scale slice for {ep}.{p}.suh")
                        emit(in_data)

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        out_rel = out.tell() - start
                        out_data = mm[svh_off:svh_end]
                        if len(out_data) != svh_end - svh_off:
                            raise ValueError(f"short scale slice for {ep}.{p}.svh")
                        emit(out_data)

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

                    end_rec = align_abs(out.tell(), RECORD_ALIGN)
                    if end_rec != out.tell():
                        emit(b"\0" * (end_rec - out.tell()))
                    record["length"] = end_rec - start
                    record["sha256"] = hasher.hexdigest()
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

            bin_bytes = out.tell()
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        if out is None:
            try:
                os.close(bin_fd)
            except OSError:
                pass
        for f, mm, _h, _b in list(shard_cache.values()):
            try:
                mm.close()
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        shard_cache.clear()
        cleanup_temps()
        raise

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
        "bin_bytes": bin_bytes,
        "experts": records,
    }

    cols = ["layer", "expert", "offset", "length"]
    for p in ("w1", "w2", "w3"):
        cols += [p + "_k", p + "_tiles_off", p + "_tiles_bytes", p + "_in_off", p + "_in_bytes",
                 p + "_out_off", p + "_out_bytes"]
    cols.append("sha256")

    def write_tsv(f):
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
            row.append(r["sha256"])
            f.write("\t".join(map(str, row)) + "\n")

    try:
        manifest_tmp = write_text_temp(
            ".manifest.json.", lambda f: f.write(json.dumps(manifest, separators=(",", ":")))
        )
        tsv_tmp = write_text_temp(".manifest.tsv.", write_tsv)
        os.replace(bin_tmp, bin_path)
        tmp_paths.discard(bin_tmp)
        os.replace(tsv_tmp, tsv_path)
        tmp_paths.discard(tsv_tmp)
        os.replace(manifest_tmp, manifest_path)
        tmp_paths.discard(manifest_tmp)
        dir_fd = os.open(out_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        cleanup_temps()
        raise
    print(f"done: {written} experts, {bin_bytes} bytes -> {bin_path}")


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
