#!/usr/bin/env python3
"""Per-kernel registers, scratch and LDS of a GPU build, and the new-scratch check.

  kernel_regs.py show BUILD [--filter RE] [--arch gfx1151]
  kernel_regs.py json BUILD [--filter RE] [--arch gfx1151]           > record.json
  kernel_regs.py check-spills BUILD [BUILD ...] [--arch gfx1151]
  kernel_regs.py compare BASE NEW [--filter RE] [--all] [--strict] [--arch gfx1151]
  kernel_regs.py ratchet BASE NEW LIST [--update]

BUILD is an engine or bench binary (the code objects of its .hip_fatbin section: plain or CCOB-compressed offload
bundles, one or more), an offload bundle (.hipfb), a code object (.hsaco, .out, .co: the ELF with the AMDGPU
metadata note), a `.s` file of `-save-temps` or `--cuda-device-only -S` (its .amdgpu_metadata block), a JSON record of
`json`, or a directory (every such file in it, not recursive). The values come from the code object metadata that
the compiler writes: .vgpr_count, .sgpr_count, .private_segment_fixed_size (scratch bytes per lane),
.group_segment_fixed_size (static LDS bytes), .vgpr_spill_count and .sgpr_spill_count. A field that is not written
counts as 0.

`show` prints one row per kernel: VGPR SGPR SCRATCH LDS VSPILL SSPILL NAME (NAME demangled with c++filt when it is
on PATH). `compare` prints the kernels whose values differ (all kernels with --all) as BASE -> NEW and marks:
  NEW SCRATCH   scratch > 0 in NEW where BASE has 0 or does not have the kernel: the check fails (exit 1)
  MORE SCRATCH  scratch in NEW above a scratch > 0 in BASE: a warning; --strict makes it fail too
check-spills checks each file separately. It fails on any scratch, VGPR spills or SGPR spills, even when the
other build has the same spills. It checks every occurrence of a symbol in the metadata, not just the first.
Give the individual libraries, not a merged directory of kernels.
Exit codes: 0 pass, 1 the check failed, 2 bad input. Standard library only.

`ratchet` is the two-compiler scratch ratchet (BASE: the ROCm 7.2.4 build, NEW: the ROCm 10.1 build of the same
source). LIST holds the kernels that may have more scratch in NEW than in BASE, each with its scratch, VGPR and BASE
scratch. It fails (exit 1) on a kernel with new or more scratch that LIST does not hold (NEW SCRATCH, MORE SCRATCH)
and on a listed kernel whose scratch went above its value (GREW). A listed kernel that has no gain now (FIXED) or less
scratch (LOWER) gives exit 3: run it again with --update, which removes or lowers those entries, and commit LIST.
--update never adds or raises an entry, and it writes nothing while a kernel fails. --init writes a new LIST once.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zlib

FIELDS = (("vgpr", ".vgpr_count"), ("sgpr", ".sgpr_count"), ("scratch", ".private_segment_fixed_size"),
          ("lds", ".group_segment_fixed_size"), ("vgpr_spill", ".vgpr_spill_count"), ("sgpr_spill", ".sgpr_spill_count"))
EM_AMDGPU = 224
NT_AMDGPU_METADATA = 32
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
CCOB_MAGIC = b"CCOB"


class BadInput(Exception):
    pass


# ---- msgpack (the subset of the AMDGPU metadata note) ----

def unpack(buf, pos=0):
    """(value, next position) of the msgpack value at pos."""
    t = buf[pos]
    pos += 1
    if t <= 0x7f:
        return t, pos
    if t >= 0xe0:
        return t - 0x100, pos
    if 0x80 <= t <= 0x8f:
        return _map(buf, pos, t & 0x0f)
    if 0x90 <= t <= 0x9f:
        return _arr(buf, pos, t & 0x0f)
    if 0xa0 <= t <= 0xbf:
        n = t & 0x1f
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    fixed = {0xcc: ">B", 0xcd: ">H", 0xce: ">I", 0xcf: ">Q", 0xd0: ">b", 0xd1: ">h", 0xd2: ">i", 0xd3: ">q",
             0xca: ">f", 0xcb: ">d"}
    if t in fixed:
        f = fixed[t]
        return struct.unpack_from(f, buf, pos)[0], pos + struct.calcsize(f)
    if t == 0xc0:
        return None, pos
    if t in (0xc2, 0xc3):
        return t == 0xc3, pos
    if t in (0xd9, 0xda, 0xdb, 0xc4, 0xc5, 0xc6):
        f = {0xd9: ">B", 0xda: ">H", 0xdb: ">I", 0xc4: ">B", 0xc5: ">H", 0xc6: ">I"}[t]
        n = struct.unpack_from(f, buf, pos)[0]
        pos += struct.calcsize(f)
        raw = buf[pos:pos + n]
        return (raw.decode("utf-8", "replace") if t >= 0xd9 else bytes(raw)), pos + n
    if t in (0xdc, 0xdd):
        f = ">H" if t == 0xdc else ">I"
        return _arr(buf, pos + struct.calcsize(f), struct.unpack_from(f, buf, pos)[0])
    if t in (0xde, 0xdf):
        f = ">H" if t == 0xde else ">I"
        return _map(buf, pos + struct.calcsize(f), struct.unpack_from(f, buf, pos)[0])
    raise BadInput(f"msgpack type 0x{t:02x} not handled")


def _arr(buf, pos, n):
    out = []
    for _ in range(n):
        v, pos = unpack(buf, pos)
        out.append(v)
    return out, pos


def _map(buf, pos, n):
    out = {}
    for _ in range(n):
        k, pos = unpack(buf, pos)
        v, pos = unpack(buf, pos)
        out[k] = v
    return out, pos


# ---- ELF ----

def elf_sections(b):
    """{name: (sh_type, bytes)} of a little-endian ELF64."""
    if len(b) < 64 or b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
        raise BadInput("not a little-endian ELF64 file")
    shoff = struct.unpack_from("<Q", b, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3a)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    if not hdrs or shstrndx >= len(hdrs):
        raise BadInput("ELF file without a section name table")
    stro = hdrs[shstrndx][4]
    out = {}
    for h in hdrs:
        end = b.index(b"\0", stro + h[0])
        name = b[stro + h[0]:end].decode("ascii", "replace")
        data = b"" if h[1] == 8 else b[h[4]:h[4] + h[5]]   # SHT_NOBITS has no bytes in the file
        out.setdefault(name, (h[1], data))
    return out


def elf_machine(b):
    return struct.unpack_from("<H", b, 18)[0]


def _first_per_symbol(records):
    out = {}
    for sym, values in records:
        out.setdefault(sym, values)
    return out


def code_object_kernels(b):
    """Keep the first record for each symbol, as in load()."""
    return _first_per_symbol(_code_object_records(b))


def _code_object_records(b):
    """The split build keeps one note per part. An absolute check needs every occurrence."""
    found = None
    for _, (typ, data) in elf_sections(b).items():
        if typ != 7:
            continue
        pos = 0
        while pos + 12 <= len(data):
            namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
            pos += 12
            name = data[pos:pos + namesz].rstrip(b"\0")
            pos += namesz + (-namesz % 4)
            desc = data[pos:pos + descsz]
            pos += descsz + (-descsz % 4)
            if name == b"AMDGPU" and ntype == NT_AMDGPU_METADATA:
                if found is None:
                    found = []
                for k in unpack(desc)[0].get("amdhsa.kernels", []):
                    found.append((_symbol(k), _values(k)))
    if found is None:
        raise BadInput("code object without AMDGPU metadata (code object v3 or later is needed)")
    return found


def _symbol(k):
    s = k.get(".symbol") or k.get(".name") or "?"
    return s[:-3] if s.endswith(".kd") else s


def _values(k):
    return {f: int(k.get(key, 0) or 0) for f, key in FIELDS}


# ---- offload bundles ----

def bundle_code_objects(b, arch):
    """The code objects for `arch` of every offload bundle in b (a .hip_fatbin section or a .hipfb file)."""
    out, pos = [], 0
    while pos < len(b):
        if b.startswith(BUNDLE_MAGIC, pos):
            n = struct.unpack_from("<Q", b, pos + 24)[0]
            p, end = pos + 32, pos + 32
            for _ in range(n):
                off, size, tlen = struct.unpack_from("<QQQ", b, p)
                triple = b[p + 24:p + 24 + tlen].decode("ascii", "replace")
                p += 24 + tlen
                end = max(end, pos + off + size)
                if triple.startswith("hip") and triple.split("-")[-1].split(":")[0] == arch and size:
                    out.append(b[pos + off:pos + off + size])
            pos = max(p, end)
        elif b.startswith(CCOB_MAGIC, pos):
            version, method = struct.unpack_from("<HH", b, pos + 4)
            if version == 1:
                head, total = 20, None
            elif version == 2:
                head, total = 24, struct.unpack_from("<I", b, pos + 8)[0]
            elif version == 3:
                head, total = 32, struct.unpack_from("<Q", b, pos + 8)[0]
            else:
                raise BadInput(f"compressed bundle version {version} not handled")
            raw = b[pos + head:pos + total] if total else b[pos + head:]
            out += bundle_code_objects(_decompress(raw), arch)
            pos = pos + total if total else len(b)
        else:
            nxt = [i for i in (b.find(BUNDLE_MAGIC, pos + 1), b.find(CCOB_MAGIC, pos + 1)) if i >= 0]
            if not nxt:
                break
            pos = min(nxt)
    return out


def _decompress(raw):
    if raw[:4] == b"\x28\xb5\x2f\xfd":
        try:
            from compression import zstd   # Python 3.14
        except ImportError:
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                raise BadInput("zstd-compressed bundle: no compression.zstd module and no zstd command")
            return subprocess.run([zstd_bin, "-dc"], input=raw, capture_output=True, check=True).stdout
        return zstd.decompress(raw)
    return zlib.decompress(raw)


# ---- assembly (-save-temps .s) ----

ITEM = re.compile(r"^  - (\.[a-z_]+):(.*)$")
FIELD = re.compile(r"^    (\.[a-z_]+):\s*(\S.*)?$")


def asm_kernels(text):
    """{symbol: values} from the .amdgpu_metadata blocks of an assembly file."""
    return dict(_asm_records(text))


def _asm_records(text):
    out, cur, inside, kernels = [], None, False, False
    for line in text.splitlines():
        s = line.strip()
        if s == ".amdgpu_metadata":
            inside, kernels, cur = True, False, None
            continue
        if s == ".end_amdgpu_metadata":
            inside = False
            continue
        if not inside:
            continue
        if line.startswith("amdhsa.kernels:"):
            kernels = True
            continue
        if line and not line[0].isspace():
            kernels = False
            continue
        if not kernels:
            continue
        m = ITEM.match(line)
        if m:
            cur = {}
            out.append(cur)
            key, val = m.group(1), m.group(2).strip()
            if val:
                cur[key] = val
            continue
        m = FIELD.match(line)
        if m and cur is not None and m.group(2) is not None:
            cur[m.group(1)] = m.group(2).strip()
    for k in out:
        vals = {}
        for f, key in FIELDS:
            v = k.get(key, "0")
            vals[f] = int(v, 0) if re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", v) else 0
        yield _symbol(k), vals


# ---- inputs ----

def load(path, arch="gfx1151"):
    """{symbol: {vgpr, sgpr, scratch, lds, vgpr_spill, sgpr_spill}} of a build path."""
    p = Path(path)
    if p.is_dir():
        out = {}
        for f in sorted(p.iterdir()):
            if f.is_file() and _kind(f) is not None:
                for sym, v in load(f, arch).items():
                    out.setdefault(sym, v)
        if not out:
            raise BadInput(f"{p}: no code object, bundle, binary or .s file with kernels")
        return out
    records = _file_records(p, arch)
    if p.suffix == ".s":
        return dict(records)  # assembly snapshots have always kept the last definition
    return _first_per_symbol(records)


def _file_records(p, arch):
    if not p.is_file():
        raise BadInput(f"{p}: no such file")
    kind = _kind(p)
    if kind == "json":
        rec = json.loads(p.read_text())
        for k, v in rec.get("kernels", rec).items():
            yield k, {f: int(v.get(f, 0)) for f, _ in FIELDS}
        return
    if kind == "asm":
        yield from _asm_records(p.read_text(errors="replace"))
        return
    b = p.read_bytes()
    if kind == "bundle":
        cos = bundle_code_objects(b, arch)
    elif kind == "elf":
        if elf_machine(b) == EM_AMDGPU:
            yield from _code_object_records(b)
            return
        sec = elf_sections(b).get(".hip_fatbin")
        if sec is None:
            raise BadInput(f"{p}: host ELF without a .hip_fatbin section")
        cos = bundle_code_objects(sec[1], arch)
    else:
        raise BadInput(f"{p}: not an ELF file, offload bundle, .s file or JSON record")
    if not cos:
        raise BadInput(f"{p}: no {arch} code object in the offload bundles")
    for co in cos:
        yield from _code_object_records(co)


def _kind(p):
    if p.suffix == ".json":
        return "json"
    if p.suffix == ".s":
        return "asm"
    with open(p, "rb") as f:
        head = f.read(24)
    if head[:4] == b"\x7fELF":
        return "elf"
    if head.startswith(BUNDLE_MAGIC) or head.startswith(CCOB_MAGIC):
        return "bundle"
    return None


# ---- output ----

def demangle(names):
    names = list(names)
    tool = shutil.which("c++filt") or shutil.which("llvm-cxxfilt")
    if not tool or not names:
        return {n: n for n in names}
    try:
        r = subprocess.run([tool], input="\n".join(names) + "\n", capture_output=True, text=True, timeout=60)
        dem = r.stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {n: n for n in names}
    return {n: (d if d else n) for n, d in zip(names, dem)} if len(dem) == len(names) else {n: n for n in names}


def select(kernels, names, pattern):
    if not pattern:
        return sorted(kernels)
    rx = re.compile(pattern)
    return sorted(k for k in kernels if rx.search(k) or rx.search(names.get(k, k)))


HEAD = f"{'VGPR':>5} {'SGPR':>5} {'SCRATCH':>7} {'LDS':>6} {'VSPILL':>6} {'SSPILL':>6}  KERNEL"


def show(kernels, pattern):
    names = demangle(kernels)
    print(HEAD)
    for k in select(kernels, names, pattern):
        v = kernels[k]
        print(f"{v['vgpr']:>5} {v['sgpr']:>5} {v['scratch']:>7} {v['lds']:>6} {v['vgpr_spill']:>6} {v['sgpr_spill']:>6}  "
              f"{names[k]}")


def compare(base, new, pattern, show_all, strict):
    """Print the changes; return the count of failing kernels."""
    names = demangle(set(base) | set(new))
    rx = re.compile(pattern) if pattern else None
    keep = lambda k: rx is None or rx.search(k) or rx.search(names[k])
    syms = sorted(k for k in set(base) | set(new) if keep(k))
    new_scratch = more = changed = 0
    lines = []
    for k in syms:
        a, b = base.get(k), new.get(k)
        if b is None:
            lines.append(f"  only in base                    {_vals(a)}  {names[k]}")
            changed += 1
            continue
        if a is None:
            mark = "NEW SCRATCH " if b["scratch"] > 0 else ""
            new_scratch += bool(mark)
            lines.append(f"{mark:12}only in new                     {_vals(b)}  {names[k]}")
            changed += 1
            continue
        diff = a != b
        changed += diff
        mark = ""
        if b["scratch"] > 0 and a["scratch"] == 0:
            mark, new_scratch = "NEW SCRATCH ", new_scratch + 1
        elif b["scratch"] > a["scratch"] > 0:
            mark, more = "MORE SCRATCH", more + 1
        if diff or show_all:
            cells = " ".join(f"{f}={a[f]} -> {b[f]}" if a[f] != b[f] else f"{f}={b[f]}" for f, _ in FIELDS)
            lines.append(f"{mark:12}{cells}  {names[k]}")
    for line in lines:
        print(line)
    in_base = sum(1 for k in base if keep(k))
    in_new = sum(1 for k in new if keep(k))
    fail = new_scratch + (more if strict else 0)
    print(f"kernels: base {in_base}, new {in_new}, changed {changed}; {new_scratch} kernels with new scratch, "
          f"{more} with more scratch; check {'FAIL' if fail else 'PASS'}")
    return fail


def _vals(v):
    return " ".join(f"{f}={v[f]}" for f, _ in FIELDS)


# ---- the ratchet: the kernels that NEW gives new or more scratch than BASE may only go down ----

def _gain(base, new, k):
    """(base scratch, new scratch) when NEW has scratch above BASE for kernel k (BASE without k counts as 0), else None."""
    b = new[k]["scratch"]
    a = base[k]["scratch"] if k in base else 0
    return (a, b) if b > 0 and b > a else None


def ratchet(base, new, baseline_path, update=False, init=False, about=""):
    """Check NEW against BASE and the list of allowed scratch gains. 0 pass, 1 fail, 3 the list must go down."""
    p = Path(baseline_path)
    names = demangle(set(new) | set(base))
    if init:
        if p.exists():
            raise BadInput(f"{p}: exists; --init only writes a new list")
        kernels = {}
        for k in sorted(new):
            g = _gain(base, new, k)
            if g:
                kernels[k] = {"name": names[k], "compiler": "rocm-10.1", "vgpr": new[k]["vgpr"], "scratch": g[1],
                              "base_scratch": g[0]}
        p.write_text(json.dumps({"about": about, "kernels": kernels}, indent=1, sort_keys=True) + "\n")
        print(f"ratchet: wrote {len(kernels)} kernels to {p}")
        return 0
    try:
        rec = json.loads(p.read_text())
    except ValueError as e:
        raise BadInput(f"{p}: {e}")
    allow = rec.get("kernels") if isinstance(rec, dict) else None
    if not isinstance(allow, dict) or any(not isinstance(v, dict) or "scratch" not in v for v in allow.values()):
        raise BadInput(f"{p}: no kernels map with a scratch value per kernel")
    names.update(demangle(set(allow) - set(names)))
    fail = lower = 0
    keep, lines = {}, []
    for k in sorted(new):
        g = _gain(base, new, k)
        if not g:
            continue
        e = allow.get(k)
        kind = "NEW SCRATCH" if g[0] == 0 else "MORE SCRATCH"
        if e is None:
            fail += 1
            lines.append(f"{kind:12} not listed       scratch {g[0]} -> {g[1]}  {names[k]}")
        elif g[1] > e["scratch"]:
            fail += 1
            lines.append(f"{'GREW':12} listed {e['scratch']:>6}    scratch {g[0]} -> {g[1]}  {names[k]}")
        elif g[1] < e["scratch"]:
            lower += 1
            lines.append(f"{'LOWER':12} listed {e['scratch']:>6}    scratch {g[0]} -> {g[1]}  {names[k]}")
            keep[k] = dict(e, scratch=g[1], base_scratch=g[0], vgpr=new[k]["vgpr"])
        else:
            keep[k] = e
    for k, e in sorted(allow.items()):
        if k not in new or not _gain(base, new, k):
            lower += 1
            now = "not in new" if k not in new else f"scratch {base[k]['scratch'] if k in base else 0} -> {new[k]['scratch']}"
            lines.append(f"{'FIXED':12} listed {e['scratch']:>6}    {now}  {names.get(k, k)}")
    for line in lines:
        print(line)
    verdict = "FAIL" if fail else "LOWER" if lower else "PASS"
    print(f"kernels: base {len(base)}, new {len(new)}; {len(allow)} listed, {fail} failing, {lower} to lower; "
          f"ratchet {verdict}")
    if fail:
        if update:
            print("ratchet: --update writes nothing while a kernel fails")
        return 1
    if lower and update:
        rec["kernels"] = keep
        p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        print(f"ratchet: wrote {len(keep)} kernels to {p} (from {len(allow)})")
        return 0
    if lower:
        print("ratchet: a listed kernel lost scratch; run the same command with --update and commit the list")
        return 3
    return 0


def check_spills(paths, arch):
    # Shared symbols can have different register allocations in the two model builds.
    failed = False
    for path in paths:
        if Path(path).is_dir():
            raise BadInput(f"{path}: give individual build files to check-spills")
        kernels = list(_file_records(Path(path), arch))
        if not kernels:
            raise BadInput(f"{path}: no kernels to check")
        spills = [(s, v) for s, v in kernels if v["scratch"] or v["vgpr_spill"] or v["sgpr_spill"]]
        print(f"{path}: kernels: {len(kernels)}, with scratch or spills: {len(spills)}")
        names = demangle({s for s, _ in spills})
        for s, v in sorted(spills, key=lambda item: item[0]):
            print(f"  {_vals(v)}  {names[s]}")
        failed |= bool(spills)
    return int(failed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("show", "json", "compare", "ratchet", "check-spills"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--filter", default="")
    ap.add_argument("--arch", default="gfx1151")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--about", default="")
    a = ap.parse_args(argv)
    try:
        if a.mode == "check-spills":
            return check_spills(a.paths, a.arch)
        if a.mode == "ratchet":
            if len(a.paths) != 3:
                raise BadInput("ratchet needs BASE, NEW and the LIST")
            base, new = load(a.paths[0], a.arch), load(a.paths[1], a.arch)
            return ratchet(base, new, a.paths[2], a.update, a.init, a.about)
        if a.mode == "compare":
            if len(a.paths) != 2:
                raise BadInput("compare needs BASE and NEW")
            base, new = load(a.paths[0], a.arch), load(a.paths[1], a.arch)
            return 1 if compare(base, new, a.filter, a.all, a.strict) else 0
        if len(a.paths) != 1:
            raise BadInput(f"{a.mode} needs one BUILD")
        k = load(a.paths[0], a.arch)
        if a.mode == "json":
            names = demangle(k)
            sel = select(k, names, a.filter)
            json.dump({"source": os.path.abspath(a.paths[0]), "arch": a.arch, "kernels": {s: k[s] for s in sel}},
                      sys.stdout, indent=1, sort_keys=True)
            print()
        else:
            show(k, a.filter)
        return 0
    except (BadInput, OSError, ValueError, struct.error, IndexError, KeyError, zlib.error) as e:
        print(f"kernel_regs: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
