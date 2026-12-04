#!/usr/bin/env python3
"""Post-link HSACO/fatbin duplicate-symbol check for modular HIP builds.

Inspects all .hip.o translation unit objects (e.g. build/cmake/hip_objs/*.hip.o)
using both AMDGPU code-object metadata (tools/kernel_regs.py) and, when LLVM
tools are available, clang-offload-bundler + llvm-nm on each extracted HSACO.
Fails (exit 1) if any two .hip.o TUs define the same __global__ kernel symbol.

Usage:
    python3 tools/check_modular_hsaco.py build/cmake/hip_objs/*.hip.o
    python3 tools/check_modular_hsaco.py --dir build/cmake/hip_objs --rocm-path /opt/rocm
"""
from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kernel_regs  # noqa: E402


def find_duplicates(tu_symbols: dict[str, set[str]]) -> dict[str, list[str]]:
    """Return {symbol: sorted list of TU names} for symbols present in >1 TU."""
    owners: dict[str, list[str]] = collections.defaultdict(list)
    for tu_name, syms in sorted(tu_symbols.items()):
        for sym in syms:
            owners[sym].append(tu_name)
    return {sym: sorted(tus) for sym, tus in sorted(owners.items()) if len(tus) > 1}


def parse_llvm_nm_kernels(nm_output: str) -> set[str]:
    """Extract defined __global__ kernel descriptor names (ending in .kd) from llvm-nm output."""
    kernels: set[str] = set()
    for line in nm_output.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        # Formats: "<addr> <type> <name>" or "<type> <name>"
        if len(parts) >= 3:
            sym_type, name = parts[1], parts[2]
        else:
            sym_type, name = parts[0], parts[1]
        if sym_type.upper() == "U":
            continue
        if name.endswith(".kd"):
            kernels.add(name[:-3])
    return kernels


def extract_nm_kernels(obj_path: Path, arch: str, rocm_path: str) -> set[str] | None:
    """Extract AMDGPU HSACO code objects from .hip_fatbin and inspect defined .kd symbols via llvm-nm."""
    llvm_bin = Path(rocm_path) / "lib" / "llvm" / "bin"
    llvm_nm = llvm_bin / "llvm-nm"
    if not llvm_nm.is_file():
        found = shutil.which("llvm-nm")
        llvm_nm = Path(found) if found else Path()
    if not llvm_nm.is_file():
        return None

    raw = obj_path.read_bytes()
    secs = kernel_regs.elf_sections(raw)
    if ".hip_fatbin" not in secs:
        return None
    fatbin = secs[".hip_fatbin"][1]
    code_objs = kernel_regs.bundle_code_objects(fatbin, arch)
    if not code_objs:
        return None

    kernels: set[str] = set()
    with tempfile.TemporaryDirectory() as td:
        for idx, co in enumerate(code_objs):
            hsaco = Path(td) / f"dev_{idx}.hsaco"
            hsaco.write_bytes(co)
            nm_res = subprocess.run(
                [str(llvm_nm), "--defined-only", str(hsaco)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            kernels.update(parse_llvm_nm_kernels(nm_res.stdout))
    return kernels


def check_objects(
    obj_paths: list[Path],
    arch: str = "gfx1151",
    rocm_path: str = "/opt/rocm",
    require_nm: bool = False,
) -> tuple[int, str]:
    """Check all .hip.o objects for duplicate __global__ kernel symbols."""
    if not obj_paths:
        return 2, "error: no .hip.o files provided"

    meta_map: dict[str, set[str]] = {}
    nm_map: dict[str, set[str]] = {}
    lines: list[str] = []
    nm_checked = 0

    for obj in sorted(obj_paths):
        ks = set(kernel_regs.load(str(obj), arch).keys())
        meta_map[obj.name] = ks
        nm_ks = extract_nm_kernels(obj, arch, rocm_path)
        if nm_ks is not None:
            nm_checked += 1
            nm_map[obj.name] = nm_ks
            if nm_ks != ks:
                extra_nm = sorted(nm_ks - ks)
                extra_meta = sorted(ks - nm_ks)
                lines.append(
                    f"WARN {obj.name}: llvm-nm ({len(nm_ks)}) != metadata ({len(ks)}) "
                    f"extra_nm={len(extra_nm)} extra_meta={len(extra_meta)}"
                )
        lines.append(f"  {len(ks):4d} kernels  {obj.name}")

    if require_nm and nm_checked != len(obj_paths):
        return 2, f"error: llvm-nm verified {nm_checked}/{len(obj_paths)} objects (ROCM_PATH={rocm_path})"

    meta_dups = find_duplicates(meta_map)
    nm_dups = find_duplicates(nm_map) if nm_map else {}

    total_unique = len(set().union(*meta_map.values())) if meta_map else 0
    lines.insert(
        0,
        f"Checked {len(obj_paths)} HIP TUs ({total_unique} unique __global__ kernels, "
        f"llvm-nm verified {nm_checked}/{len(obj_paths)}):",
    )

    if meta_dups or nm_dups:
        all_dups = dict(meta_dups)
        for k, v in nm_dups.items():
            all_dups.setdefault(k, v)
        lines.append(f"\nFAIL: {len(all_dups)} duplicate __global__ kernel symbol(s) across TUs:")
        for sym, tus in sorted(all_dups.items()):
            lines.append(f"  DUP {sym}")
            lines.append(f"      TUs: {', '.join(tus)}")
        return 1, "\n".join(lines)

    lines.append(f"\nPASS: 0 duplicate __global__ kernel symbols across {len(obj_paths)} TUs ({total_unique} unique kernels).")
    return 0, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify zero duplicate __global__ kernel symbols across modular HIP TUs.")
    ap.add_argument("objects", nargs="*", help="Explicit .hip.o paths")
    ap.add_argument("--dir", type=Path, default=None, help="Directory containing *.hip.o files")
    ap.add_argument("--exclude", action="append", default=[], help="Basename to exclude (repeatable)")
    ap.add_argument("--arch", default="gfx1151", help="Target GPU arch (default: gfx1151)")
    ap.add_argument("--rocm-path", default=os.environ.get("ROCM_PATH", "/opt/rocm"), help="ROCm root for llvm-nm")
    ap.add_argument("--require-nm", action="store_true", help="Fail if clang-offload-bundler / llvm-nm cannot inspect every TU")
    args = ap.parse_args(argv)

    paths: list[Path] = [Path(p) for p in args.objects]
    if args.dir is not None:
        paths.extend(sorted(args.dir.glob("*.hip.o")))
    excluded = set(args.exclude)
    paths = [p for p in paths if p.name not in excluded]

    rc, report = check_objects(paths, arch=args.arch, rocm_path=args.rocm_path, require_nm=args.require_nm)
    print(report)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
