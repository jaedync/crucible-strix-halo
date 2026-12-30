#!/usr/bin/env python3
"""Cache-policy audit for the DeepSeek-V4.1 gfx1151 kernels (hw-plumb phase 1 rule).

Prefill GEMM kernels share weight tiles across workgroups, so their loads must not carry slc (aux bit 1): slc|dlc
on Dsv41DenseK6 cost 41 percent on silicon. Decode GEMV kernels read each weight tile once per launch, so their
weight loads must carry slc dlc (aux=6), which keeps L2 and the 32 MiB MALL for activations and KV.

Usage: check_cache_policy.py <object-or-shared-library> [--llvm-objdump PATH]
Exit 0 when every rule holds; exit 1 with one line per violation.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

# Kernels whose weight tiles are reused across workgroups (prefill and exact multi-row paths).
NO_SLC = re.compile(
    r"Dsv41Fp8WmmaKernel|Dsv41Fp8GemvKernel<8, false>|Dsv41DenseProjectKernel|Dsv41RouteProjectKernel|Dsv41Exl3PrefillGemmKernel|Dsv41WoABatchedPrefillGemmKernel|"
    r"Dsv41F16ProjectKernel|Dsv41DenseLinearF16WmmaKernel|Dsv41RouterTileKernel|Dsv41RouterWmmaKernel|"
    r"Dsv41HcPostResMixTileKernel|Dsv41Exl3GemvKernel|Dsv41ExactRowsKernel|Dsv41MoeExactGemvKernel|"
    r"Dsv41ByteIndexReuseKernel|Dsv41Iu4IndexReuseKernel|Dsv41Iu4CandIndexKernel|"
    r"Dsv41PackIu4IndexKernel|Dsv41PackIu4CandKeysKernel|Dsv41PackIu4CandQueriesKernel")
# One-pass decode GEMV kernels: every buffer load in them streams weights or one activation row.
STREAM_ONCE = re.compile(
    r"Dsv41Fp8GemvKernel<[18], true>|Dsv41Exl3FastGemvKernel|Dsv41WoABatchedFastGemvKernel|Dsv41Exl3PairFastGemvKernel|"
    r"Dsv41MoeFastGemvR1Kernel|Dsv41MoeFastGemvMultiKernel|Dsv41VerifyExpertKernel|"
    r"Dsv41VerifyRowsKernel|Dsv41DecodeLinearKernel")
LOAD = re.compile(r"^\s*[0-9a-f]*:?\s*(?:[0-9a-f]{8}\s+)*(buffer_load_\w+|global_load_\w+)\b(.*)$")
SYMBOL = re.compile(r"^[0-9a-f]+ <(.+)>:$")


def find_objdump(explicit):
    if explicit:
        return explicit
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    for cand in (shutil.which("llvm-objdump"), os.path.join(rocm, "llvm", "bin", "llvm-objdump"),
                 os.path.join(rocm, "lib", "llvm", "bin", "llvm-objdump")):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("llvm-objdump not found; pass --llvm-objdump")


def demangle(names):
    filt = shutil.which("llvm-cxxfilt") or shutil.which("c++filt")
    if not filt:
        return dict(zip(names, names))
    out = subprocess.run([filt], input="\n".join(names), capture_output=True, text=True, check=True).stdout
    return dict(zip(names, out.splitlines()))


def scan(path, objdump):
    """Return {mangled kernel: {"buffer": n, "slc": n, "dlc_only": n}} for the gfx1151 code objects in path."""
    stats, current = {}, None
    for line in disassemble_code_objects(path, objdump).splitlines():
        sym = SYMBOL.match(line.strip())
        if sym:
            current = sym.group(1)
            continue
        m = LOAD.match(line)
        if not m or current is None:
            continue
        mods = m.group(2)
        entry = stats.setdefault(current, {"buffer": 0, "slc": 0, "dlc_only": 0})
        entry["buffer"] += m.group(1).startswith("buffer_load")
        has_slc = re.search(r"\bslc\b", mods) is not None
        has_dlc = re.search(r"\bdlc\b", mods) is not None
        entry["slc"] += has_slc
        entry["dlc_only"] += has_dlc and not has_slc
    return stats


def disassemble_code_objects(path, objdump):
    """Disassemble every gfx1151 code object of a host ELF (.hip_fatbin) with tools/kernel_regs.py's reader."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(root, "tools"))
    import kernel_regs  # noqa: E402
    with open(path, "rb") as f:
        blob = f.read()
    sec = kernel_regs.elf_sections(blob).get(".hip_fatbin")
    if sec is None:
        raise SystemExit(f"{path}: host ELF without a .hip_fatbin section")
    texts = []
    with tempfile.TemporaryDirectory() as work:
        for i, co in enumerate(kernel_regs.bundle_code_objects(sec[1], "gfx1151")):
            code = os.path.join(work, f"gfx1151_{i}.co")
            with open(code, "wb") as f:
                f.write(co)
            texts.append(subprocess.run([objdump, "-d", code], capture_output=True, text=True, check=True).stdout)
    if not texts:
        raise SystemExit(f"{path}: no gfx1151 code object")
    return "\n".join(texts)


def check(stats, names):
    violations, decode_seen = [], 0
    for mangled, entry in sorted(stats.items()):
        name = names.get(mangled, mangled)
        if NO_SLC.search(name) and entry["slc"]:
            violations.append(f"slc load in a shared-weight kernel: {name} ({entry['slc']} loads)")
        if STREAM_ONCE.search(name) and entry["buffer"]:
            decode_seen += 1
            if entry["slc"] == 0 or entry["dlc_only"]:
                violations.append(f"decode GEMV without slc dlc on every weight load: {name} {entry}")
    if decode_seen == 0:
        violations.append("no decode GEMV kernel found: wrong input file?")
    return violations


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path")
    ap.add_argument("--llvm-objdump")
    args = ap.parse_args()
    objdump = find_objdump(args.llvm_objdump)
    stats = scan(args.path, objdump)
    names = demangle(list(stats))
    violations = check(stats, names)
    slc_kernels = sum(1 for e in stats.values() if e["slc"])
    print(f"kernels with loads: {len(stats)}; kernels with slc dlc loads: {slc_kernels}")
    for v in violations:
        print("FAIL", v)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
