"""CPU + gfx1151 ISA regression tests for GDN Hadamard output rounding on Qwen4 and Flash-Next.

On Qwen4 (QWEN4_MODEL_TARGET=1), GdnVerifyKernel branches at runtime on `a.suh_out`:
FP8+BF16 leaves `suh_out == nullptr`, while EXL3 sets `suh_out != nullptr` and computes
`d[i] = __float2half(v[i] * kHadNorm)` for i = 0..3.

When each branch stores four scalar `__half` elements separately, LLVM's tail-merging
sinks `d[3]`'s `__float2half` into the post-join block. That splits `d[3]` in the EXL3
branch into `v_mul_f32(v[3], 0x3db504f3)` + `v_cvt_f16_f32` (double rounding), while
`d[0..2]` and all four elements of GdnKernel fuse into `v_fma_mix{lo,hi}_f16` (single
rounding). That 1-ULP difference broke bitwise parity between default Qwen4 EXL3 runs
(GdnVerifyKernel) and CRUCIBLE_SPEC_SPAN=13 runs (GdnKernel).
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HAD_NORM_HEX = "0x3db504f3"
HAD_NORM_F32 = np.float32(struct.unpack("<f", bytes.fromhex("3db504f3")[::-1])[0])


def _find_hipcc() -> tuple[Path, Path] | None:
    """Return (hipcc, rocm_path) if an offline gfx1151 hipcc toolchain is installed."""
    candidates = []
    if os.environ.get("ROCM_PATH"):
        p = Path(os.environ["ROCM_PATH"])
        candidates.append((p / "bin/hipcc", p))
    rocm_default = Path("/opt/rocm")
    candidates.append((rocm_default / "bin/hipcc", rocm_default))
    which = shutil.which("hipcc")
    if which:
        hp = Path(which).resolve()
        candidates.append((hp, hp.parent.parent))
    for hipcc, rocm_path in candidates:
        if hipcc.is_file() and os.access(hipcc, os.X_OK):
            return hipcc, rocm_path
    return None


def test_khadnorm_double_rounding_differs_from_single_rounding():
    """Verify the IEEE-754 mechanism: round_f16(round_f32(v * kHadNorm)) != round_f16(v * kHadNorm)."""
    # Exact binary32 witness where v * kHadNorm sits inside the double-rounding halfway window:
    # single rounding (v_fma_mix_f16, exact product rounded once to binary16) != double rounding
    # (v_mul_f32 to binary32, then v_cvt_f16_f32 to binary16).
    k_f64 = float(HAD_NORM_F32)
    witnesses = []
    # Scan near binary16 midpoint multiples of 1 / kHadNorm to find deterministic witnesses.
    for mant in range(1024, 2048):
        # Midpoint between two adjacent binary16 values in [1.0, 2.0): (mant + 0.5) * 2^-10
        mid = (mant + 0.5) * (2.0**-10)
        base = np.float32(mid / k_f64)
        base_u = int(base.view(np.uint32))
        for delta in (-2, -1, 0, 1, 2):
            v = np.uint32(base_u + delta).view(np.float32)
            exact_prod = float(v) * k_f64
            single_f16 = np.float16(exact_prod)
            double_f16 = np.float16(np.float32(v * HAD_NORM_F32))
            if int(single_f16.view(np.uint16)) != int(double_f16.view(np.uint16)):
                witnesses.append((v, single_f16, double_f16))
                break
        if len(witnesses) >= 4:
            break
    assert len(witnesses) >= 4, "expected IEEE-754 double-rounding witnesses for kHadNorm"


def _compile_gdn_verify_asm(tmp_path: Path, qwen4: bool, *, split: bool = False) -> str:
    found = _find_hipcc()
    if found is None:
        pytest.skip("hipcc toolchain not installed on this host")
    hipcc, rocm_path = found
    src = tmp_path / ("gdn_verify_qwen4.hip" if qwen4 else "gdn_verify_fn.hip")
    asm = tmp_path / ("gdn_verify_qwen4.s" if qwen4 else "gdn_verify_fn.s")
    define = "#define QWEN4_MODEL_TARGET 1\n" if qwen4 else ""
    if split:
        kernels = "".join(
            f"template __global__ void GdnVerifySplitKernel<{rows}, 4, false, {args}, {state}>("
            f"{args}, GdnSplitScratch);\n"
            for rows, args in [(8, "GdnArgs"), (16, "GdnSpanArgs")]
            for state in ["float", "uint16_t"]
        ) + "".join(
            f"template __global__ void GdnVerifyHeadKernel<{rows}, 4, false, {args}, {state}>({args});\n"
            for rows, args in [(8, "PackedStateArgs<GdnArgs, kMaxStreams>"), (16, "GdnSpanPackedArgs")]
            for state in ["float", "uint16_t"]
        )
    else:
        kernels = (
            "template __global__ void GdnVerifyKernel<4, false, GdnArgs, 0, 2, float>(GdnArgs);\n"
            "template __global__ void GdnVerifyKernel<4, false, PackedStateArgs<GdnArgs, kMaxStreams>, 0, 2, float>("
            "PackedStateArgs<GdnArgs, kMaxStreams>);\n"
            "template __global__ void GdnVerifyKernel<4, false, GdnArgs, 0, 2, uint16_t>(GdnArgs);\n"
        )
    src.write_text(
        define
        + ('#include "engine/layers/gdn_verify_split.h"\n' if split else '#include "engine/layers/gdn_verify.h"\n')
        + "namespace crucible {\n"
        + kernels
        + "}\n"
    )
    cmd = [
        str(hipcc),
        f"--rocm-path={rocm_path}",
        "--offload-arch=gfx1151",
        "-O3",
        "-std=c++20",
        "-S",
        "--cuda-device-only",
        f"-I{ROOT}",
        str(src),
        "-o",
        str(asm),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    assert res.returncode == 0, f"hipcc failed:\n{res.stderr}"
    return asm.read_text()


def _split_kernel_bodies(asm_text: str, kernel: str = "GdnVerifyKernel") -> dict[str, list[str]]:
    bodies: dict[str, list[str]] = {}
    current: str | None = None
    for line in asm_text.splitlines():
        m = re.match(rf"^(_ZN8crucible{len(kernel)}{kernel}[^:]+):", line)
        if m:
            current = m.group(1)
            bodies[current] = []
            continue
        if current is not None:
            if line.strip().startswith(".amdhsa_kernel "):
                current = None
            else:
                bodies[current].append(line)
    return bodies


def _count_khad_muls_and_mixes(lines: list[str]) -> tuple[list[str], int]:
    """Count FP32 kHadNorm multiplies and fused v_fma_mix*_f16 kHadNorm instructions.

    GdnVerifyKernel uses 1/sqrt(128) (0x3db504f3) once in FP32 to scale L.q[r][j]
    (line 373), so exactly 1 v_mul_f32 with 0x3db504f3 is expected. Any additional
    v_mul_f32 with 0x3db504f3 means the EXL3 output tail split __float2half(v[i] * kHadNorm)
    into double-rounded v_mul_f32 + v_cvt_f16_f32.
    """
    muls = [ln.strip() for ln in lines if "v_mul_f32" in ln and HAD_NORM_HEX in ln]
    khad_sregs: set[str] = set()
    mix_hits = 0
    for ln in lines:
        m = re.search(r"s_mov_b32\s+(s\d+),\s*" + HAD_NORM_HEX, ln)
        if m:
            khad_sregs.add(m.group(1))
        if "v_fma_mix" in ln and "_f16" in ln and (
            HAD_NORM_HEX in ln or any(re.search(rf"\b{sr}\b", ln) for sr in khad_sregs)
        ):
            mix_hits += 1
    return muls, mix_hits


@pytest.mark.parametrize("qwen4", [False, True], ids=["flashnext", "qwen4"])
def test_split_verify_fuses_output_without_scratch(tmp_path: Path, qwen4: bool):
    asm = _compile_gdn_verify_asm(tmp_path, qwen4, split=True)
    solo = _split_kernel_bodies(asm, "GdnVerifySplitKernel")
    packed = _split_kernel_bodies(asm, "GdnVerifyHeadKernel")
    assert len(solo) == len(packed) == 4  # Two row limits, FP32 and BF16 state.
    for sym, lines in (solo | packed).items():
        # LLVM can duplicate the query-scale multiply when it unrolls row preparation.
        # The output loop must fuse all four stores for each copy of its body.
        _, mixes = _count_khad_muls_and_mixes(lines)
        assert mixes >= 4 and mixes % 4 == 0, (sym, mixes)
        descriptor = asm.split(".amdhsa_kernel " + sym, 1)[1].split(".end_amdhsa_kernel", 1)[0]
        assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", descriptor), sym


def test_qwen4_gdn_verify_fuses_all_four_khadnorm_outputs(tmp_path: Path):
    """Every Qwen4 GdnVerifyKernel instantiation must fuse all 4 v[i]*kHadNorm stores (zero tail v_mul_f32)."""
    asm_text = _compile_gdn_verify_asm(tmp_path, qwen4=True)
    bodies = _split_kernel_bodies(asm_text)
    assert len(bodies) == 3, f"expected 3 GdnVerifyKernel instantiations, got {list(bodies)}"

    for sym, lines in bodies.items():
        muls, mix_hits = _count_khad_muls_and_mixes(lines)
        assert len(muls) == 1, (
            f"{sym} expected exactly 1 FP32 1/sqrt(128) multiply (L.q scale), got {len(muls)}: {muls}"
        )
        assert mix_hits >= 8, (
            f"{sym} expected >=8 fused v_fma_mix*_f16 instructions for kHadNorm (4 lanes x 2 rows), got {mix_hits}"
        )


def test_flashnext_gdn_verify_keeps_fused_khadnorm_outputs(tmp_path: Path):
    """Flash-Next GdnVerifyKernel keeps zero double-rounded kHadNorm multiplies in its output tail."""
    asm_text = _compile_gdn_verify_asm(tmp_path, qwen4=False)
    bodies = _split_kernel_bodies(asm_text)
    assert len(bodies) == 3, f"expected 3 Flash-Next GdnVerifyKernel instantiations, got {list(bodies)}"
    for sym, lines in bodies.items():
        muls, mix_hits = _count_khad_muls_and_mixes(lines)
        assert len(muls) == 1, (
            f"{sym} expected exactly 1 FP32 1/sqrt(128) multiply (L.q scale), got {len(muls)}: {muls}"
        )
        assert mix_hits >= 8, (
            f"{sym} expected >=8 fused v_fma_mix*_f16 instructions for kHadNorm, got {mix_hits}"
        )
