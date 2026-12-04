"""Regression check: 512-thread MoE plan/unique kernels must launch with 512 threads, never kExperts.

PrefillMoeFxPlanKernel calls PrefillBlockScan512 (which sums all 16 warp slots scan[0..15]), and
PrefillMoePlanKernel / MoeRowsUniqueKernel carry __launch_bounds__(512) while guarding e < kExperts.
Launching them with kExperts (256 threads on Qwen4) leaves scan[8..15] uninitialized in single-TU
builds (make qwen4-engine) and causes a GPU page fault on the first EXL3 prefill.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_512 = ("PrefillMoeFxPlanKernel", "PrefillMoePlanKernel", "MoeRowsUniqueKernel")
FILES = (
    "engine/runtime/prefill_engine.inc",
    "engine/engine.hip",
    "engine/layers/prefill_moe.h",
    "engine/layers/decode_moe_narrow_tu.hip",
)


def test_512_thread_moe_kernels_never_launch_with_kexperts():
    for rel in FILES:
        text = (ROOT / rel).read_text()
        for kernel in LAUNCH_512:
            for match in re.finditer(rf"\b{kernel}\s*<<<([^>]+)>>>", text):
                args = [a.strip() for a in match.group(1).split(",")]
                assert len(args) >= 2, f"{rel}: malformed launch {match.group(0)}"
                assert args[1] == "512", (
                    f"{rel}: {kernel} must launch with 512 threads, got {args[1]!r} in {match.group(0)}"
                )
