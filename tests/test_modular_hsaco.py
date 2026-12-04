"""Unit tests for tools/check_modular_hsaco.py (modular HIP ODR/fatbin duplicate-symbol guard)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_modular_hsaco as hsaco  # noqa: E402


class ModularHsacoTests(unittest.TestCase):
    def test_disjoint_tus_have_zero_duplicates(self):
        tu_map = {
            "engine.hip.o": {"_ZN8crucible11EmbedKernelEPKtPKiPfi"},
            "hc_kernels_tu.hip.o": {"_ZN8crucible10HcW2KernelILi4EEEvv"},
            "qsa_kernels_tu.hip.o": {"_ZN8crucible13QsaPrepKernelILb0EEEvv"},
        }
        self.assertEqual(hsaco.find_duplicates(tu_map), {})

    def test_detects_odr_duplicate_across_tus(self):
        tu_map = {
            "engine.hip.o": {"_ZN8crucible13QsaPrepKernelEv", "_ZN8crucible11EmbedKernelEv"},
            "qsa_kernels_tu.hip.o": {"_ZN8crucible13QsaPrepKernelEv"},
        }
        dups = hsaco.find_duplicates(tu_map)
        self.assertEqual(
            dups,
            {"_ZN8crucible13QsaPrepKernelEv": ["engine.hip.o", "qsa_kernels_tu.hip.o"]},
        )

    def test_parse_llvm_nm_kernels_extracts_defined_kd_only(self):
        sample = "\n".join([
            "0000000000001000 T _ZN8crucible11EmbedKernelEv",
            "0000000000002000 R _ZN8crucible11EmbedKernelEv.kd",
            "                 U _ZN8crucible12OtherKernelEv.kd",
            "0000000000003000 r _ZN8crucible10HcW2KernelEv.kd",
            "0000000000004000 D g_lookahead",
        ])
        self.assertEqual(
            hsaco.parse_llvm_nm_kernels(sample),
            {"_ZN8crucible11EmbedKernelEv", "_ZN8crucible10HcW2KernelEv"},
        )


if __name__ == "__main__":
    unittest.main()
