"""Checks for the offline NemoChonk full-k54 EXL3 trunk calibration tools."""
from pathlib import Path
import ast
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NemochonkTrunkToolsTests(unittest.TestCase):
    def test_windows_script_pins_canonical_digests(self):
        path = ROOT / "tools/nemochonk_trunk_windows.py"
        src = path.read_text()
        ast.parse(src, filename=str(path))
        pack_src = (ROOT / "engine/model/nemochonk/trunk_pack.h").read_text()
        cal_match = re.search(r'kCalibration\s*=\s*"([0-9a-f]{64})"', pack_src)
        self.assertIsNotNone(cal_match)
        win_match = re.search(r'WINDOWS_SHA256\s*=\s*"([0-9a-f]{64})"', src)
        self.assertIsNotNone(win_match)
        self.assertEqual(win_match.group(1), cal_match.group(1))
        self.assertIn("SEED = 463", src)
        self.assertIn("--limit-rate", src)
        self.assertIn(".part", src)

    def test_capture_macro_stays_off_switch_ratchet_and_opt_in(self):
        forward = (ROOT / "engine/model/nemochonk/forward.h").read_text()
        self.assertIn("#ifdef NEMOCHONK_TRUNK_CAPTURE", forward)
        self.assertNotIn("CRUCIBLE_NEMO_CAPTURE", forward)
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("add_executable(nemochonk_trunk_pack EXCLUDE_FROM_ALL", cmake)
        self.assertIn("foreach(tool IN ITEMS capture encode)", cmake)

    def test_encode_and_pack_fail_closed_invariants(self):
        enc = (ROOT / "tools/nemochonk_trunk_encode.hip").read_text()
        # H1: refuse partial/stale single-arm complete markers and verify all 3 triad sizes.
        self.assertIn('!fs::exists(raw4 / "complete") && !fs::exists(raw5 / "complete")', enc)
        self.assertIn("fs::file_size(sp) == want_suh", enc)
        self.assertIn("fs::file_size(vp) == want_svh", enc)
        self.assertIn('out_root / "provenance"', enc)
        # M2: pilot capture uses distinct marker.
        cap = (ROOT / "tools/nemochonk_trunk_capture.hip").read_text()
        self.assertIn('hex + ":pilot"', cap)
        self.assertIn('unsetenv("CRUCIBLE_ABLATE_MODE")', cap)
        # M1: pack validates all raw markers and sizes before opening any tmp output file.
        pack = (ROOT / "tools/nemochonk_trunk_pack.cc").read_text()
        self.assertLess(pack.index("missing verified beam-64"), pack.index("std::ofstream out(tmp_file"))
        self.assertIn("fs::rename(tmp_file, dir / kFile)", pack)
        # Atomic WriteFile in common header.
        common = (ROOT / "tools/nemochonk_trunk_common.h").read_text()
        self.assertIn("fs::rename(tmp, path)", common)

    def test_readme_documents_prebuilt_and_local_build(self):
        readme = (ROOT / "engine/model/nemochonk/README.md").read_text()
        self.assertIn("jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54", readme)
        self.assertIn("nemochonk_trunk_windows.py", readme)
        self.assertIn("nemochonk_trunk_capture", readme)
        self.assertIn("nemochonk_trunk_encode", readme)
        self.assertIn("nemochonk_trunk_pack", readme)


if __name__ == "__main__":
    unittest.main()
