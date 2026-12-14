"""Verify source-build copy across installer and CLI references ROCm 10.2+ with no retired ROCm 7.2.4 wording."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("install.sh", "tools/crucible_cli/steps.py", "tools/crucible_cli/update.py", "tools/release_make.sh")


class BuildMinutesTextTest(unittest.TestCase):
    def test_source_build_messages_reference_rocm_10_2_plus_not_7_2_4(self):
        seen = 0
        for rel in FILES:
            for n, line in enumerate((ROOT / rel).read_text().splitlines(), 1):
                self.assertNotIn("ROCm 7.2.4", line, f"{rel}:{n}")
                if "ROCm 10.2+ compiler" in line:
                    seen += 1
        self.assertEqual(seen, 5, "the five source-build compiler messages")


if __name__ == "__main__":
    unittest.main()
