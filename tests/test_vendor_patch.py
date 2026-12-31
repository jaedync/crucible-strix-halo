"""Local patches of vendored files (tools/vendor_patch.py): stacked patches, and one patch list in three build systems."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "third_party/patches/xgrammar"
_NAME = re.compile(r"\b\d{4}-[a-z0-9-]+\.patch\b")


def _patch(old: str, new: str) -> str:
    return f"About.\n\n--- a/x.cc\n+++ b/x.cc\n@@ -1,1 +1,1 @@\n-{old}\n+{new}\n"


def _run(folder: Path, *patches: str) -> subprocess.CompletedProcess[str]:
    names = []
    for index, text in enumerate(patches):
        names.append(folder / f"{index}.patch")
        names[-1].write_text(text)
    (folder / "x.cc").write_text("one\n")
    return subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools/vendor_patch.py"), str(folder / "x.cc"), *map(str, names),
         str(folder / "out.cc"), "--path", "x.cc"],
        capture_output=True, text=True, check=False,
    )


class StackedPatches(unittest.TestCase):
    def test_a_patch_applies_to_the_result_of_the_patch_before_it(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            result = _run(folder, _patch("one", "two"), _patch("two", "three"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((folder / "out.cc").read_text(), "three\n")

    def test_a_patch_that_does_not_fit_stops_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            result = _run(folder, _patch("one", "two"), _patch("one", "three"))
            self.assertEqual(result.returncode, 1)
            self.assertIn("1.patch: hunk at old line 1", result.stderr)
            self.assertFalse((folder / "out.cc").exists())


class PatchLists(unittest.TestCase):
    """A patch that one build system misses, or takes in another order, gives a different grammar library."""

    @staticmethod
    def _makefile() -> dict[str, list[str]]:
        text = (ROOT / "Makefile").read_text()
        return {f"{m[1]}.cc": _NAME.findall(m[2]) for m in re.finditer(r"^XGR_PATCH_(\w+) := (.*)$", text, re.M)}

    @staticmethod
    def _cmake() -> dict[str, list[str]]:
        text = (ROOT / "CMakeLists.txt").read_text()
        return {m[1]: _NAME.findall(m[2]) for m in re.finditer(r"^patch_xgrammar\((\w+\.cc)([^)]*)\)", text, re.M)}

    @staticmethod
    def _cargo() -> dict[str, list[str]]:
        text = (ROOT / "rust/crucible-ffi/build.rs").read_text()
        table = text[text.index("const XGR_PATCHES"):]
        table = table[:table.index("];\n")]
        return {m[1]: _NAME.findall(m[2]) for m in re.finditer(r'"(\w+\.cc)",\s*&\[([^\]]*)\]', table)}

    def test_the_three_build_systems_apply_the_same_patches(self) -> None:
        lists = self._makefile()
        self.assertEqual(self._cmake(), lists)
        self.assertEqual(self._cargo(), lists)
        used = sorted(patch for patches in lists.values() for patch in patches)
        self.assertEqual(used, sorted(path.name for path in PATCHES.glob("*.patch")))

    def test_each_file_takes_its_patches_in_numeric_order(self) -> None:
        for source, patches in self._makefile().items():
            self.assertEqual(patches, sorted(patches), source)
            for patch in patches:
                self.assertIn(f"+++ b/third_party/xgrammar/cpp/{source}\n", (PATCHES / patch).read_text())


if __name__ == "__main__":
    unittest.main()
