"""A header edit must rebuild build/engine/crucible-qwen4 via its -MMD dependency file.

Before this test, the Makefile did not include build/engine/crucible-qwen4.d, so an edit of
engine/runtime/qwen4_dflash2.h gave "No need to remake" and a stale Qwen4 engine.
"""
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROGRAMS = (("build/engine/crucible-qwen4", "engine/engine.hip"),)


def dry_run(tree, target):
    # CONSTRAINT_LIB= drops the grammar library prerequisite (its settings file is FORCE, so it always rebuilds).
    return subprocess.run(["make", "-n", "--no-print-directory", target, "CONSTRAINT_LIB=", "HIPCC=fake-hipcc"],
                          cwd=tree, text=True, capture_output=True, timeout=60)


class EngineDepfileTests(unittest.TestCase):
    def check(self, target, source, header_newer):
        with tempfile.TemporaryDirectory(dir=ROOT / "build" if (ROOT / "build").is_dir() else None) as tmp:
            tree = pathlib.Path(tmp)
            shutil.copy(ROOT / "Makefile", tree / "Makefile")
            for rel in (source, "engine/runtime/dep.h", target):
                (tree / rel).parent.mkdir(parents=True, exist_ok=True)
                (tree / rel).write_text("")
            (tree / (target + ".d")).write_text(f"{target}: {source} engine/runtime/dep.h\n")
            os.utime(tree / "Makefile", (1000, 1000))
            os.utime(tree / source, (1000, 1000))
            os.utime(tree / target, (2000, 2000))
            os.utime(tree / "engine/runtime/dep.h", (3000, 3000) if header_newer else (1000, 1000))
            return dry_run(tree, target)

    def test_header_edit_rebuilds_engine(self):
        for target, source in PROGRAMS:
            with self.subTest(target=target):
                r = self.check(target, source, header_newer=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("fake-hipcc", r.stdout)

    def test_unchanged_header_does_not_rebuild(self):
        for target, source in PROGRAMS:
            with self.subTest(target=target):
                r = self.check(target, source, header_newer=False)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertNotIn("fake-hipcc", r.stdout)


if __name__ == "__main__":
    unittest.main()
