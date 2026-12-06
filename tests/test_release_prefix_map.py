"""Release binary path-stripping and RPATH controls (L2: -ffile-prefix-map, CRUCIBLE_EMBED_RPATH)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")
CMAKE = shutil.which("cmake")
STRINGS = shutil.which("strings")


class ReleasePrefixMapTest(unittest.TestCase):
    @unittest.skipUnless(MAKE, "needs make")
    def test_makefile_engine_and_qwen4_recipes_pass_file_prefix_map(self):
        expected = f"-ffile-prefix-map={ROOT.resolve()}=."
        for target in ("build/engine/crucible.mono", "build/engine/crucible-qwen4", "build/engine/runtime/addon_pipeline.o"):
            with self.subTest(target=target):
                run = subprocess.run(
                    [MAKE, "-n", "-B", "--no-print-directory", "-C", str(ROOT), target],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(expected, run.stdout)

    def test_cmake_lists_sets_prefix_map_and_optional_rpath(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.", text)
        self.assertIn("-ffile-prefix-map=${CMAKE_BINARY_DIR}=build", text)
        self.assertIn("-ffile-prefix-map=${ROCM_PATH}=/opt/rocm", text)
        self.assertIn("option(CRUCIBLE_EMBED_RPATH", text)

    @unittest.skipUnless(CMAKE and STRINGS and shutil.which("g++"), "needs cmake, g++, and strings")
    def test_cmake_host_object_has_no_source_or_build_path_and_can_omit_rpath(self):
        with tempfile.TemporaryDirectory(prefix="crucible-prefix-map-") as tmp:
            bdir = Path(tmp) / "priv-build-dir"
            cfg = subprocess.run(
                [
                    CMAKE,
                    "-S",
                    str(ROOT),
                    "-B",
                    str(bdir),
                    "-DCRUCIBLE_EMBED_RPATH=OFF",
                    "-DROCM_PATH=/tmp/private-rocm-dir",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(cfg.returncode, 0, cfg.stdout + cfg.stderr)
            bld = subprocess.run(
                [CMAKE, "--build", str(bdir), "--target", "crucible_host", "-j", "2"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(bld.returncode, 0, bld.stdout + bld.stderr)
            lib = bdir / "libcrucible_host.a"
            self.assertTrue(lib.is_file(), f"missing {lib}")
            raw = subprocess.check_output([STRINGS, str(lib)], text=True)
            self.assertNotIn(str(ROOT.resolve()), raw)
            self.assertNotIn(str(bdir.resolve()), raw)
            # Check generated link rule omits -Wl,-rpath when CRUCIBLE_EMBED_RPATH=OFF.
            build_files = [p.read_text(errors="replace") for p in bdir.rglob("build.make")] + [
                p.read_text(errors="replace") for p in bdir.rglob("build.ninja")
            ]
            combined = "\n".join(build_files)
            self.assertIn("-ffile-prefix-map=", combined)
            self.assertNotIn("-Wl,-rpath,/tmp/private-rocm-dir/lib", combined)


if __name__ == "__main__":
    unittest.main()
