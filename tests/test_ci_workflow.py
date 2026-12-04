"""Tests for the parallel sharded CI workflow, .ci/ selection triggers, and shard coverage."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/cpu.yml"
CI_DIR = ROOT / ".ci"


class CiWorkflowTests(unittest.TestCase):
    def test_workflow_pins_all_actions_and_sets_timeouts(self):
        text = WORKFLOW.read_text()
        refs = re.findall(r"uses:\s+(\S+)", text)
        self.assertGreater(len(refs), 5)
        for ref in refs:
            self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$", f"unpinned action: {ref}")
        # Every job has an explicit timeout-minutes <= 15.
        timeouts = [int(m) for m in re.findall(r"timeout-minutes:\s+(\d+)", text)]
        self.assertGreaterEqual(len(timeouts), 7)
        for t in timeouts:
            self.assertLessEqual(t, 15, f"job timeout too high: {t}")

    def test_cpp_shard_union_covers_all_cpu_tests_without_duplicates(self):
        def make_list(target):
            r = subprocess.run(["make", "-s", target], cwd=ROOT, capture_output=True, text=True, check=True)
            return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]

        c_build = make_list("print-constraint-build")
        c_run = make_list("print-constraint-run")
        nc_build = make_list("print-cpp-non-constraint-build")
        nc_run = make_list("print-cpp-non-constraint-run")
        self.assertEqual(set(c_build) & set(nc_build), set())
        self.assertEqual(set(c_run) & set(nc_run), set())
        self.assertIn("build/tests/constraint_text_check", c_build)
        self.assertIn("build/tests/constraint_property_test", c_build)
        self.assertIn("build/tests/draft_vocab_test", nc_build)

        # Verify ci.mjs shards packs 100% of nc_build across 4 shards with zero drops.
        r = subprocess.run(
            ["node", str(CI_DIR / "ci.mjs"), "shards", "--timings", str(CI_DIR / "timings-cpp.json"),
             "--count", "4", "--matrix"],
            input="\n".join(nc_build) + "\n",
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        matrix = json.loads(r.stdout)["include"]
        self.assertEqual(len(matrix), 4)
        packed = [f for row in matrix for f in row["files"]]
        self.assertEqual(len(packed), len(set(packed)))
        self.assertEqual(set(packed), set(nc_build))

    def test_pytest_shard_unions_cover_all_test_files(self):
        for folder, timings_name, count in (
            ("tests", "timings-tests.json", 3),
            ("server/tests", "timings-server.json", 2),
        ):
            files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).glob("test_*.py"))
            r = subprocess.run(
                ["node", str(CI_DIR / "ci.mjs"), "shards", "--timings", str(CI_DIR / timings_name),
                 "--count", str(count), "--matrix"],
                input="\n".join(files) + "\n",
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            matrix = json.loads(r.stdout)["include"]
            packed = [f for row in matrix for f in row["files"]]
            self.assertEqual(len(packed), len(set(packed)))
            self.assertEqual(set(packed), set(files))

    def test_select_py_tracks_server_imports_and_fails_closed(self):
        # Single test file edit selects only itself (fast narrow PR feedback).
        r0 = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "server/tests/test_qwen4_format.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual([ln.strip() for ln in r0.stdout.splitlines() if ln.strip()],
                         ["server/tests/test_qwen4_format.py"])

        # Editing server/qwen4_format.py reaches server/tests/test_qwen4_format.py without pulling unrelated install tests.
        r = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "server/qwen4_format.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        selected = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        self.assertIn("server/tests/test_qwen4_format.py", selected)
        self.assertNotIn("tests/test_install_sh.py", selected)

        # Non-Python or unreferenced file fails closed to FULL.
        r2 = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "install.sh"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual(r2.stdout.strip(), "FULL")

    def test_full_run_triggers_catch_canary_non_import_paths(self):
        """Prove that breaking non-import paths (fixtures, install.sh, Makefile, engine) forces full CI."""
        email = "t" + chr(64) + "example.invalid"
        env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": email,
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": email}
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            def git(*args):
                subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True)
            git("init", "-q", "-b", "main")
            (repo / ".ci").mkdir()
            (repo / ".ci/full-run.txt").write_text((CI_DIR / "full-run.txt").read_text())
            for rel in ("install.sh", "Makefile", "tests/data/sample.txt", "server/qwen4_detector.py", "engine/x.h"):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("v1\n")
            git("add", "-A")
            git("commit", "-q", "-m", "base")

            # 1. Pure Python server module change -> affected.
            git("checkout", "-q", "-b", "pr-py")
            (repo / "server/qwen4_detector.py").write_text("v2\n")
            git("commit", "-qam", "edit py")
            r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                "--triggers", ".ci/full-run.txt"],
                               cwd=repo, capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout.strip(), "affected", r.stderr)

            # 2. Canary: non-import fixture / script / engine edits MUST trigger full.
            for canary in ("install.sh", "Makefile", "tests/data/sample.txt", "engine/x.h"):
                git("checkout", "-q", "main")
                git("checkout", "-q", "-B", "pr-canary")
                (repo / canary).write_text("broken-canary\n")
                git("commit", "-qam", f"canary {canary}")
                r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                    "--triggers", ".ci/full-run.txt"],
                                   cwd=repo, capture_output=True, text=True, check=True)
                self.assertEqual(r.stdout.strip(), "full", f"canary {canary} was NOT forced to full!")


if __name__ == "__main__":
    unittest.main()
