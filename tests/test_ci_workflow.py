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
        self.assertGreaterEqual(len(timeouts), 12)
        for t in timeouts:
            self.assertLessEqual(t, 15, f"job timeout too high: {t}")

    def test_workflow_rust_split_caches_and_gate(self):
        text = WORKFLOW.read_text()
        # Split Rust jobs run in parallel after plan; pytest-tests waits on rust-build only.
        for job in ("rust-build:", "rust-clippy:", "rust-test:", "rust-asan:"):
            self.assertIn(f"\n  {job}\n", text, f"missing split Rust job {job}")
        self.assertIn("needs: [plan, cpp-constraint, rust-build]", text)
        # Gate must require all split Rust jobs, C++ shards, pytest shards, and misc.
        for req in ("CPP_CONSTRAINT", "CPP", "RUST_BUILD", "RUST_CLIPPY", "RUST_TEST", "RUST_ASAN", "TESTS", "MISC"):
            self.assertIn(f'test "${req}" = success', text, f"tests-ok missing required check {req}")
        # Cargo caches must include github.sha (no immutable Cargo.lock-only key) and save only on main.
        cargo_keys = re.findall(r"key:\s+(cargo-[^\n]+)", text)
        self.assertGreaterEqual(len(cargo_keys), 8)
        for key in cargo_keys:
            self.assertIn("${{ github.sha }}", key, f"immutable Cargo cache key: {key}")
        # Every cache/save step must be gated to main (never pollute cache quota from PRs).
        import yaml
        doc = yaml.safe_load(text)
        save_steps = [
            step
            for job in doc["jobs"].values()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("actions/cache/save@")
        ]
        self.assertGreaterEqual(len(save_steps), 8)
        for step in save_steps:
            cond = str(step.get("if", ""))
            self.assertTrue(cond, f"actions/cache/save step missing if: guard: {step}")
            self.assertIn("refs/heads/main", cond, f"cache/save not restricted to main: {cond}")

    def test_workflow_shell_scripts_parse_cleanly(self):
        text = WORKFLOW.read_text()
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        doc = yaml.safe_load(text)
        self.assertIn("jobs", doc)
        for job_name, job in doc["jobs"].items():
            for idx, step in enumerate(job.get("steps", [])):
                script = step.get("run")
                if not script:
                    continue
                r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"bash -n failed in {job_name} step {idx}: {r.stderr}")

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

        # Verify ci.mjs shards packs 100% of nc_build across 8 shards with zero drops.
        r = subprocess.run(
            ["node", str(CI_DIR / "ci.mjs"), "shards", "--timings", str(CI_DIR / "timings-cpp.json"),
             "--count", "8", "--matrix"],
            input="\n".join(nc_build) + "\n",
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        matrix = json.loads(r.stdout)["include"]
        self.assertEqual(len(matrix), 8)
        packed = [f for row in matrix for f in row["files"]]
        self.assertEqual(len(packed), len(set(packed)))
        self.assertEqual(set(packed), set(nc_build))

    def test_pytest_shard_unions_cover_all_test_files(self):
        for folder, timings_name, count in (
            ("tests", "timings-tests.json", 6),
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

    def test_select_py_tracks_imports_and_fails_closed(self):
        # Single test file edit selects only itself (fast narrow PR feedback).
        r0 = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "tests/test_version.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual([ln.strip() for ln in r0.stdout.splitlines() if ln.strip()],
                         ["tests/test_version.py"])

        # Editing tools/crucible_cli/measured.py reaches tests/test_service_config.py without pulling unrelated tests.
        r = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "tools/crucible_cli/measured.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        selected = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        self.assertIn("tests/test_service_config.py", selected)
        self.assertNotIn("tests/test_version.py", selected)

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
            for rel in ("install.sh", "Makefile", "tests/data/sample.txt", "tests/test_version.py", "engine/x.h", "rust/crucible-server/src/lib.rs"):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("v1\n")
            git("add", "-A")
            git("commit", "-q", "-m", "base")

            # 1. Pure Python test module change -> affected.
            git("checkout", "-q", "-b", "pr-py")
            (repo / "tests/test_version.py").write_text("v2\n")
            git("commit", "-qam", "edit py")
            r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                "--triggers", ".ci/full-run.txt"],
                               cwd=repo, capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout.strip(), "affected", r.stderr)

            # 2. Canary: non-import fixture / script / engine / Rust edits MUST trigger full.
            for canary in ("install.sh", "Makefile", "tests/data/sample.txt", "engine/x.h", "rust/crucible-server/src/lib.rs"):
                git("checkout", "-q", "main")
                git("checkout", "-q", "-B", "pr-canary")
                (repo / canary).write_text("broken-canary\n")
                git("commit", "-qam", f"canary {canary}")
                r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                    "--triggers", ".ci/full-run.txt"],
                                   cwd=repo, capture_output=True, text=True, check=True)
                self.assertEqual(r.stdout.strip(), "full", f"canary {canary} was NOT forced to full!")

    def test_ccache_dir_matches_cache_path(self):
        """Every ccache actions/cache step must use the same directory as CCACHE_DIR (no ~/.ccache vs ~/.cache/ccache miss)."""
        text = WORKFLOW.read_text()
        cache_paths = re.findall(r"name:\s+Restore ccache[\s\S]*?path:\s+(\S+)", text)
        ccache_dirs = re.findall(r"CCACHE_DIR:\s+(\S+)", text)
        self.assertGreaterEqual(len(cache_paths), 2)
        self.assertEqual(len(ccache_dirs), len(cache_paths),
                         f"CCACHE_DIR count {len(ccache_dirs)} != ccache cache path count {len(cache_paths)}")
        for path, cdir in zip(cache_paths, ccache_dirs):
            self.assertFalse(path.startswith("~"), f"avoid unexpanded tilde in ccache path: {path}")
            self.assertEqual(path, cdir, f"cache path {path} != CCACHE_DIR {cdir}")

    def test_run_cpp_shard_does_not_head_of_line_block(self):
        """A long test in slot 1 must not block later tests from running in slot 2."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            marker = t / "fast3.done"
            slow = t / "slow.sh"
            slow.write_text(
                f"#!/usr/bin/env bash\n"
                f"for _ in $(seq 1 250); do [ -f '{marker}' ] && exit 0; sleep 0.02; done\n"
                f"echo 'head-of-line blocked: fast3 never ran while slow held slot 1' >&2\n"
                f"exit 1\n"
            )
            slow.chmod(0o755)
            fasts = []
            for i in (1, 2, 3):
                p = t / f"fast{i}.sh"
                body = f"#!/usr/bin/env bash\ntouch '{marker}'\n" if i == 3 else "#!/usr/bin/env bash\nexit 0\n"
                p.write_text(body)
                p.chmod(0o755)
                fasts.append(str(p))
            r = subprocess.run(
                ["bash", str(CI_DIR / "run_cpp_shard.sh"), "2", str(slow), *fasts],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"stdout={r.stdout}\nstderr={r.stderr}")

    def test_run_cpp_shard_writes_junit_xml_parsed_by_ci_timings(self):
        """CPP_JUNIT_XML records per-target wall seconds that ci.mjs timings parses into timings-cpp.json."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a = t / "alpha_test"
            b = t / "beta_test"
            a.write_text("#!/usr/bin/env bash\nsleep 0.05\n")
            b.write_text("#!/usr/bin/env bash\nexit 0\n")
            a.chmod(0o755)
            b.chmod(0o755)
            xml_out = t / "report-cpp-1.xml"
            timings_out = t / "timings-cpp.json"
            env = {**os.environ, "CPP_JUNIT_XML": str(xml_out)}
            r = subprocess.run(
                ["bash", str(CI_DIR / "run_cpp_shard.sh"), "2", str(a), str(b)],
                cwd=ROOT, env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"stdout={r.stdout}\nstderr={r.stderr}")
            self.assertTrue(xml_out.is_file())
            r2 = subprocess.run(
                ["node", str(CI_DIR / "ci.mjs"), "timings", str(xml_out), "--out", str(timings_out)],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            data = json.loads(timings_out.read_text())
            self.assertEqual(data["version"], 1)
            self.assertIn(str(a), data["files"])
            self.assertIn(str(b), data["files"])
            self.assertGreaterEqual(data["files"][str(a)], 0.04)

    def test_pre_push_check_script_is_executable_and_valid_bash(self):
        script = ROOT / "tools/pre_push_check.sh"
        self.assertTrue(script.is_file(), "missing tools/pre_push_check.sh")
        self.assertTrue(os.access(script, os.X_OK), "tools/pre_push_check.sh must be executable")
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
