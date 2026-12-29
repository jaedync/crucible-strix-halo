"""Tests for the parallel sharded CI workflow, .ci/ selection triggers, and shard coverage."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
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
        # Split Rust jobs run in parallel after plan; pytest-tests waits on rust-build only (never blocked on cpp-constraint).
        for job in ("rust-build:", "rust-clippy:", "rust-test:", "rust-asan:"):
            self.assertIn(f"\n  {job}\n", text, f"missing split Rust job {job}")
        self.assertIn("needs: [plan, rust-build]", text)
        # Gate must require all split Rust jobs, C++ shards, pytest shards, and misc.
        for req in ("CPP_CONSTRAINT", "CPP", "RUST_BUILD", "RUST_CLIPPY", "RUST_TEST", "RUST_ASAN", "TESTS", "MISC"):
            self.assertIn(f'test "${req}" = success', text, f"tests-ok missing required check {req}")
        import yaml
        doc = yaml.safe_load(text)
        jobs = doc["jobs"]
        main = "github.ref == 'refs/heads/main'"
        platform = "${{ runner.os }}-${{ runner.arch }}-"
        registry = "cargo-registry-v1-" + platform + "${{ hashFiles('rust/Cargo.lock') }}"
        registry_paths = ["~/.cargo/registry/index", "~/.cargo/registry/cache", "~/.cargo/git/db"]
        for key in re.findall(r"key:\s+(cargo-[^\n]+)", text):
            self.assertNotIn("${{ github.sha }}", key)
        for kind in ("build", "clippy", "test", "asan"):
            steps = jobs[f"rust-{kind}"]["steps"]
            by_id = {s["id"]: s for s in steps if "id" in s}
            install = next(s for s in steps if "bash .ci/apt_install.sh" in s.get("run", ""))
            self.assertIn("lld", install["run"].split())
            probe = by_id["rustc"]
            self.assertLess(steps.index(install), steps.index(probe))
            for part in ("rustc -vV", "ld.lld", "sha256sum", "hash=", "GITHUB_OUTPUT"):
                self.assertIn(part, probe["run"])
            run = next(s["run"] for s in steps if "cargo fetch" in s.get("run", ""))
            self.assertRegex(run, r"if command -v ld\.lld[^\n]*; then\s+export RUSTFLAGS=.*-C link-arg=-fuse-ld=lld")
            self.assertLess(run.index("-fuse-ld=lld"), run.index("cargo fetch"))

            target = "rust/target-asan" if kind == "asan" else "rust/target"
            prefix = f"cargo-target-{kind}-v4-" + platform + "${{ steps.rustc.outputs.hash }}-"
            key = prefix + "${{ hashFiles('rust/Cargo.lock', 'rust/Cargo.toml') }}"
            caches = (("cargo-registry", registry, registry_paths), ("cargo-cache", key, [target]))
            for cache_id, cache_key, paths in caches:
                restore = by_id[cache_id]
                self.assertTrue(restore["uses"].startswith("actions/cache/restore@"))
                self.assertEqual(restore["with"]["key"], cache_key)
                self.assertEqual(restore["with"]["path"].splitlines(), paths)
                saves = [s for s in steps if s.get("uses", "").startswith("actions/cache/save@")
                         and s["with"]["path"].splitlines() == paths]
                if cache_id == "cargo-registry" and kind != "build":
                    self.assertEqual(saves, [])
                    continue
                self.assertEqual(len(saves), 1)
                self.assertEqual(saves[0]["with"]["key"], cache_key)
                guard = f"{main} && steps.{cache_id}.outputs.cache-hit != 'true'"
                self.assertEqual(saves[0]["if"], guard)
                if cache_id == "cargo-cache":
                    self.assertEqual(restore["with"]["restore-keys"].strip(), prefix)
                    prune = next(s for s in steps if "cargo clean" in s.get("run", ""))
                    self.assertLess(steps.index(prune), steps.index(saves[0]))
                    self.assertEqual(prune["if"], guard)
                    self.assertIn("-p crucible-ffi -p crucible-chat -p crucible-server", prune["run"])
                    if kind == "asan":
                        self.assertIn('CARGO_TARGET_DIR="$PWD/rust/target-asan"', prune["run"])

        for name in ("cpp-constraint", "cpp", "rust-test", "rust-asan"):
            steps = jobs[name]["steps"]
            build = next(s for s in steps if s.get("id") == "build")
            self.assertIn("ccache --print-stats", build["run"])
            self.assertIn('[ -n "${GITHUB_OUTPUT:-}" ]', build["run"])
            save = next(s for s in steps if s.get("name") == "Save ccache")
            self.assertEqual(save["if"], f"{main} && steps.ccache.outputs.cache-hit != 'true' && "
                                         "steps.build.outputs.ccache_has_misses == 'true'")
        # Every cache/save step must be gated to main (never pollute cache quota from PRs).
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

    def test_ccache_save_gating_emits_misses_flag(self):
        import yaml
        steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["cpp"]["steps"]
        run = next(s["run"] for s in steps if "Build and run C++ shard" in s.get("name", ""))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "make").write_text("#!/bin/sh\necho build/tests/other_test\n")
            (root / "ccache").write_text(
                '#!/bin/sh\nif [ "$1" = --print-stats ]; then printf "cache_miss\\t%s\\n" "$MISSES"; fi\n'
            )
            for tool in ("ccache", "make"):
                (root / tool).chmod(0o755)
            for misses, flag in (("0", "false"), ("3", "true")):
                with self.subTest(misses=misses):
                    output = root / f"outputs-{misses}"
                    output.touch()
                    env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", CCACHE_DIR=str(root / "cache"),
                               SANITIZERS="", SHARD_FILES='["build/tests/build_only"]', MISSES=misses,
                               GITHUB_OUTPUT=str(output))
                    subprocess.run(["bash", "-euo", "pipefail", "-c", run], cwd=ROOT, env=env,
                                   capture_output=True, text=True, check=True)
                    self.assertEqual(output.read_text().splitlines(),
                                     [f"ccache_misses={misses}", f"ccache_has_misses={flag}"])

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
        # Constraint-free NemoChonk CPU tests belong in the sharded cpp matrix, not the unsharded cpp-constraint job.
        for plain in (
            "build/tests/nemochonk/test_loader",
            "build/tests/nemochonk/test_routed_grouped_moe",
            "build/tests/nemochonk/test_kld_long",
            "build/tests/nemochonk/test_trunk",
        ):
            self.assertIn(plain, nc_build)
            self.assertNotIn(plain, c_build)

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
        """Prove that breaking global non-import paths (Makefile, VERSION, Cargo.toml, engine, fixtures) forces full CI."""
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
            for rel in (
                "install.sh", "Makefile", "VERSION", "rust/Cargo.toml",
                "tests/data/sample.txt", "tests/fake_batch_engine.py",
                "tests/test_version.py", "engine/x.h", "docs/ARCHITECTURE.md",
            ):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("v1\n")
            git("add", "-A")
            git("commit", "-q", "-m", "base")

            # 1. Domain-narrowable edits (Python test, install.sh, docs) pass ci.mjs select into plan_pr.py.
            for narrow in ("tests/test_version.py", "install.sh", "docs/ARCHITECTURE.md"):
                git("checkout", "-q", "main")
                git("checkout", "-q", "-B", "pr-narrow")
                (repo / narrow).write_text("v2\n")
                git("commit", "-qam", f"edit {narrow}")
                r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                    "--triggers", ".ci/full-run.txt"],
                                   cwd=repo, capture_output=True, text=True, check=True)
                self.assertEqual(r.stdout.strip(), "affected", f"{narrow}: {r.stderr}")

            # 2. Canary: global triggers (Makefile, VERSION, Cargo.toml, data, fake_batch_engine, engine) MUST force full.
            for canary in ("Makefile", "VERSION", "rust/Cargo.toml", "tests/data/sample.txt",
                           "tests/fake_batch_engine.py", "engine/x.h"):
                git("checkout", "-q", "main")
                git("checkout", "-q", "-B", "pr-canary")
                (repo / canary).write_text("broken-canary\n")
                git("commit", "-qam", f"canary {canary}")
                r = subprocess.run(["node", str(CI_DIR / "ci.mjs"), "select", "--base", "main",
                                    "--triggers", ".ci/full-run.txt"],
                                   cwd=repo, capture_output=True, text=True, check=True)
                self.assertEqual(r.stdout.strip(), "full", f"canary {canary} was NOT forced to full!")

    @classmethod
    def _plan_mod(cls):
        if not hasattr(cls, "_cached_plan_mod"):
            import importlib.util
            spec = importlib.util.spec_from_file_location("ci_plan_pr", CI_DIR / "plan_pr.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls._cached_plan_mod = mod
        return cls._cached_plan_mod

    def _run_plan_pr(self, event, changed=(), deleted=()):
        entries = [{"status": "M", "path": p} for p in changed]
        entries.extend({"status": "D", "path": p} for p in deleted)
        return self._plan_mod().plan_pr(ROOT, event, entries)

    def test_plan_pr_cli_and_github_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            gh_out = Path(tmp) / "github_output.txt"
            r = subprocess.run(
                [sys.executable, str(CI_DIR / "plan_pr.py"),
                 "--event", "pull_request", "--changed", "install.sh", "--github-output", "--json"],
                cwd=ROOT, env={**os.environ, "GITHUB_OUTPUT": str(gh_out)},
                capture_output=True, text=True, check=True,
            )
            plan = json.loads(r.stdout)
            self.assertEqual(plan["mode"], "scoped")
            out_lines = dict(ln.split("=", 1) for ln in gh_out.read_text().splitlines() if "=" in ln)
            self.assertEqual(out_lines["mode"], "scoped")
            self.assertEqual(out_lines["run_cpp"], "false")
            self.assertEqual(out_lines["run_rust"], "false")
            self.assertEqual(out_lines["run_rust_build"], "false")
            self.assertEqual(out_lines["run_pytest"], "affected")
            self.assertEqual(out_lines["run_misc"], "false")
            self.assertIn("tests/test_install_sh.py", json.loads(out_lines["affected_tests"]))

    def test_plan_pr_narrows_install_docs_and_python_while_keeping_canaries_red(self):
        # 1. Non-PR events ALWAYS run full CI (Rule 1: full suite before main).
        for event in ("push", "merge_group", "workflow_dispatch"):
            plan = self._run_plan_pr(event, changed=("install.sh",))
            self.assertEqual(plan["mode"], "full", f"{event} must never narrow")
            self.assertTrue(plan["run_cpp"] and plan["run_rust"] and plan["run_rust_build"] and plan["run_misc"])
            self.assertEqual(plan["run_pytest"], "full")

        # 2. install.sh-only PR (like PR #345 PIN_SUMS_SHA256) skips C++, Rust, and misc,
        #    and runs EVERY Python test referencing install.sh.
        p_inst = self._run_plan_pr("pull_request", changed=("install.sh",))
        self.assertEqual(p_inst["mode"], "scoped")
        self.assertFalse(p_inst["run_cpp"])
        self.assertFalse(p_inst["run_rust"])
        self.assertFalse(p_inst["run_rust_build"])
        self.assertFalse(p_inst["run_misc"])
        self.assertEqual(p_inst["run_pytest"], "affected")
        for must_run in (
            "tests/test_install_sh.py",
            "tests/test_sec_install.py",
            "tests/test_sec_delta_install.py",
            "tests/test_crucible_update.py",
            "tests/test_install_command_text.py",
            "tests/test_version.py",
            "tests/test_setup_options.py",
            "tests/test_release_pin.py",
        ):
            self.assertIn(must_run, p_inst["affected_tests"])
        # Verify dynamic completeness: every tests/test_*.py referencing "install.sh" is selected.
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            if "install.sh" in path.read_text(encoding="utf-8", errors="replace"):
                rel = path.relative_to(ROOT).as_posix()
                self.assertIn(rel, p_inst["affected_tests"], f"{rel} references install.sh but was missed")

        # 3. Ordinary docs/-only or README.md-only PR skips C++, Rust, and misc, and runs doc tests.
        for doc in ("docs/ARCHITECTURE.md", "README.md", "CHANGELOG.md"):
            p_doc = self._run_plan_pr("pull_request", changed=(doc,))
            self.assertEqual(p_doc["mode"], "scoped", doc)
            self.assertFalse(p_doc["run_cpp"], doc)
            self.assertFalse(p_doc["run_rust"], doc)
            self.assertFalse(p_doc["run_rust_build"], doc)
            self.assertFalse(p_doc["run_misc"], doc)
            self.assertEqual(p_doc["run_pytest"], "affected", doc)
            self.assertIn("tests/test_hygiene_ci.py", p_doc["affected_tests"], doc)

        # 4. CANARY: Rust-embedded non-Rust files (docs/PREFILL_DECODE.md, tools/crucible_cli/runtime-pin.json)
        #    MUST trigger Rust shards!
        for embedded in ("docs/PREFILL_DECODE.md", "tools/crucible_cli/runtime-pin.json"):
            p_emb = self._run_plan_pr("pull_request", changed=(embedded,))
            self.assertTrue(p_emb["run_rust"], f"Rust-embedded file {embedded} missed Rust shards!")
            self.assertTrue(p_emb["run_rust_build"], f"Rust-embedded file {embedded} missed rust-build!")

        # 5. Pure Python test edit runs its reachable tests and skips C++, Rust, and misc.
        p_py = self._run_plan_pr("pull_request", changed=("tests/test_version.py",))
        self.assertEqual(p_py["mode"], "scoped")
        self.assertFalse(p_py["run_cpp"])
        self.assertFalse(p_py["run_rust"])
        self.assertFalse(p_py["run_rust_build"])
        self.assertFalse(p_py["run_misc"])
        self.assertEqual(p_py["run_pytest"], "affected")
        self.assertIn("tests/test_version.py", p_py["affected_tests"])

        # 5b. H3: Python files loaded via importlib.util or subprocess (no static import edge) still select their tests.
        for changed_py, must_hit in (
            ("tools/kernel_regs.py", "tests/test_kernel_regs.py"),
            ("tools/h2h_decode.py", "tests/test_h2h_request_shape.py"),
            ("tools/isa_diff.py", "tests/test_isa_compare.py"),
            ("tests/test_spec_sweep_exit.py", "tests/test_engine_guard.py"),
        ):
            p_dyn = self._run_plan_pr("pull_request", changed=(changed_py,))
            self.assertEqual(p_dyn["run_pytest"], "affected", changed_py)
            self.assertIn(must_hit, p_dyn["affected_tests"], f"{changed_py} missed {must_hit}")
        # tools/isa_diff.py also reaches tools/tests/test_isa_diff.py in misc-and-reference.
        self.assertTrue(self._run_plan_pr("pull_request", changed=("tools/isa_diff.py",))["run_misc"])

        # 5c. H1 + T-07: CLI modules, fakes, and live binary tests referencing ROOT / "build/crucible" MUST enable run_rust_build=True.
        for parity_path in (
            "tools/crucible_cli/api_key_cmd.py",
            "tools/crucible_cli/commands.py",
            "tests/crucible_cli_fakes.py",
            "tests/test_api_key_command.py",
            "tests/test_cli_policy_unification.py",
            "tests/test_crucible_cli.py",
        ):
            p_par = self._run_plan_pr("pull_request", changed=(parity_path,))
            self.assertTrue(p_par["run_rust_build"], f"{parity_path} must enable run_rust_build for live binary tests")

        # 5d. H2: Non-.py fixtures under bench/suite/ must still run Python tests (e.g. test_resident_capture/test_shared_gates).
        for fixture_path in ("bench/suite/kl/manifest.json", "bench/suite/kl/code-1024.ids"):
            p_fix = self._run_plan_pr("pull_request", changed=(fixture_path,))
            self.assertTrue(p_fix["run_misc"], fixture_path)
            self.assertNotEqual(p_fix["run_pytest"], "none", f"{fixture_path} skipped Python tests")
            if p_fix["run_pytest"] == "affected":
                self.assertIn("tests/test_resident_capture.py", p_fix["affected_tests"])
                self.assertIn("tests/test_shared_gates.py", p_fix["affected_tests"])

        # 5e. L1: Affected Python tests that compile C++ set run_affected_cxx=True; install.sh/docs leave it False.
        self.assertFalse(p_inst["run_affected_cxx"])
        self.assertTrue(self._run_plan_pr("pull_request", changed=("tests/test_gen_cli_cpu.py",))["run_affected_cxx"])

        # 6. Pure tools/crucible_cli Python edit skips C++ and Rust shards while running full pytest.
        p_cli = self._run_plan_pr("pull_request", changed=("tools/crucible_cli/measured.py",))
        self.assertEqual(p_cli["mode"], "scoped")
        self.assertFalse(p_cli["run_cpp"])
        self.assertFalse(p_cli["run_rust"])
        self.assertEqual(p_cli["run_pytest"], "full")

        # 7. CANARY: Real Rust source edit triggers ALL Rust jobs + pytest, skips C++ and misc.
        p_rs = self._run_plan_pr("pull_request", changed=("rust/crucible-server/src/lib.rs",))
        self.assertEqual(p_rs["mode"], "scoped")
        self.assertFalse(p_rs["run_cpp"])
        self.assertTrue(p_rs["run_rust"])
        self.assertTrue(p_rs["run_rust_build"])
        self.assertEqual(p_rs["run_pytest"], "full")
        self.assertFalse(p_rs["run_misc"])

        # 8. CANARY: Real C++ test edit triggers ALL C++ jobs + pytest, skips Rust and misc.
        p_cpp_t = self._run_plan_pr("pull_request", changed=("tests/batch_session_test.cpp",))
        self.assertEqual(p_cpp_t["mode"], "scoped")
        self.assertTrue(p_cpp_t["run_cpp"])
        self.assertFalse(p_cpp_t["run_rust"])
        self.assertFalse(p_cpp_t["run_rust_build"])
        self.assertEqual(p_cpp_t["run_pytest"], "full")
        self.assertFalse(p_cpp_t["run_misc"])

        # 9. CANARY: Shared C++ engine header, workflow, VERSION, Cargo.toml, Makefile tools, fake engines, deleted/unknown -> FULL.
        for full_path in (
            "engine/switches.h",
            "engine/ffi/backend.h",
            ".github/workflows/cpu.yml",
            ".ci/plan_pr.py",
            "VERSION",
            "rust/Cargo.toml",
            "rust/Cargo.lock",
            "tools/state_digest.py",
            "tools/build_batch_gates.py",
            "tools/release_engine.py",
            "tests/fake_batch_engine.py",
            "tests/fake_engine.py",
            "unknown_top_level.xyz",
        ):
            p_full = self._run_plan_pr("pull_request", changed=(full_path,))
            self.assertEqual(p_full["mode"], "full", f"{full_path} must force full CI")
            self.assertTrue(p_full["run_cpp"] and p_full["run_rust"] and p_full["run_rust_build"] and p_full["run_misc"])
            self.assertEqual(p_full["run_pytest"], "full")

        p_del = self._run_plan_pr("pull_request", deleted=("docs/ARCHITECTURE.md",))
        self.assertEqual(p_del["mode"], "full", "deleted file must force full CI")

    def test_plan_pr_discovers_maintainability_ratchet_without_unnecessary_full_mode(self):
        """Maintainability ratchet runs on engine/, rust/, tools/crucible_cli/, and self edits."""
        # engine/ triggers full pytest (includes tests/test_maintainability_ratchet.py).
        p_eng = self._run_plan_pr("pull_request", changed=("engine/engine.hip",))
        self.assertEqual(p_eng["run_pytest"], "full")

        # rust/ stays scoped (skips C++ and misc) while running full pytest shards.
        p_rs = self._run_plan_pr("pull_request", changed=("rust/crucible-server/src/lib.rs",))
        self.assertEqual(p_rs["mode"], "scoped")
        self.assertFalse(p_rs["run_cpp"])
        self.assertFalse(p_rs["run_misc"])
        self.assertEqual(p_rs["run_pytest"], "full")

        # tools/crucible_cli/ stays scoped (skips C++ and Rust) while running full pytest shards.
        p_cli = self._run_plan_pr("pull_request", changed=("tools/crucible_cli/doctor.py",))
        self.assertEqual(p_cli["mode"], "scoped")
        self.assertFalse(p_cli["run_cpp"])
        self.assertFalse(p_cli["run_rust"])
        self.assertFalse(p_cli["run_misc"])
        self.assertEqual(p_cli["run_pytest"], "full")

        # Self-edits stay scoped and target tests/test_maintainability_ratchet.py directly.
        for path in ("tools/maintainability_ratchet.py", "tests/test_maintainability_ratchet.py"):
            p_self = self._run_plan_pr("pull_request", changed=(path,))
            self.assertEqual(p_self["mode"], "scoped", path)
            self.assertFalse(p_self["run_cpp"], path)
            self.assertFalse(p_self["run_rust"], path)
            self.assertFalse(p_self["run_misc"], path)
            self.assertEqual(p_self["run_pytest"], "affected", path)
            self.assertIn("tests/test_maintainability_ratchet.py", p_self["affected_tests"], path)

        r_sel = subprocess.run(
            [sys.executable, str(CI_DIR / "select_py.py"), "--changed", "tools/maintainability_ratchet.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual(
            [ln.strip() for ln in r_sel.stdout.splitlines() if ln.strip()],
            ["tests/test_maintainability_ratchet.py"],
        )

    def test_plan_pr_falls_back_to_full_on_non_utf8_git_diff_path(self):
        """M2: non-UTF-8 bytes in git diff output must fail closed cleanly (return None -> full_plan), never raise."""
        mod = self._plan_mod()
        fake = subprocess.CompletedProcess(args=["git"], returncode=0, stdout=b"M\x00bad\xffname.py\x00", stderr=b"")
        with unittest.mock.patch.object(mod.subprocess, "run", return_value=fake):
            entries = mod.git_changed_entries(ROOT, "origin/main")
        self.assertIsNone(entries)
        plan = mod.plan_pr(ROOT, "pull_request", entries)
        self.assertEqual(plan["mode"], "full")

    def test_plan_pr_covers_every_rust_external_file_ref(self):
        """C1 regression guard: every include_str!/include_bytes! and repo/repo_root join in rust/ pointing outside
        rust/ must trigger Rust CI."""
        inc_re = re.compile(r'include_(?:str|bytes)!\(\s*(?:concat!\(\s*env!\("CARGO_MANIFEST_DIR"\)\s*,\s*)?"([^"]+)"')
        join_re = re.compile(r'(?:repo|repo_root)\(\)\.join\(\s*"([^"]+)"\s*\)')
        manifest_join_re = re.compile(r'env!\("CARGO_MANIFEST_DIR"\)[^;\n]*\.join\(\s*"([^"]+)"\s*\)')
        checked_inc = 0
        checked_join = 0
        resolved_root = ROOT.resolve()
        for rs in sorted((ROOT / "rust").rglob("*.rs")):
            text = rs.read_text(encoding="utf-8", errors="replace")
            crate_dir = rs
            while crate_dir != ROOT and not (crate_dir / "Cargo.toml").is_file():
                crate_dir = crate_dir.parent
            for m in inc_re.finditer(text):
                raw = m.group(1)
                target = (crate_dir / raw.lstrip("/")).resolve() if raw.startswith("/") else (rs.parent / raw).resolve()
                try:
                    rel = target.relative_to(resolved_root).as_posix()
                except ValueError:
                    continue
                if rel.startswith("rust/"):
                    continue
                checked_inc += 1
                plan = self._run_plan_pr("pull_request", changed=(rel,))
                self.assertTrue(plan["run_rust"], f"rust file {rs.relative_to(ROOT)} embeds {rel}, but run_rust=False!")
                self.assertTrue(plan["run_rust_build"], f"rust file {rs.relative_to(ROOT)} embeds {rel}, but run_rust_build=False!")
            for m in join_re.finditer(text):
                raw = m.group(1)
                target = (resolved_root / raw).resolve()
                if not target.is_file():
                    continue
                rel = target.relative_to(resolved_root).as_posix()
                if rel.startswith("rust/"):
                    continue
                checked_join += 1
                plan = self._run_plan_pr("pull_request", changed=(rel,))
                self.assertTrue(plan["run_rust"], f"rust file {rs.relative_to(ROOT)} joins {rel}, but run_rust=False!")
                self.assertTrue(plan["run_rust_build"], f"rust file {rs.relative_to(ROOT)} joins {rel}, but run_rust_build=False!")
            for m in manifest_join_re.finditer(text):
                raw = m.group(1)
                target = (crate_dir / raw).resolve()
                if not target.is_file():
                    continue
                try:
                    rel = target.relative_to(resolved_root).as_posix()
                except ValueError:
                    continue
                if rel.startswith("rust/"):
                    continue
                checked_join += 1
                plan = self._run_plan_pr("pull_request", changed=(rel,))
                self.assertTrue(plan["run_rust"], f"rust file {rs.relative_to(ROOT)} joins {rel}, but run_rust=False!")
        self.assertGreaterEqual(checked_inc, 4, "expected at least 4 external include_str!/include_bytes! paths in rust/")
        self.assertGreaterEqual(checked_join, 3, "expected at least 3 external repo/manifest join file paths in rust/")

    def test_workflow_domain_gating_and_non_pr_full_enforcement(self):
        import yaml
        doc = yaml.safe_load(WORKFLOW.read_text())
        plan_outputs = doc["jobs"]["plan"]["outputs"]
        for key in ("mode", "run_cpp", "run_rust", "run_rust_build", "run_pytest", "run_misc", "run_affected_cxx", "affected_tests"):
            self.assertIn(key, plan_outputs, f"plan job missing output {key}")
        # Non-PR events must enforce all domains in tests-ok.
        gate_script = doc["jobs"]["tests-ok"]["steps"][0]["run"]
        self.assertIn('if [ "$EVENT" != pull_request ]; then', gate_script)
        for var in ("RUN_CPP", "RUN_RUST", "RUN_RUST_BUILD", "RUN_MISC"):
            self.assertIn(f'test "${var}" = true', gate_script)
        self.assertIn('test "$RUN_PYTEST" = full', gate_script)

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

    def test_apt_install_helper_is_valid_and_used_by_all_cpu_workflow_jobs(self):
        helper = CI_DIR / "apt_install.sh"
        self.assertTrue(helper.is_file(), "missing .ci/apt_install.sh")
        self.assertTrue(os.access(helper, os.X_OK), ".ci/apt_install.sh must be executable")
        r = subprocess.run(["bash", "-n", str(helper)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        body = helper.read_text()
        for req in (
            "Acquire::http::Timeout=",
            "Acquire::Retries=",
            "Acquire::ForceIPv4=true",
            "archive.ubuntu.com",
            "sudo env DEBIAN_FRONTEND=noninteractive timeout",
            'chmod 0755 "$tmpdir"',
            '-- "$@"',
        ):
            self.assertIn(req, body, f".ci/apt_install.sh missing resilient apt guard: {req}")
        self.assertIsNone(
            re.search(r"timeout\b[^\n]*\bsudo\b", body),
            ".ci/apt_install.sh must place sudo outside timeout so timeout can signal root apt/dpkg processes",
        )
        # Behavioral check: Stage 1 timeout (124) recovers dpkg and jumps directly to archive.ubuntu.com.
        with tempfile.TemporaryDirectory() as td:
            shim_dir = Path(td) / "bin"
            shim_dir.mkdir()
            log_path = Path(td) / "sudo.log"
            sudo_shim = shim_dir / "sudo"
            sudo_shim.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{log_path}"\n'
                'if [[ "$*" == *"apt-get install"* && "$*" != *"sourceparts="* ]]; then exit 124; fi\n'
                "exit 0\n"
            )
            sudo_shim.chmod(0o755)
            env = dict(os.environ, PATH=f"{shim_dir}:{os.environ['PATH']}")
            sim = subprocess.run(
                ["bash", str(helper), "g++-14", "ccache"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(sim.returncode, 0, sim.stdout + sim.stderr)
            calls = log_path.read_text().splitlines()
            self.assertEqual(len(calls), 4, f"expected stage1 + dpkg + fallback update + fallback install, got: {calls}")
            self.assertIn("env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 120 apt-get install", calls[0])
            self.assertTrue(calls[0].endswith(" -- g++-14 ccache"), calls[0])
            self.assertIn("env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 60 dpkg --configure -a", calls[1])
            self.assertIn("env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 60 apt-get update", calls[2])
            self.assertIn("env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 120 apt-get install", calls[3])
            self.assertIn("archive.ubuntu.com", sim.stderr)
        workflow = WORKFLOW.read_text()
        self.assertNotIn("sudo apt-get", workflow, "cpu.yml should route all apt installs through .ci/apt_install.sh")
        self.assertGreaterEqual(workflow.count("bash .ci/apt_install.sh "), 8)

    def test_cpp_shards_are_compile_balanced_stable_and_bounded_under_cache_quota(self):
        """Guard Cycle 3 CI fixes: stable cpp sharding (no ccache phase-shift), balanced compile+run weights,
        heaviest-first build ordering, -g1 debug info, compressed bounded ccache, and no cross-shard fallback."""
        timings = json.loads((CI_DIR / "timings-cpp.json").read_text())["files"]
        r_nc = subprocess.run(
            ["make", "-s", "print-cpp-non-constraint-build"], cwd=ROOT, capture_output=True, text=True, check=True,
        )
        nc_build = [ln.strip() for ln in r_nc.stdout.splitlines() if ln.strip()]
        untimed = [t for t in nc_build if t not in timings]
        self.assertLessEqual(len(untimed), 4, f"too many untimed C++ non-constraint targets in .ci/timings-cpp.json: {untimed}")
        for heavy in (
            "build/tests/qwen4_unified_kv_test",
            "build/tests/glm5next/test_glm5next_unified_kv",
            "build/tests/batch_append_test",
            "build/tests/batch_fork_test",
            "build/tests/nemochonk/test_routed_grouped_moe",
            "build/tests/state_siblings_test",
        ):
            self.assertIn(heavy, timings, f"heavy C++ target missing from .ci/timings-cpp.json: {heavy}")

        # M2: qwen4_unified_kv_test is the heaviest single compile+run pole, and LPT separates the heavy KV/batch TUs.
        self.assertEqual(
            max(timings, key=lambda k: float(timings[k])),
            "build/tests/qwen4_unified_kv_test",
            "qwen4_unified_kv_test must be the highest-weighted target so LPT isolates it and builds it first",
        )

        r_plan = subprocess.run(
            ["node", str(CI_DIR / "ci.mjs"), "shards", "--timings", str(CI_DIR / "timings-cpp.json"),
             "--count", "8", "--json"],
            input="\n".join(nc_build) + "\n",
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        plan = json.loads(r_plan.stdout)
        self.assertEqual(len(plan), 8)
        counts = [len(s["files"]) for s in plan]
        weights = [float(s["seconds"]) for s in plan]
        self.assertGreaterEqual(min(counts), 15, f"degenerate cpp shard file count: {counts}")
        self.assertLessEqual(max(weights) / max(1.0, min(weights)), 1.15, f"unbalanced cpp shard weights: {weights}")
        shard_of = {f: s["index"] for s in plan for f in s["files"]}
        heavy_poles = [
            "build/tests/qwen4_unified_kv_test",
            "build/tests/batch_fork_test",
            "build/tests/batch_append_test",
            "build/tests/glm5next/test_glm5next_unified_kv",
        ]
        self.assertEqual(
            len({shard_of[t] for t in heavy_poles}),
            len(heavy_poles),
            f"heavy compile poles collided onto the same shard: {[(t, shard_of[t]) for t in heavy_poles]}",
        )

        import yaml
        doc = yaml.safe_load(WORKFLOW.read_text())
        # 1. Dynamic timings cache must NOT overwrite .ci/timings-cpp.json (prevents 1-step ccache phase shift).
        for job_name in ("plan", "cpp", "timings"):
            for step in doc["jobs"][job_name].get("steps", []):
                path_val = str(step.get("with", {}).get("path", ""))
                self.assertNotIn(
                    "timings-cpp.json",
                    path_val,
                    f"job {job_name} caches/restores volatile timings-cpp.json, causing per-shard ccache churn",
                )

        # 2. H2 + L1: All 5 ccache jobs must use real ccache env vars (CCACHE_COMPRESS / CCACHE_COMPRESSLEVEL=6),
        #    never silently ignored CCACHE_COMPRESSION / CCACHE_COMPRESSIONLEVEL.
        expected_ccache_jobs = {
            "cpp-constraint": ("Build and run constraint", "500M"),
            "cpp": ("Build and run C++ shard", "250M"),
            "rust-clippy": ("Run Rust clippy", "500M"),
            "rust-test": ("Run Rust unit and integration tests", "500M"),
            "rust-asan": ("Run Rust ASan/UBSan suite", "500M"),
        }
        for job_name, (step_substr, maxsize) in expected_ccache_jobs.items():
            step = next(s for s in doc["jobs"][job_name]["steps"] if step_substr in str(s.get("name", "")))
            env = step.get("env", {})
            self.assertNotIn("CCACHE_COMPRESSION", env, f"{job_name} uses invalid env var CCACHE_COMPRESSION")
            self.assertNotIn("CCACHE_COMPRESSIONLEVEL", env, f"{job_name} uses invalid env var CCACHE_COMPRESSIONLEVEL")
            self.assertIn(str(env.get("CCACHE_COMPRESS")), ("1", "true"), f"{job_name} missing CCACHE_COMPRESS")
            self.assertEqual(str(env.get("CCACHE_COMPRESSLEVEL")), "6", f"{job_name} missing CCACHE_COMPRESSLEVEL=6")
            self.assertEqual(str(env.get("CCACHE_MAXSIZE")), maxsize, f"{job_name} unexpected CCACHE_MAXSIZE")

        # 3. cpp shards use -g1, no cross-shard `ccache-cpp-` fallback, sort build_targets heaviest-first,
        #    and propagate errors without `< <(...)` process substitution.
        cpp_job = doc["jobs"]["cpp"]
        cpp_restore = next(s for s in cpp_job["steps"] if s.get("name") == "Restore ccache")
        rkeys = str(cpp_restore.get("with", {}).get("restore-keys", "")).splitlines()
        self.assertFalse(
            any(k.strip() == "ccache-cpp-" for k in rkeys),
            f"cpp shard restore-keys must not fall back to another shard's ccache: {rkeys}",
        )
        cpp_run = next(s for s in cpp_job["steps"] if "Build and run C++ shard" in str(s.get("name", "")))
        self.assertIn('CXXFLAGS="-O2 -g1"', cpp_run["run"])
        self.assertIn("timings-cpp.json", cpp_run["run"])
        self.assertIn("build_targets", cpp_run["run"])
        self.assertNotIn("< <(", cpp_run["run"], "cpp must not use `< <(...)` process substitution (swallows exit codes)")
        self.assertIn('test "${#build_targets[@]}" -gt 0', cpp_run["run"])
        self.assertIn('test "${#all_run[@]}" -gt 0', cpp_run["run"])

        # 4. cpp-constraint uses -g1, orders test_session first to build and run, and avoids `< <(...)`.
        cc_job = doc["jobs"]["cpp-constraint"]
        cc_run = next(s for s in cc_job["steps"] if "Build and run constraint" in str(s.get("name", "")))
        self.assertIn('CXXFLAGS="-O2 -g1"', cc_run["run"])
        self.assertIn("ordered_build", cc_run["run"])
        self.assertIn("build/tests/nemochonk/test_session", cc_run["run"])
        self.assertNotIn("< <(", cc_run["run"], "cpp-constraint must not use `< <(...)` process substitution")
        self.assertIn('test "${#ordered_build[@]}" -gt 0', cc_run["run"])
        self.assertIn('test "${#ordered_run[@]}" -gt 0', cc_run["run"])

        # 5. H1 behavioral regression: run the exact cpp shard shell script against shims for
        #    (a) failing python helper (must fail closed, never exit 0) and
        #    (b) build-only shard with empty runnable list (must skip run_cpp_shard.sh cleanly, never pass "").
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            shim = t / "bin"
            shim.mkdir()
            log = t / "calls.log"
            for tool in ("ccache", "make"):
                p = shim / tool
                if tool == "make":
                    p.write_text(
                        "#!/usr/bin/env bash\n"
                        'if [ "${1:-}" = "-s" ] && [ "${2:-}" = "print-cpp-non-constraint-run" ]; then\n'
                        '  echo "build/tests/other_test"\n'
                        "  exit 0\n"
                        "fi\n"
                        f'echo "make $*" >> "{log}"\n'
                    )
                else:
                    p.write_text("#!/usr/bin/env bash\nexit 0\n")
                p.chmod(0o755)
            work = t / "work"
            (work / ".ci").mkdir(parents=True)
            (work / ".ci/run_cpp_shard.sh").write_text(f'#!/usr/bin/env bash\necho "run_cpp_shard $*" >> "{log}"\nexit 99\n')
            (work / ".ci/run_cpp_shard.sh").chmod(0o755)

            base_env = {
                **os.environ,
                "PATH": f"{shim}:{os.environ['PATH']}",
                "CCACHE_DIR": str(t / "ccache"),
                "SANITIZERS": "",
                "SHARD_FILES": json.dumps(["build/tests/build_only_helper"]),
                "SHARD_ID": "1",
            }
            # (a) Missing .ci/timings-cpp.json causes python3 to fail -> script MUST exit non-zero (fail closed).
            r_fail = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", cpp_run["run"]],
                cwd=work, env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_fail.returncode, 0, "cpp shard failed open when python3 helper errored!")

            # (b) Valid .ci/timings-cpp.json with build-only SHARD_FILES -> runnable is [] -> skips run_cpp_shard.sh cleanly.
            (work / ".ci/timings-cpp.json").write_text('{"version":1,"files":{"build/tests/build_only_helper":1.0}}\n')
            log.unlink(missing_ok=True)
            r_empty = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", cpp_run["run"]],
                cwd=work, env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_empty.returncode, 0, f"build-only shard failed on empty runnable list: {r_empty.stdout}{r_empty.stderr}")
            calls = log.read_text() if log.exists() else ""
            self.assertIn("build/tests/build_only_helper", calls)
            self.assertNotIn("run_cpp_shard", calls, f"run_cpp_shard.sh was invoked for empty runnable list: {calls}")

    def test_every_test_referencing_compiled_crucible_binary_enables_rust_build(self):
        """Guard (T-07): any tests/**/test_*.py executing the compiled crucible binary must trigger run_rust_build=True."""
        mod = self._plan_mod()
        matched = []
        for path in sorted((ROOT / "tests").rglob("test_*.py")):
            if "__pycache__" in path.parts:
                continue
            if mod._references_live_crucible_binary(path):
                rel = path.relative_to(ROOT).as_posix()
                matched.append(rel)
                plan = self._run_plan_pr("pull_request", changed=(rel,))
                self.assertTrue(plan["run_rust_build"], f"{rel} executes build/crucible but plan_pr set run_rust_build=False")
        self.assertIn("tests/test_api_key_command.py", matched)
        self.assertIn("tests/test_cli_policy_unification.py", matched)

    def test_cpu_workflow_and_makefile_discover_every_test_under_select_py_test_roots(self):
        """Guard (PKG-03 / T-08): every test_*.py under select_py.TEST_ROOTS must be discovered by cpu.yml and Makefile."""
        import importlib.util
        import yaml

        spec = importlib.util.spec_from_file_location("ci_select_py", CI_DIR / "select_py.py")
        sel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sel)

        self.assertIn("tools/bf16", sel.TEST_ROOTS)

        doc = yaml.safe_load(WORKFLOW.read_text())
        misc_run = next(
            s["run"] for s in doc["jobs"]["misc-and-reference"]["steps"]
            if "Run tools, bench, and reference tests" in str(s.get("name", ""))
        )
        makefile_text = (ROOT / "Makefile").read_text()

        # Directory discovery must cover tools/tests, tools/bf16, tools/ngram16, bench/suite, and ref (including ref/bf16).
        for req in ("tools/tests", "tools/bf16", "tools/ngram16", "bench/suite", "pytest -q -p no:cacheprovider ref"):
            self.assertIn(req, misc_run, f"cpu.yml misc-and-reference missing directory discovery for {req}")
            self.assertIn(req, makefile_text, f"Makefile missing directory discovery for {req}")
        self.assertNotIn("tools/tests/test_isa_diff.py", misc_run, "cpu.yml must not hardcode a subset of tools/tests/")
        self.assertNotIn("tools/tests/test_isa_diff.py", makefile_text, "Makefile must not hardcode a subset of tools/tests/")
        self.assertNotIn("ref/test_exl3_ref.py", misc_run, "cpu.yml must not hardcode a subset of ref/")
        self.assertNotIn("ref/test_exl3_ref.py", makefile_text, "Makefile must not hardcode a subset of ref/")

        # Verify every test_*.py under select_py.TEST_ROOTS outside tests/ maps to one of the discovered misc roots.
        misc_roots = tuple(r for r in sel.TEST_ROOTS if r != "tests")
        discovered = set()
        for sub in misc_roots:
            for p in sorted((ROOT / sub).rglob("test_*.py")):
                if "__pycache__" not in p.parts:
                    discovered.add(p.relative_to(ROOT).as_posix())
        for must_exist in (
            "tools/tests/test_colab_nemochonk_mtp.py",
            "tools/tests/test_prime_eval.py",
            "tools/tests/test_prime_eval_v2.py",
            "tools/tests/test_prime_graders_v2.py",
            "tools/tests/test_route_bias_fit.py",
            "tools/bf16/test_score_kl.py",
            "ref/test_loop_adapter_ref.py",
            "ref/bf16/test_bands.py",
            "ref/bf16/test_forward.py",
            "ref/bf16/test_io.py",
            "ref/bf16/test_plan.py",
            "ref/bf16/test_tokens.py",
        ):
            self.assertIn(must_exist, discovered)
            plan = self._run_plan_pr("pull_request", changed=(must_exist,))
            self.assertTrue(plan["run_misc"], f"{must_exist} did not enable run_misc in plan_pr")

    def test_checkout_credentials_cache_split_and_hash_pinned_python_venvs(self):
        import yaml

        workflow_expected = {
            ".github/workflows/cpu.yml": 11,
            ".github/workflows/ghcr.yml": 1,
            ".github/workflows/hygiene.yml": 1,
        }
        total_checkouts = 0
        for rel, expected_count in workflow_expected.items():
            doc = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
            checkouts = [
                step
                for job in doc["jobs"].values()
                for step in job.get("steps", [])
                if str(step.get("uses", "")).startswith("actions/checkout@")
            ]
            self.assertEqual(len(checkouts), expected_count, f"{rel} checkout count mismatch")
            for step in checkouts:
                self.assertIs(
                    step.get("with", {}).get("persist-credentials"),
                    False,
                    f"{rel} checkout missing persist-credentials: false: {step}",
                )
            total_checkouts += len(checkouts)
        self.assertEqual(total_checkouts, 13)

        cpu_text = WORKFLOW.read_text(encoding="utf-8")
        cpu = yaml.safe_load(cpu_text)
        combined_cache = [
            (jname, step)
            for jname, job in cpu["jobs"].items()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("actions/cache@")
        ]
        self.assertEqual(combined_cache, [], f"Found combined actions/cache@ steps: {combined_cache}")

        save_steps = [
            (jname, step)
            for jname, job in cpu["jobs"].items()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("actions/cache/save@")
        ]
        self.assertGreaterEqual(len(save_steps), 11, f"Expected >= 11 actions/cache/save@ steps, got {len(save_steps)}")
        for jname, step in save_steps:
            self.assertIn("refs/heads/main", str(step.get("if", "")), f"{jname} cache/save missing main guard")

        venv_save_jobs = {
            jname
            for jname, step in save_steps
            if str(step.get("with", {}).get("path", "")).strip() in (".venv-ci", ".venv-ref")
        }
        self.assertEqual(venv_save_jobs, {"plan", "misc-and-reference"})
        for jname in ("plan", "misc-and-reference"):
            venv_saves = [
                step for j, step in save_steps
                if j == jname and str(step.get("with", {}).get("path", "")).strip() in (".venv-ci", ".venv-ref")
            ]
            self.assertEqual(len(venv_saves), 1, f"{jname} should save venv once")
            cond = str(venv_saves[0].get("if", ""))
            self.assertIn("github.ref == 'refs/heads/main'", cond)
            self.assertIn("steps.venv.outputs.cache-hit != 'true'", cond)

        self.assertNotIn("venv-cpu-v1-", cpu_text)
        self.assertNotIn("venv-ref-v1-", cpu_text)
        self.assertNotIn("pip install --upgrade pip", cpu_text)
        self.assertNotIn("hashFiles('requirements-cpu.txt')", cpu_text)
        self.assertNotIn("'torch>=2.4,<3'", cpu_text)
        self.assertNotIn("'safetensors>=0.4,<1'", cpu_text)

        for jname, want_req, want_key_prefix in (
            ("plan", ".ci/requirements-cpu.txt", "venv-cpu-v2-"),
            ("pytest-tests", ".ci/requirements-cpu.txt", "venv-cpu-v2-"),
            ("misc-and-reference", ".ci/requirements-ref.txt", "venv-ref-v2-"),
            ("affected", ".ci/requirements-cpu.txt", "venv-cpu-v2-"),
        ):
            steps = cpu["jobs"][jname]["steps"]
            restore = next(s for s in steps if s.get("id") == "venv")
            self.assertTrue(str(restore.get("uses", "")).startswith("actions/cache/restore@"))
            key = str(restore.get("with", {}).get("key", ""))
            self.assertTrue(key.startswith(want_key_prefix), f"{jname} key={key}")
            self.assertIn(f"hashFiles('{want_req}')", key)
            install = next(s for s in steps if "pip install" in str(s.get("run", "")))
            run_body = install["run"]
            pip_lines = [ln.strip() for ln in run_body.splitlines() if "pip install" in ln]
            self.assertEqual(len(pip_lines), 1, f"{jname} unexpected pip install lines: {pip_lines}")
            for flag in ("--no-cache-dir", "--no-deps", "--only-binary=:all:", "--require-hashes", f"-r {want_req}"):
                self.assertIn(flag, pip_lines[0], f"{jname} missing {flag}: {pip_lines[0]}")
            self.assertIn("pip check", run_body, f"{jname} missing pip check")

        def norm_pkg(name: str) -> str:
            return re.sub(r"[-_.]+", "-", name).lower()

        direct_reqs = {
            norm_pkg(re.split(r"[<>=!~;\s\[]", ln.strip(), maxsplit=1)[0])
            for ln in (ROOT / "requirements-cpu.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        self.assertTrue(direct_reqs)

        def parse_lockfile(path: Path) -> dict[str, tuple[str, list[str]]]:
            self.assertTrue(path.is_file(), f"Missing CI lockfile: {path}")
            entries: list[str] = []
            buf = ""
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.endswith("\\"):
                    buf += line[:-1].strip() + " "
                else:
                    entries.append((buf + line).strip())
                    buf = ""
            self.assertFalse(buf, f"Dangling line continuation in {path}")
            self.assertTrue(entries, f"Empty CI lockfile: {path}")
            locked: dict[str, tuple[str, list[str]]] = {}
            for entry in entries:
                self.assertFalse(entry.startswith("-"), f"Unexpected pip option in {path}: {entry}")
                parts = entry.split()
                spec = parts[0]
                m = re.fullmatch(r"([A-Za-z0-9._-]+)==([A-Za-z0-9._+-]+)", spec)
                self.assertIsNotNone(m, f"Unpinned requirement in {path}: {entry}")
                hashes = [p for p in parts[1:] if p.startswith("--hash=sha256:")]
                self.assertTrue(hashes, f"Missing sha256 hash in {path}: {entry}")
                self.assertEqual(len(hashes), len(parts) - 1, f"Unexpected extra tokens in {path}: {entry}")
                for h in hashes:
                    self.assertRegex(h, r"^--hash=sha256:[0-9a-f]{64}$", f"Invalid hash in {path}: {h}")
                locked[norm_pkg(m.group(1))] = (m.group(2), hashes)
            return locked

        cpu_lock = parse_lockfile(CI_DIR / "requirements-cpu.txt")
        ref_lock = parse_lockfile(CI_DIR / "requirements-ref.txt")
        for pkg in direct_reqs:
            self.assertIn(pkg, cpu_lock, f"{pkg} missing from .ci/requirements-cpu.txt")
            self.assertIn(pkg, ref_lock, f"{pkg} missing from .ci/requirements-ref.txt")
        self.assertIn("pyyaml", cpu_lock)
        self.assertIn("pyyaml", ref_lock)
        self.assertIn("torch", ref_lock)
        self.assertIn("+cpu", ref_lock["torch"][0])
        self.assertIn("safetensors", ref_lock)


if __name__ == "__main__":
    unittest.main()
