"""Unit tests and temp-repo canaries for tools/ci/slop_ratchet.py and tools/ci/slop_rules/."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = ROOT / "tools/ci/slop_rules"
sys.path.insert(0, str(ROOT / "tools/ci"))
import slop_ratchet as sr  # noqa: E402


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class SlopRatchetLogicTests(unittest.TestCase):
    """Pure-Python ratchet invariants that always run even without ast-grep installed."""

    def test_every_rule_has_valid_and_invalid_unit_tests(self) -> None:
        _, rules = sr.load_rules(RULES_DIR)
        self.assertGreaterEqual(len(rules), 10)
        for rid in sorted(rules):
            test_file = RULES_DIR / "rule-tests" / f"{rid}-test.yml"
            self.assertTrue(test_file.is_file(), f"missing rule test file: {test_file}")
            text = test_file.read_text(encoding="utf-8")
            self.assertRegex(text, rf"(?m)^id:\s*{re.escape(rid)}\s*$", f"mismatched id in {test_file}")
            self.assertRegex(text, r"(?m)^valid:\s*$", f"missing valid: cases in {test_file}")
            self.assertRegex(text, r"(?m)^invalid:\s*$", f"missing invalid: cases in {test_file}")

    def test_integrity_detects_config_change_rule_edit_addition_and_removal(self) -> None:
        _, rules = sr.load_rules(RULES_DIR)
        sample_rules = {"r1": sr.RuleMeta("r1", "python", "f", "hash-1", Path("r1.yml"))}
        baseline = {
            "version": 1,
            "config_sha256": "cfg-a",
            "rule_hashes": {"r1": "hash-1", "r2": "hash-2"},
            "rules": {
                "r1": {"count": 1, "files": {"a.py": 1}},
                "r2": {"count": 0, "files": {}},
            },
        }
        # Removed r2, edited r1, changed config.
        edited = {
            "r1": sr.RuleMeta("r1", "python", "f", "hash-1-edited", Path("r1.yml")),
            "r3": sr.RuleMeta("r3", "rust", "f", "hash-3", Path("r3.yml")),
        }
        problems = sr.check_integrity("cfg-b", edited, baseline)
        joined = "\n".join(problems)
        self.assertIn("sgconfig.yml", joined)
        self.assertIn("r1", joined)
        self.assertIn("r2", joined)
        self.assertIn("r3", joined)
        self.assertEqual(
            sr.check_integrity(
                "cfg-a",
                sample_rules,
                {
                    "version": 1,
                    "config_sha256": "cfg-a",
                    "rule_hashes": {"r1": "hash-1"},
                    "rules": {"r1": {"count": 1, "files": {"a.py": 1}}},
                },
            ),
            [],
        )

    def test_count_regression_and_improvement_detection(self) -> None:
        baseline = {
            "rules": {
                "py-except-pass": {"count": 2, "files": {"a.py": 2}},
                "rs-prod-unwrap": {"count": 3, "files": {"a.rs": 3}},
            }
        }
        scan = sr.ScanData(
            counts={"py-except-pass": 3, "rs-prod-unwrap": 1},
            files={
                "py-except-pass": {"a.py": 2, "b.py": 1},
                "rs-prod-unwrap": {"a.rs": 1},
            },
            sites={
                "py-except-pass": [
                    sr.Site("a.py", 10, "pass"),
                    sr.Site("a.py", 20, "pass"),
                    sr.Site("b.py", 7, "pass"),
                ],
                "rs-prod-unwrap": [sr.Site("a.rs", 5, "x.unwrap()")],
            },
        )
        regressions, improvements = sr.check_counts(scan, baseline)
        self.assertEqual(len(regressions), 1)
        self.assertIn("b.py:7: pass", regressions[0])
        self.assertEqual(improvements, ["rs-prod-unwrap: 3 -> 1 (-2)"])

    def test_net_zero_cross_file_shift_fails_ratchet_and_update(self) -> None:
        baseline = {
            "config_sha256": "cfg1",
            "rule_hashes": {"py-except-pass": "h1"},
            "rules": {"py-except-pass": {"count": 2, "files": {"a.py": 2}}},
        }
        rules = {"py-except-pass": sr.RuleMeta("py-except-pass", "python", "f", "h1", Path("r.yml"))}
        # Net total stays 2, but b.py gained 1 new site while a.py dropped 1 -> must fail!
        scan_shift = sr.ScanData(
            counts={"py-except-pass": 2},
            files={"py-except-pass": {"a.py": 1, "b.py": 1}},
            sites={"py-except-pass": [sr.Site("a.py", 4, "pass"), sr.Site("b.py", 9, "pass")]},
        )
        regressions, improvements = sr.check_counts(scan_shift, baseline)
        self.assertEqual(len(regressions), 1)
        self.assertIn("b.py:9: pass", regressions[0])
        self.assertEqual(improvements, [])
        self.assertTrue(sr.validate_update_allowed("cfg1", rules, scan_shift, baseline, allow_increase=False))
        self.assertEqual(sr.validate_update_allowed("cfg1", rules, scan_shift, baseline, allow_increase=True), [])

    def test_new_rule_with_nonzero_sites_requires_allow_increase(self) -> None:
        rules = {
            "r1": sr.RuleMeta("r1", "python", "f", "h1", Path("r1.yml")),
            "r_new": sr.RuleMeta("r_new", "python", "f", "h2", Path("r_new.yml")),
        }
        existing = {
            "config_sha256": "cfg1",
            "rule_hashes": {"r1": "h1"},
            "rules": {"r1": {"count": 0, "files": {}}},
        }
        scan_nz = sr.ScanData(
            counts={"r1": 0, "r_new": 3},
            files={"r1": {}, "r_new": {"x.py": 3}},
            sites={"r1": [], "r_new": []},
        )
        self.assertTrue(sr.validate_update_allowed("cfg1", rules, scan_nz, existing, allow_increase=False))
        self.assertEqual(sr.validate_update_allowed("cfg1", rules, scan_nz, existing, allow_increase=True), [])

    def test_explicit_ast_grep_bin_resolves_bare_name_and_rejects_broken_override(self) -> None:
        with mock.patch.dict(os.environ, {"AST_GREP_BIN": "/no/such/ast-grep-binary"}):
            with self.assertRaisesRegex(RuntimeError, "AST_GREP_BIN"):
                sr.find_ast_grep()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = sr.main(["--check", "--allow-missing"])
            self.assertEqual(rc, 2)
            self.assertIn("AST_GREP_BIN", err.getvalue())

        with mock.patch.dict(os.environ, {"AST_GREP_BIN": "ast-grep"}):
            with mock.patch.object(sr.shutil, "which", return_value="/mock/bin/ast-grep"):
                with mock.patch.object(sr, "_probe_ast_grep_binary", return_value=("/mock/bin/ast-grep", "0.51.1")):
                    self.assertEqual(sr.find_ast_grep(), ("/mock/bin/ast-grep", "0.51.1"))

    def test_scan_repository_accepts_exit_1_with_json_matches_from_error_severity_rule(self) -> None:
        payload = json.dumps({"ruleId": "r1", "file": "a.py", "range": {"start": {"line": 2}}, "text": "pass"}) + "\n"
        fake = subprocess.CompletedProcess(args=["ast-grep"], returncode=1, stdout=payload, stderr="")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(sr.subprocess, "run", return_value=fake):
                scan = sr.scan_repository("/bin/ast-grep", root / "sgconfig.yml", root, {"r1"}, tracked_only=False)
            self.assertEqual(scan.counts["r1"], 1)
            self.assertEqual(scan.files["r1"], {"a.py": 1})

        fake_crash = subprocess.CompletedProcess(args=["ast-grep"], returncode=1, stdout="", stderr="config error")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(sr.subprocess, "run", return_value=fake_crash):
                with self.assertRaisesRegex(RuntimeError, "ast-grep scan failed"):
                    sr.scan_repository("/bin/ast-grep", root / "sgconfig.yml", root, {"r1"}, tracked_only=False)

    def test_update_guard_refuses_increase_or_edit_without_flag_and_allows_drop(self) -> None:
        rules = {"r1": sr.RuleMeta("r1", "python", "f", "h1", Path("r1.yml"))}
        existing = {
            "config_sha256": "cfg1",
            "rule_hashes": {"r1": "h1"},
            "rules": {"r1": {"count": 5, "files": {"a.py": 5}}},
        }
        scan_up = sr.ScanData(counts={"r1": 6}, files={"r1": {"a.py": 6}}, sites={"r1": []})
        scan_down = sr.ScanData(counts={"r1": 4}, files={"r1": {"a.py": 4}}, sites={"r1": []})

        self.assertTrue(sr.validate_update_allowed("cfg1", rules, scan_up, existing, allow_increase=False))
        self.assertEqual(sr.validate_update_allowed("cfg1", rules, scan_up, existing, allow_increase=True), [])
        self.assertEqual(sr.validate_update_allowed("cfg1", rules, scan_down, existing, allow_increase=False), [])
        self.assertTrue(sr.validate_update_allowed("cfg2", rules, scan_down, existing, allow_increase=False))

    def test_missing_ast_grep_behavior(self) -> None:
        with mock.patch.object(sr, "find_ast_grep", return_value=None):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CRUCIBLE_REQUIRE_AST_GREP", None)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_skip = sr.main(["--check", "--allow-missing"])
                self.assertEqual(rc_skip, 0)
                self.assertIn("SKIP", buf.getvalue())

                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_fail = sr.main(["--check"])
                self.assertEqual(rc_fail, 2)

            with mock.patch.dict(os.environ, {"CRUCIBLE_REQUIRE_AST_GREP": "1"}):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_req = sr.main(["--check", "--allow-missing"])
                self.assertEqual(rc_req, 2)


class SlopRatchetLiveTests(unittest.TestCase):
    """End-to-end ast-grep tests against the real repository and isolated temp repos."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ast_grep = sr.find_ast_grep()
        if cls.ast_grep is None:
            if os.environ.get("CRUCIBLE_REQUIRE_AST_GREP", "").strip() == "1":
                raise AssertionError("CRUCIBLE_REQUIRE_AST_GREP=1 set, but ast-grep binary is missing")
            raise unittest.SkipTest("ast-grep binary not installed on this host")

    def test_real_repo_ratchet_and_report_pass(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-I", str(ROOT / "tools/ci/slop_ratchet.py"), "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("PASS slop_ratchet", proc.stdout)

        rep = subprocess.run(
            [sys.executable, "-I", str(ROOT / "tools/ci/slop_ratchet.py"), "--report"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(rep.returncode, 0, rep.stderr)
        self.assertIn("rs-prod-unwrap", rep.stdout)
        self.assertIn("cpp-empty-catch", rep.stdout)
        self.assertIn("py-except-pass", rep.stdout)
        self.assertIn("sh-shellcheck-disable", rep.stdout)

    def test_temp_repo_deliberate_violations_anti_bypass_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            rules_copy = repo / "tools/ci/slop_rules"
            shutil.copytree(RULES_DIR, rules_copy)
            (rules_copy / "baseline.json").unlink(missing_ok=True)

            _write(repo, "app.py", "def ok():\n    return 1\n")
            _write(repo, "rust/src/lib.rs", "pub fn ok(v: Option<i32>) -> i32 { v.unwrap_or(0) }\n")
            _write(repo, "engine/mod.h", "void ok() { try { work(); } catch (const int& e) { log(e); } }\n")
            _write(repo, "run.sh", "#!/usr/bin/env bash\nset -euo pipefail\necho ok\n")
            _write(repo, ".ci/helper.sh", "#!/usr/bin/env bash\nset -euo pipefail\necho ok\n")

            # Record clean baseline (0 sites).
            rc = sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--update"])
            self.assertEqual(rc, 0)
            baseline = json.loads((rules_copy / "baseline.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(r["count"] for r in baseline["rules"].values()), 0)
            self.assertEqual(sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--check"]), 0)

            # Inject one violation in each language (Python, Rust, C++, Shell, hidden .ci/) and verify exit 1 with file+line.
            cases = [
                ("app.py", "def bad():\n    try:\n        x()\n    except OSError:\n        pass\n", "py-except-pass", "app.py:5"),
                ("rust/src/lib.rs", "pub fn bad(v: Option<i32>) -> i32 {\n    v.unwrap()\n}\n", "rs-prod-unwrap", "rust/src/lib.rs:2"),
                ("rust/src/lib.rs", "pub fn bad_unsafe() {\n    unsafe { do_ffi(); }\n}\n", "rs-unsafe-without-safety", "rust/src/lib.rs:2"),
                ("engine/mod.h", "void bad() {\n  try { work(); } catch (...) { /* ignored */ }\n}\n", "cpp-empty-catch", "engine/mod.h:2"),
                ("engine/mod.h", "void bad_hip(void* p) {\n  (void)hipFree(p);\n}\n", "cpp-unchecked-hip-call", "engine/mod.h:2"),
                ("run.sh", "#!/usr/bin/env bash\n# shellcheck disable=SC2086\necho $x\n", "sh-shellcheck-disable", "run.sh:2"),
                (".ci/helper.sh", "#!/usr/bin/env bash\n# shellcheck disable=SC1091\nsource /etc/os-release\n", "sh-shellcheck-disable", ".ci/helper.sh:2"),
                # Anti-bypass: inline suppression comment in Rust must fail the ratchet.
                ("rust/src/lib.rs", "pub fn hide(v: Option<i32>) -> i32 {\n    // ast-grep-ignore\n    v.unwrap()\n}\n", "rs-ast-grep-ignore", "rust/src/lib.rs:2"),
            ]
            for rel, bad_src, rule_id, expected_loc in cases:
                orig = (repo / rel).read_text(encoding="utf-8")
                _write(repo, rel, bad_src)
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_bad = sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--check"])
                self.assertEqual(rc_bad, 1, f"{rule_id} did not fail ratchet on {rel}")
                self.assertIn(rule_id, err.getvalue())
                self.assertIn(expected_loc, err.getvalue())
                # Also verify --update refuses without --allow-increase.
                err_upd = io.StringIO()
                with contextlib.redirect_stderr(err_upd):
                    rc_upd = sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--update"])
                self.assertEqual(rc_upd, 1)
                # Restore original and verify clean pass.
                _write(repo, rel, orig)
                self.assertEqual(sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--check"]), 0)

            # Tampering with a rule YAML must fail integrity check.
            rule_file = rules_copy / "rules/py-except-pass.yml"
            rule_file.write_text(rule_file.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            err_tamper = io.StringIO()
            with contextlib.redirect_stderr(err_tamper):
                rc_tamper = sr.main(["--root", str(repo), "--rules-dir", str(rules_copy), "--check"])
            self.assertEqual(rc_tamper, 1)
            self.assertIn("integrity", err_tamper.getvalue())


if __name__ == "__main__":
    unittest.main()
