"""Tests for public-first repository hygiene checks and .github/workflows/hygiene.yml."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ci"))

import check_imports  # noqa: E402
import check_links  # noqa: E402
import check_vendored  # noqa: E402
import hygiene_scan  # noqa: E402


def _git_env() -> dict[str, str]:
    email = "test" + chr(64) + "example.org"
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": email,
    }


class HygieneScanTests(unittest.TestCase):
    def test_structural_detectors_catch_leaks_and_allow_clean_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "clean.py").write_text('MSG = "hello world"\n')
            # Construct synthetic test strings dynamically so this test file stays hygiene-clean itself.
            (t / "bad_home.txt").write_text("path = " + "/" + "home" + "/alice/secret.txt\n")
            (t / "bad_ip.txt").write_text("host = " + "10." + "42." + "7." + "9\n")
            (t / "bad_cgnat.txt").write_text("peer = " + "100." + "88." + "1." + "2\n")
            (t / "bad_mdns.txt").write_text("url = http://mybox" + ".local:8080\n")
            (t / "bad_email.txt").write_text("contact = person" + chr(64) + "privatecorp.io\n")
            (t / "ok_email.txt").write_text("contact = user" + chr(64) + "example.org\n")
            (t / "ops").mkdir()
            (t / "ops/run.sh").write_text("#!/usr/bin/env bash\n")
            (t / "deploy/user-systemd").mkdir(parents=True)
            (t / "deploy/user-systemd/demo.service").write_text("[Unit]\nDescription=ok\n")
            (t / "deploy/private").mkdir(parents=True)
            (t / "deploy/private/host.env").write_text("X=1\n")

            res = hygiene_scan.scan_repo(t, allow_path=None, vendored_path=None, ancestry=False)
            by_file = {(f["path"], f["rule"]) for f in res["findings"]}
            self.assertIn(("bad_home.txt", "home-path"), by_file)
            self.assertIn(("bad_ip.txt", "private-ipv4"), by_file)
            self.assertIn(("bad_cgnat.txt", "private-ipv4"), by_file)
            self.assertIn(("bad_mdns.txt", "mdns-name"), by_file)
            self.assertIn(("bad_email.txt", "email-address"), by_file)
            self.assertIn(("ops/run.sh", "forbidden-path"), by_file)
            self.assertIn(("deploy/private/host.env", "forbidden-path"), by_file)
            self.assertNotIn(("clean.py", "home-path"), by_file)
            self.assertNotIn(("ok_email.txt", "email-address"), by_file)
            self.assertNotIn(("deploy/user-systemd/demo.service", "forbidden-path"), by_file)

    def test_ancestry_guard_passes_on_public_repo_and_rejects_unrelated_root(self):
        self.assertEqual(hygiene_scan.check_ancestry(ROOT), [])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "other"
            repo.mkdir()
            env = _git_env()
            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], env=env, check=True)
            (repo / "a.txt").write_text("hi\n")
            subprocess.run(["git", "-C", str(repo), "add", "a.txt"], env=env, check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], env=env, check=True)
            problems = hygiene_scan.check_ancestry(repo)
            self.assertEqual(len(problems), 1)
            self.assertEqual(problems[0]["rule"], "ancestry")

    def test_real_repo_passes_hygiene_scan(self):
        res = hygiene_scan.scan_repo(ROOT, ancestry=True)
        self.assertEqual(res["findings"], [], f"unexpected hygiene findings: {res['findings'][:10]}")


class LinkAndImportTests(unittest.TestCase):
    def test_check_links_catches_broken_and_ignores_code_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ok.md").write_text("hi\n")
            (t / "doc.md").write_text(
                "Good: [ok](ok.md)\n"
                "Broken: [missing](docs/nope.md)\n"
                "```md\n[fenced](docs/ignored.md)\n```\n"
            )
            broken = check_links.check_links(t)
            self.assertEqual(len(broken), 1)
            self.assertEqual(broken[0]["link"], "docs/nope.md")

    def test_real_repo_has_zero_broken_links(self):
        self.assertEqual(check_links.check_links(ROOT), [])

    def test_check_imports_catches_missing_and_syntax_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "server").mkdir()
            (t / "server/__init__.py").write_text("")
            (t / "server/ok.py").write_text("X = 1\n")
            (t / "server/use_ok.py").write_text("import server.ok\n")
            (t / "server/use_bad.py").write_text("import server.does_not_exist\n")
            (t / "server/use_opt.py").write_text("try:\n    import server.optional_missing\nexcept ImportError:\n    pass\n")
            (t / "server/syntax_bad.py").write_text("def broken(:\n")
            syn, miss = check_imports.check_imports(t)
            self.assertEqual([s["path"] for s in syn], ["server/syntax_bad.py"])
            self.assertEqual([(m["path"], m["module"]) for m in miss], [("server/use_bad.py", "server.does_not_exist")])

    def test_real_repo_passes_imports_check(self):
        syn, miss = check_imports.check_imports(ROOT)
        self.assertEqual(syn, [])
        self.assertEqual(miss, [])


class VendoredAndWorkflowTests(unittest.TestCase):
    def test_real_repo_passes_vendored_and_license_check(self):
        self.assertEqual(check_vendored.check_repo(ROOT), [])

    def test_vendored_check_rejects_modified_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "LICENSE").write_text("tampered\n")
            problems = check_vendored.check_repo(t, ROOT / "tools/ci/vendored_pins.json")
            self.assertTrue(any("LICENSE" in p for p in problems))

    def test_hygiene_workflow_pins_actions_and_enforces_required_checks(self):
        wf = (ROOT / ".github/workflows/hygiene.yml").read_text()
        self.assertIn("hygiene-ok:", wf)
        self.assertIn("fetch-depth: 0", wf)
        self.assertIn("tools/ci/hygiene_scan.py --check-ancestry", wf)
        self.assertIn("tools/ci/check_links.py", wf)
        self.assertIn("tools/ci/check_imports.py", wf)
        self.assertIn("tools/ci/check_vendored.py", wf)
        self.assertIn("tools/version_gate.py", wf)
        self.assertIn(".gitleaks.toml", wf)
        refs = re.findall(r"uses:\s+(\S+)", wf)
        self.assertGreaterEqual(len(refs), 3)
        for ref in refs:
            self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$", f"unpinned action: {ref}")
        for timeout in (int(m) for m in re.findall(r"timeout-minutes:\s+(\d+)", wf)):
            self.assertLessEqual(timeout, 15)


if __name__ == "__main__":
    unittest.main()
