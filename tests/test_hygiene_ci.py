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

    def test_per_match_allowlist_never_hides_same_line_leak(self):
        """Regression (review A4): an allowlisted token on a line must not hide a second leaked token."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "docs").mkdir()
            # First address is allowlisted in docs/REMOTE_ACCESS.md; second (RFC 6598 tailnet) is NOT.
            line = "Bind " + "192.168." + "1.2" + " or tailnet " + "100.64." + "99.99" + " here\n"
            (t / "docs/REMOTE_ACCESS.md").write_text(line)
            res = hygiene_scan.scan_repo(t, allow_path=ROOT / "tools/ci/hygiene_allow.toml", vendored_path=None)
            self.assertEqual(res["allowed_hits"], 1)
            self.assertEqual(len(res["findings"]), 1)
            self.assertEqual(res["findings"][0]["rule"], "private-ipv4")
            self.assertEqual(res["findings"][0]["path"], "docs/REMOTE_ACCESS.md")

    def test_punctuation_bounded_home_paths_ts_net_and_ipv6_ula_are_caught(self):
        """Regression (review A5): catch punctuation-bounded home paths, *.ts.net, and IPv6 ULA."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "punct.md").write_text(
                "See (" + "/home" + "/alice) or [" + "/Users" + "/bob] or " + "/home" + "/alice, or " + "/home" + "/alice:\n"
            )
            (t / "tailnet.txt").write_text(
                "host = box.tail12345" + ".ts.net, ipv6 = " + "fd7a:" + "115c:a1e0::1\n"
            )
            res = hygiene_scan.scan_repo(t, allow_path=None, vendored_path=None)
            rules = [f["rule"] for f in res["findings"]]
            self.assertEqual(rules.count("home-path"), 4, res["findings"])
            self.assertIn("ts-net", rules)
            self.assertIn("private-ipv6", rules)

    def test_pkg07_regex_bypasses_are_caught_without_false_positives(self):
        """Regression (PKG-07): catch uppercase/CIDR/trailing-:: ULAs, suffix-spoofed emails, and short/digit .local hosts."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ula_upper.txt").write_text("addr = " + "FD7A:" + "115C:A1E0::1\n")
            (t / "ula_cidr.txt").write_text("net = " + "fd00:" + ":1/64\n")
            (t / "ula_bare.txt").write_text("net = " + "fd00:" + ":\n")
            (t / "ula_multi_bare.txt").write_text("net = " + "fd7a:" + "115c:a1e0::\n")
            (t / "ula_multi_cidr48.txt").write_text("net = " + "fd7a:" + "115c:a1e0::/48\n")
            (t / "ula_multi_cidr32.txt").write_text("net = " + "fc00:" + "1234::/32\n")
            (t / "ula_two_hextet.txt").write_text("net = " + "fd12:" + "3456::\n")
            (t / "ula_url_bracket.txt").write_text("url = http://[" + "fd7a:" + "115c:a1e0::]:8790\n")
            (t / "email_spoof.txt").write_text("mail = user" + chr(64) + "example.com.evil.org\n")
            (t / "email_noreply_spoof.txt").write_text("mail = dev" + chr(64) + "users.noreply.github.com.evil.org\n")
            (t / "email_ok_period.txt").write_text("Contact user" + chr(64) + "example.com. Thanks.\n")
            (t / "mdns_digit.txt").write_text("host = http://" + "1box" + ".local:8080\n")
            (t / "mdns_onechar.txt").write_text("host = http://" + "a" + ".local:8080\n")

            res = hygiene_scan.scan_repo(t, allow_path=None, vendored_path=None, ancestry=False)
            by_file = {(f["path"], f["rule"]) for f in res["findings"]}
            self.assertIn(("ula_upper.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_cidr.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_bare.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_multi_bare.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_multi_cidr48.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_multi_cidr32.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_two_hextet.txt", "private-ipv6"), by_file)
            self.assertIn(("ula_url_bracket.txt", "private-ipv6"), by_file)
            self.assertIn(("email_spoof.txt", "email-address"), by_file)
            self.assertIn(("email_noreply_spoof.txt", "email-address"), by_file)
            self.assertNotIn(("email_ok_period.txt", "email-address"), by_file)
            self.assertIn(("mdns_digit.txt", "mdns-name"), by_file)
            self.assertIn(("mdns_onechar.txt", "mdns-name"), by_file)

    @staticmethod
    def _is_shallow_repo(repo: Path) -> bool:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def test_ancestry_guard_passes_on_public_repo_and_rejects_unrelated_root(self):
        if self._is_shallow_repo(ROOT):
            shallow_problems = hygiene_scan.check_ancestry(ROOT)
            self.assertEqual(len(shallow_problems), 1)
            self.assertEqual(shallow_problems[0]["rule"], "ancestry")
            self.assertIn("shallow", shallow_problems[0]["detail"])
        else:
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
        # cpu.yml shards run with default shallow checkout (fetch-depth: 1); hygiene.yml runs --check-ancestry with fetch-depth: 0.
        res = hygiene_scan.scan_repo(ROOT, ancestry=not self._is_shallow_repo(ROOT))
        self.assertEqual(res["findings"], [], f"unexpected hygiene findings: {res['findings'][:10]}")

    def test_tracker_id_rule_catches_leaks_and_allows_normal_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Construct synthetic strings dynamically so this test stays hygiene-clean itself.
            bad = {
                "bad_wave_2d.h": "// fast path (" + "W14" + "-28)\n",
                "bad_wave_1d.h": "// value proj (" + "W15" + "-4)\n",
                "bad_wave_0pad.h": "// zero-padded (" + "W05" + "-12a)\n",
                "bad_wave_under.h": "// foo_" + "W2" + "-20_bar\n",
                "bad_abs_dash.h": "// scout (" + "abs" + "-7 Rank 1)\n",
                "bad_abs_cap.h": "// scout (" + "Abs" + "3)\n",
            }
            for name, text in bad.items():
                (t / name).write_text(text)
            (t / "ok_code.h").write_text(
                "// W1 W2 W4A16 w1-16 abs(x) abs0 abs1 abs_diff H2D FP16\n"
                "int w = abs(-42); // w1_proj W2_norm\n"
            )
            res = hygiene_scan.scan_repo(t, allow_path=None, vendored_path=None, ancestry=False)
            self.assertEqual(
                {(f["path"], f["rule"]) for f in res["findings"]},
                {(name, "internal-tracker-id") for name in bad},
            )

    def test_copyleft_rule_catches_license_headers_and_allows_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            spdx, gnu = "SPDX-License-" + "Identifier: ", "GNU " + "{}General Public " + "License"
            bad = {
                "bad_agpl.h": "// " + spdx + "AGPL-3.0-only\n",
                "bad_gpl.py": "# " + spdx + "GPL-2.0-or-later\n",
                "bad_lgpl_expr.c": "/* " + spdx + "(MIT OR LGPL-2.1-only) */\n",
                "bad_gnu.txt": gnu.format("") + "\n",
                "bad_gnu_affero.txt": gnu.format("Affero ") + "\n",
                "bad_spdx_bare.h": "// " + spdx + "GPL\n",
                "bad_gnu_short.h": "// GNU " + "GPL, version 2\n",
                # The LGPL-2.1 notice breaks its license name across lines, and the scanner reads single lines.
                "bad_lgpl_wrap_end.c": " * the GNU Lesser General " + "Public\n * License as published\n",
                "bad_lgpl_wrap_start.c": " * See the GNU\n * Lesser General " + "Public License for details.\n",
            }
            for name, text in bad.items():
                (t / name).write_text(text)
            (t / "ok_apache.h").write_text("// " + spdx + "Apache-2.0\n")
            # A credit that names a project and its license must pass, whatever that license is.
            (t / "THIRD_PARTY.md").write_text(
                "Idea from [Cheblan/faf](https://github.com/Cheblan/faf) (AGPL-3.0-only).\n"
                "Idea from peonist-ai/halogen-flash-server.\n"
            )
            res = hygiene_scan.scan_repo(t, allow_path=None, vendored_path=None, ancestry=False)
            self.assertEqual(
                {(f["path"], f["rule"]) for f in res["findings"]},
                {(name, "copyleft-license-header") for name in bad},
            )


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
        checkout_block = re.search(
            r"-\s+uses:\s+actions/checkout@[0-9a-f]{40}[^\n]*\n((?:[ \t]{8,}[^\n]*\n)*)",
            wf,
        )
        self.assertIsNotNone(checkout_block)
        self.assertRegex(checkout_block.group(1), r"(?m)^[ \t]+persist-credentials:\s*false\b")
        self.assertIn("tools/ci/hygiene_scan.py --check-ancestry", wf)
        self.assertIn("tools/ci/check_links.py", wf)
        self.assertIn("tools/ci/check_docs_guide.py --strict", wf)
        self.assertIn("tools/ci/check_imports.py", wf)
        self.assertIn("tools/ci/check_vendored.py", wf)
        self.assertIn("tools/version_gate.py", wf)
        self.assertIn("tools/readme/readme_results.py --check", wf)
        self.assertIn("tools/readme/readme_charts.py --check", wf)
        self.assertIn("tools/readme/readme_budget.py", wf)
        self.assertIn("tools/ci/slop_rules/requirements.txt", wf)
        self.assertIn("--only-binary=:all:", wf)
        self.assertIn("--require-hashes", wf)
        self.assertIn("CRUCIBLE_REQUIRE_AST_GREP=1 python3 -I tools/ci/slop_ratchet.py --check", wf)
        self.assertIn(".gitleaks.toml", wf)
        # Regression (review A1): pinned direct gitleaks binary + SHA-256 verification, no broken action args.
        self.assertNotIn("gitleaks-action", wf)
        self.assertIn("GITLEAKS_SHA256:", wf)
        self.assertIn("sha256sum -c -", wf)
        refs = re.findall(r"uses:\s+(\S+)", wf)
        self.assertGreaterEqual(len(refs), 2)
        for ref in refs:
            self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$", f"unpinned action: {ref}")
        for timeout in (int(m) for m in re.findall(r"timeout-minutes:\s+(\d+)", wf)):
            self.assertLessEqual(timeout, 15)

    def test_readme_tools_pass_default_checks_and_hold_no_internal_refs(self):
        """Regression (review A2 + A3): default --check works on public root and no internal tracker refs remain."""
        for script in ("tools/readme/readme_results.py", "tools/readme/readme_charts.py"):
            proc = subprocess.run([sys.executable, "-I", str(ROOT / script), "--check"],
                                  cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{script} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}")
        help_proc = subprocess.run([sys.executable, "-I", str(ROOT / "tools/readme/stand_fill.py"), "--help"],
                                   cwd=ROOT, capture_output=True, text=True, check=True)
        forbidden = ("VISION row", "desk review", "desk number rule", "review dod-blocks", "review LOW",
                     "export.py", "export_check.sh", "private ref")
        for token in forbidden:
            self.assertNotIn(token, help_proc.stdout)
        for p in sorted((ROOT / "tools/readme").glob("*.py")):
            text = p.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"internal ref {token!r} found in {p.name}")


if __name__ == "__main__":
    unittest.main()
