"""Unit tests for the TMPDIR/TEMP/TMP directory guard in ./crucible doctor.

Covers Issue #17: exporting TEMP=1.0 (or any non-directory / inaccessible path) poisons ROCm/HIP
temp directory resolution and triggers a misleading out-of-memory failure at hipStreamCreateWithFlags.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

from crucible_cli_fakes import make_repo, wire
from crucible_cli import cli, doctor, settings as settings_mod


class DoctorTempEnvTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Path(self._tmp.name)
        self.repo = make_repo(self.t)

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, host):
        s = settings_mod.build(self.repo, host)
        return {r.id: r for r in doctor.run_checks(host, s)}

    def test_unset_temp_env_vars_pass(self):
        host = wire(self.t)
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "pass")
        self.assertIn("/tmp", res.detail)

    def test_empty_string_temp_env_vars_pass(self):
        host = wire(self.t, env={"TMPDIR": "", "TEMP": "", "TMP": ""})
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "pass")

    def test_valid_writable_directory_passes(self):
        valid_dir = self.t / "good_tmp"
        valid_dir.mkdir()
        host = wire(self.t, env={"TMPDIR": str(valid_dir), "TEMP": str(valid_dir)})
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "pass")
        self.assertIn(f"TMPDIR={valid_dir}", res.detail)
        self.assertIn(f"TEMP={valid_dir}", res.detail)

    def test_nonexistent_temp_value_fails_and_blocks_start(self):
        # Exact Issue #17 repro: TEMP=1.0 exported as sampling temperature.
        host = wire(self.t, env={"TEMP": "1.0"})
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "fail")
        self.assertIn("start", res.blocks)
        self.assertIn("TEMP", res.detail)
        self.assertIn("1.0", res.detail)
        self.assertIn("ROCm/HIP", res.fix)
        self.assertIn("unset TEMP", res.fix)
        self.assertNotIn("\u2014", res.detail + res.fix)

    def test_regular_file_not_directory_fails(self):
        not_a_dir = self.t / "a_file"
        not_a_dir.write_text("hello\n")
        host = wire(self.t, env={"TMP": str(not_a_dir)})
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "fail")
        self.assertIn("start", res.blocks)
        self.assertIn("TMP", res.detail)
        self.assertIn("not a directory", res.detail)
        self.assertIn("unset TMP", res.fix)

    def test_unwritable_directory_via_host_access_check_fails(self):
        ro_dir = self.t / "readonly_tmp"
        ro_dir.mkdir()
        host = wire(self.t, env={"TMPDIR": str(ro_dir)})
        host.can_access = lambda p, mode: Path(p) != ro_dir
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "fail")
        self.assertIn("start", res.blocks)
        self.assertIn("TMPDIR", res.detail)
        self.assertIn("writable", res.detail)
        self.assertIn("unset TMPDIR", res.fix)

    def test_unwritable_and_unreadable_directory_real_permissions_fail_non_root(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses discretionary directory permission bits")
        for label, mode in (("readonly_0555", 0o555), ("noaccess_0000", 0o000)):
            with self.subTest(case=label):
                locked = self.t / label
                locked.mkdir()
                locked.chmod(mode)
                try:
                    host = wire(self.t, env={"TEMP": str(locked)})
                    host.can_access = os.access
                    res = self._run(host)["temp-env"]
                    self.assertEqual(res.status, "fail")
                    self.assertIn("start", res.blocks)
                    self.assertIn("TEMP", res.detail)
                finally:
                    locked.chmod(0o700)

    def test_multiple_invalid_vars_all_reported(self):
        host = wire(self.t, env={"TMPDIR": str(self.t / "missing_a"), "TEMP": "1.0", "TMP": ""})
        res = self._run(host)["temp-env"]
        self.assertEqual(res.status, "fail")
        self.assertIn("TMPDIR", res.detail)
        self.assertIn("TEMP", res.detail)
        self.assertNotIn("TMP=", res.detail)
        self.assertIn("unset TMPDIR TEMP", res.fix)

    def test_for_start_returns_ex_config_when_temp_invalid(self):
        host = wire(self.t, env={"TEMP": "1.0"})
        s = settings_mod.build(self.repo, host)
        check_file = self.t / "last-start-check.json"
        code = doctor.for_start(host, s, quiet=True, check_file=check_file)
        self.assertEqual(code, doctor.EX_CONFIG)
        data = json.loads(check_file.read_text())
        self.assertIn("temp-env", [item["id"] for item in data["failed"]])

    def test_cli_doctor_json_keeps_key_file_last_and_reports_temp_env(self):
        host = wire(self.t, env={"TEMP": "1.0"})
        code = cli.main(["doctor", "--json", "--no-disk-check"], host=host, repo=self.repo)
        self.assertEqual(code, 1)
        data = json.loads("\n".join(host.lines))
        by_id = {c["id"]: c for c in data["checks"]}
        self.assertEqual(by_id["temp-env"]["status"], "fail")
        self.assertEqual(data["checks"][-1]["id"], "key-file")

    def test_non_utf8_surrogates_and_control_chars_are_escaped_safely(self):
        # H1 regression: surrogateescape bytes and ANSI/newline control chars must not crash UTF-8 output or inject lines.
        ctrl_dir = self.t / "dir\x1b[31mRED\nfake"
        ctrl_dir.mkdir()
        host = wire(self.t, env={"TEMP": str(ctrl_dir)})
        s = settings_mod.build(self.repo, host)
        checks = doctor.run_checks(host, s)
        rendered = doctor.format_text(checks)
        rendered.encode("utf-8")
        res = {r.id: r for r in checks}["temp-env"]
        self.assertEqual(res.status, "pass")
        self.assertNotIn("\x1b", res.detail)
        self.assertNotIn("\n", res.detail)

        # Surrogate byte in a missing path and in a real directory path (via os.fsdecode on Linux).
        bad_surr = os.fsdecode(b"/nonexistent-\xff-dir")
        host_bad = wire(self.t, env={"TEMP": bad_surr})
        checks_bad = doctor.run_checks(host_bad, settings_mod.build(self.repo, host_bad))
        doctor.format_text(checks_bad).encode("utf-8")
        self.assertEqual({r.id: r for r in checks_bad}["temp-env"].status, "fail")

        surr_dir = os.fsdecode(os.fsencode(self.t) + b"/dir_\xff")
        os.mkdir(surr_dir)
        host_ok = wire(self.t, env={"TEMP": surr_dir})
        checks_ok = doctor.run_checks(host_ok, settings_mod.build(self.repo, host_ok))
        doctor.format_text(checks_ok).encode("utf-8")
        self.assertEqual({r.id: r for r in checks_ok}["temp-env"].status, "pass")

    def test_symlinks_and_enotdir_paths(self):
        real_dir = self.t / "real_dir"
        real_dir.mkdir()
        plain_file = self.t / "plain_file"
        plain_file.write_text("x\n")

        link_dir = self.t / "link_dir"
        link_dir.symlink_to(real_dir)
        self.assertEqual(self._run(wire(self.t, env={"TEMP": str(link_dir)}))["temp-env"].status, "pass")

        link_file = self.t / "link_file"
        link_file.symlink_to(plain_file)
        res_file = self._run(wire(self.t, env={"TEMP": str(link_file)}))["temp-env"]
        self.assertEqual(res_file.status, "fail")
        self.assertIn("not a directory", res_file.detail)

        broken_link = self.t / "broken_link"
        broken_link.symlink_to(self.t / "missing_target")
        self.assertEqual(self._run(wire(self.t, env={"TEMP": str(broken_link)}))["temp-env"].status, "fail")

        enotdir = plain_file / "child"
        res_enotdir = self._run(wire(self.t, env={"TMP": str(enotdir)}))["temp-env"]
        self.assertEqual(res_enotdir.status, "fail")
        self.assertIn("not a directory", res_enotdir.detail)


if __name__ == "__main__":
    unittest.main()
