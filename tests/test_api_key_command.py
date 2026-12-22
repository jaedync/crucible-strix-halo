"""./crucible api-key and crucible api-key: one contract, two programs (Python before the build, Rust after it).

The tests never print a key: a failure names the rule, not the content."""
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from crucible_cli_fakes import ROOT, make_repo, wire

from crucible_cli import cli, keyfile  # noqa: E402

KEY_LINE = re.compile(r"[A-Za-z0-9._~+/=-]{32,256}\n")


def rust_binary():
    """The newest built crucible binary that has the command, or None (a Python-only CI job)."""
    target = os.environ.get("CARGO_TARGET_DIR")
    names = [Path(target) / "debug/crucible"] if target else []
    names += [ROOT / "rust/target/debug/crucible", ROOT / "build/crucible"]
    for path in names:
        if path.is_file():
            done = subprocess.run([str(path), "api-key", "--help"], capture_output=True, text=True, timeout=60)
            if done.returncode == 0:
                return path
    return None


class Contract:
    """The same cases for each program. run(args, env, cwd) gives (exit code, all output)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name).resolve()
        self.home = self.t / "home"
        self.home.mkdir()
        self.default = self.home / ".config/crucible/api-key"

    def mode(self, path):
        return stat.S_IMODE(Path(path).stat().st_mode)

    def good(self, path, out):
        text = Path(path).read_text()
        self.assertTrue(KEY_LINE.fullmatch(text), "the file must hold one valid key and a new line")
        self.assertFalse(text.strip() in out, "the output must not hold the key")
        self.assertEqual(self.mode(path), 0o600)
        self.assertTrue(keyfile.check_key_file(path) is None)
        return text

    def test_makes_the_default_file_private_and_says_how_to_use_it(self):
        old = os.umask(0)
        self.addCleanup(os.umask, old)
        code, out = self.run_it()
        self.assertEqual(code, 0, out)
        self.good(self.default, out)
        self.assertEqual(self.mode(self.default.parent), 0o700)
        self.assertIn(f"--api-key-file {self.default}", out)
        self.assertIn("setup --api-key", out)
        self.assertEqual([p.name for p in self.default.parent.iterdir()], ["api-key"])

    def test_xdg_config_home_moves_the_default(self):
        code, out = self.run_it(env={"XDG_CONFIG_HOME": str(self.t / "xdg")})
        self.assertEqual(code, 0, out)
        self.good(self.t / "xdg/crucible/api-key", out)
        code, out = self.run_it(env={"XDG_CONFIG_HOME": "relative"})
        self.assertEqual(code, 0, out)
        self.good(self.default, out)

    def test_a_valid_file_stays_and_force_rotates_it(self):
        _, out = self.run_it()
        first = self.good(self.default, out)
        code, out = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertTrue(self.good(self.default, out) == first, "the key must not change without --force")
        self.assertIn("did not change", out)
        code, out = self.run_it("--force")
        self.assertEqual(code, 0, out)
        self.assertFalse(self.good(self.default, out) == first, "--force must make a new key")
        self.assertIn("Restart the server", out)
        self.assertEqual([p.name for p in self.default.parent.iterdir()], ["api-key"])

    def test_path_option_in_both_forms_and_a_relative_path(self):
        for args in (("--path", str(self.t / "a/k1")), (f"--path={self.t / 'a/k2'}",), ("--path", "a/../a/k3")):
            code, out = self.run_it(*args)
            self.assertEqual(code, 0, out)
        for name in ("k1", "k2", "k3"):
            self.good(self.t / "a" / name, out)
        self.assertIn(f"--api-key-file {self.t / 'a/k3'}", out)
        self.assertNotIn("setup --api-key", out)
        self.assertFalse(self.default.exists())

    def test_a_path_with_a_space_is_quoted(self):
        code, out = self.run_it("--path", str(self.t / "my keys/k"))
        self.assertEqual(code, 0, out)
        self.assertIn(f"--api-key-file '{self.t / 'my keys/k'}'", out)

    def test_bad_files_are_errors_with_the_rule_and_stay_as_they_are(self):
        path = self.t / "k"
        for text, mode, words in (("short\n", 0o600, "does not hold a valid key"), ("a" * 40 + "\n", 0o644, "chmod 600"),
                                  ("a" * 2000, 0o600, "larger than 1024 bytes"), ("", 0o600, "does not hold a valid key")):
            with self.subTest(words=words):
                path.write_text(text)
                path.chmod(mode)
                code, out = self.run_it("--path", str(path))
                self.assertEqual(code, 1, out)
                self.assertIn(words, out)
                if "chmod" not in words:
                    self.assertIn("api-key --force", out)
                self.assertEqual((path.read_text(), self.mode(path)), (text, mode))
        path.chmod(0o644)
        code, out = self.run_it("--path", str(path), "--force")
        self.assertEqual(code, 0, out)
        self.good(path, out)

    def test_links_and_folders_are_refused_also_with_force(self):
        (self.t / "real/sub").mkdir(parents=True)
        (self.t / "target").write_text("mine\n")
        (self.t / "real/k").symlink_to(self.t / "target")
        (self.t / "real/gone").symlink_to(self.t / "nothing")
        (self.t / "link").symlink_to(self.t / "real")
        for name in ("real/k", "real/gone", "link/new", "link/sub/new"):
            for force in ((), ("--force",)):
                with self.subTest(name=name, force=force):
                    code, out = self.run_it("--path", str(self.t / name), *force)
                    self.assertEqual(code, 1, out)
                    self.assertIn("symbolic link", out)
        code, out = self.run_it("--path", str(self.t / "real/sub"), "--force")
        self.assertEqual(code, 1, out)
        self.assertIn("not a regular file", out)
        self.assertEqual((self.t / "target").read_text(), "mine\n")
        self.assertFalse((self.t / "nothing").exists())
        self.assertEqual(sorted(p.name for p in (self.t / "real").iterdir()), ["gone", "k", "sub"])
        self.assertEqual(list((self.t / "real/sub").iterdir()), [])

    def test_only_the_default_folder_gets_mode_0700_when_it_exists(self):
        self.default.parent.mkdir(parents=True)
        self.default.parent.chmod(0o755)
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(self.mode(self.default.parent), 0o700)
        (self.t / "shared").mkdir()
        (self.t / "shared").chmod(0o755)
        self.assertEqual(self.run_it("--path", str(self.t / "shared/k"))[0], 0)
        self.assertEqual(self.mode(self.t / "shared"), 0o755)

    def test_bad_options_exit_2(self):
        for args in (("--path",), ("--path", ""), ("--path", f"{self.t}/"), ("--nope",), ("extra",)):
            with self.subTest(args=args):
                self.assertEqual(self.run_it(*args)[0], 2)
        self.assertFalse(self.default.exists())


class PythonCommandTest(Contract, unittest.TestCase):
    def run_it(self, *args, env=None):
        import contextlib
        import io
        host = wire(self.t, env=env)
        err, cwd = io.StringIO(), os.getcwd()
        os.chdir(self.t)
        try:
            with contextlib.redirect_stderr(err):
                code = cli.main(["api-key", *args], host=host, repo=make_repo(self.t))
        except SystemExit as stop:
            code = stop.code
        finally:
            os.chdir(cwd)
        self.assertEqual((host.runner.calls, host.http.gets), ([], []), "api-key starts no program and no request")
        return code, "\n".join(host.lines) + err.getvalue()

    def test_it_makes_nothing_in_the_checkout(self):
        repo = make_repo(self.t)
        before = sorted(repo.rglob("*"))
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(sorted(repo.rglob("*")), before)

    def test_the_real_launcher_works_without_a_build(self):
        done = subprocess.run([sys.executable, str(ROOT / "crucible"), "api-key"], capture_output=True, text=True, timeout=60,
                              env={"HOME": str(self.home), "PATH": os.environ["PATH"]})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.good(self.default, done.stdout + done.stderr)


@unittest.skipUnless(rust_binary(), "no crucible binary is built here")
class RustCommandTest(Contract, unittest.TestCase):
    def run_it(self, *args, env=None):
        done = subprocess.run([str(rust_binary()), "api-key", *args], capture_output=True, text=True, timeout=60, cwd=self.t,
                              env={"HOME": str(self.home), "PATH": os.environ["PATH"], **(env or {})})
        return done.returncode, done.stdout + done.stderr

    def test_both_programs_print_the_same_text(self):
        for args in ((), (), ("--force",)):
            results = []
            for runner in (PythonCommandTest.run_it, type(self).run_it):
                saved = self.home / "saved"
                if self.default.parent.exists():
                    shutil.copytree(self.default.parent, saved, dirs_exist_ok=True)
                code, out = runner(self, *args)
                results.append((code, re.sub(r"\S*/crucible (serve|setup|start)", r"./crucible \1", out).strip()))
                if saved.exists() and len(results) == 1:
                    shutil.rmtree(self.default.parent)
                    shutil.copytree(saved, self.default.parent)
                elif len(results) == 1:
                    shutil.rmtree(self.default.parent)
            self.assertEqual(results[0], results[1], args)


if __name__ == "__main__":
    unittest.main()
