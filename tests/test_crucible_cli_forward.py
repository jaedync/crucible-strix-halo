"""Tests for ./crucible forwarding serve, pull, list, and fetch-mtp to build/crucible with private ROCm LD_LIBRARY_PATH."""
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from crucible_cli_fakes import ROOT, make_repo, wire  # noqa: E402

from crucible_cli import cli  # noqa: E402
from crucible_cli.commands import command_text  # noqa: E402

HIP_LIB = "libamdhip64.so.7"
HIP_VER_LIB = "libamdhip64.so.7.17.26434"


def _make_fake_binary(path, body="#!/bin/sh\nexit 0\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_private_rocm(repo, filename=HIP_LIB):
    lib = Path(repo) / ".crucible" / "rocm-runtime" / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    if filename is not None:
        (lib / filename).write_text("", encoding="utf-8")
    return lib


class ForwardUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.repo = make_repo(self.t)

    def test_help_lists_serve_pull_and_list(self):
        help_text = cli.parser(repo=self.repo).format_help()
        for cmd in ("serve", "pull", "list"):
            self.assertIn(command_text(self.repo, cmd), help_text)
        parsed = cli.parser(repo=self.repo).parse_args(["serve", "nemochonk"])
        self.assertEqual(parsed.cmd, "serve")

    def test_forwards_serve_pull_list_and_fetch_mtp_verbatim(self):
        binary = _make_fake_binary(self.repo / "build" / "crucible")
        cases = (
            ["serve", "nemochonk", "--port", "8791", "--ctx=131072", "--no-state-dir"],
            ["serve", "--help"],
            ["serve", "-h"],
            ["pull", "qwen4", "--limit-rate", "60M", "--force-space"],
            ["pull", "--help"],
            ["list", "--json", "--dir", "/tmp/checkpoints"],
            ["list", "--help"],
            ["fetch-mtp", "/tmp/target", "--revision", "1207", "--offline"],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                host = wire(self.t)
                rc = cli.main(argv, host=host, repo=self.repo)
                self.assertEqual(rc, 0, "\n".join(host.lines))
                self.assertEqual(len(host.runner.execed), 1)
                self.assertEqual(host.runner.execed[0]["argv"], [os.path.abspath(binary), *argv])

    def test_falls_back_to_rust_release_binary_when_build_crucible_missing(self):
        release = _make_fake_binary(self.repo / "rust" / "target" / "release" / "crucible")
        host = wire(self.t)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["argv"], [os.path.abspath(release), "serve", "nemochonk"])

        built = _make_fake_binary(self.repo / "build" / "crucible")
        host2 = wire(self.t)
        rc2 = cli.main(["serve", "nemochonk"], host=host2, repo=self.repo)
        self.assertEqual(rc2, 0)
        self.assertEqual(host2.runner.execed[0]["argv"], [os.path.abspath(built), "serve", "nemochonk"])

    def test_missing_binary_reports_clear_error_without_exec(self):
        host = wire(self.t)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        out = "\n".join(host.lines)
        self.assertEqual(rc, 1)
        self.assertEqual(host.runner.execed, [])
        self.assertIn("build/crucible", out)
        self.assertIn(command_text(self.repo, "setup"), out)

    def test_prepends_private_rocm_lib_when_unset_or_existing_and_avoids_duplicates(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        lib = _make_private_rocm(self.repo, HIP_LIB)
        lib_abs = os.path.abspath(lib)

        # Unset LD_LIBRARY_PATH
        host = wire(self.t)
        env_before = dict(host.env)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], lib_abs)
        self.assertEqual(host.env, env_before)  # host.env not mutated

        # Existing LD_LIBRARY_PATH -> prepended
        host2 = wire(self.t, env={"LD_LIBRARY_PATH": "/custom/lib:/opt/extra"})
        rc2 = cli.main(["pull", "qwen4"], host=host2, repo=self.repo)
        self.assertEqual(rc2, 0)
        self.assertEqual(host2.runner.execed[0]["env"]["LD_LIBRARY_PATH"], f"{lib_abs}:/custom/lib:/opt/extra")

        # Already present (including with trailing slash) -> not duplicated
        host3 = wire(self.t, env={"LD_LIBRARY_PATH": f"{lib_abs}/:/custom/lib"})
        rc3 = cli.main(["list", "--json"], host=host3, repo=self.repo)
        self.assertEqual(rc3, 0)
        self.assertEqual(host3.runner.execed[0]["env"]["LD_LIBRARY_PATH"], f"{lib_abs}/:/custom/lib")

    def test_prepends_private_rocm_with_versioned_hip_soname(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        lib = _make_private_rocm(self.repo, HIP_VER_LIB)
        host = wire(self.t)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], os.path.abspath(lib))

    def test_does_not_modify_ld_library_path_without_usable_private_hip_lib(self):
        _make_fake_binary(self.repo / "build" / "crucible")

        # No .crucible/rocm-runtime directory at all
        host = wire(self.t, env={"LD_LIBRARY_PATH": "/existing/lib"})
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host, repo=self.repo), 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], "/existing/lib")

        # Empty .crucible/rocm-runtime/lib
        _make_private_rocm(self.repo, filename=None)
        host2 = wire(self.t)
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host2, repo=self.repo), 0)
        self.assertNotIn("LD_LIBRARY_PATH", host2.runner.execed[0]["env"])

        # Unrelated library or incompatible SONAME 6
        _make_private_rocm(self.repo, filename="libother.so.1")
        _make_private_rocm(self.repo, filename="libamdhip64.so.6")
        host3 = wire(self.t)
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host3, repo=self.repo), 0)
        self.assertNotIn("LD_LIBRARY_PATH", host3.runner.execed[0]["env"])

    def test_root_guard_allows_list_and_help_but_refuses_serve_and_pull(self):
        _make_fake_binary(self.repo / "build" / "crucible")

        for argv in (["serve", "nemochonk"], ["pull", "qwen4"], ["serve", "--", "--help"]):
            host = wire(self.t)
            host.uid = 0
            rc = cli.main(argv, host=host, repo=self.repo)
            self.assertEqual(rc, 2)
            self.assertEqual(host.runner.execed, [])
            self.assertIn("without sudo", "\n".join(host.lines))

        for argv in (["list", "--json"], ["serve", "--help"], ["pull", "-h"]):
            host = wire(self.t)
            host.uid = 0
            rc = cli.main(argv, host=host, repo=self.repo)
            self.assertEqual(rc, 0, argv)
            self.assertEqual(len(host.runner.execed), 1, argv)

    def test_models_keeps_python_catalog_behavior_even_when_binary_exists(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        host = wire(self.t)
        rc = cli.main(["models", "--json"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed, [])
        payload = json.loads("\n".join(host.lines))
        self.assertIn("models", payload)
        self.assertTrue(any(m["alias"] == "nemochonk" for m in payload["models"]))


class ForwardSubprocessTest(unittest.TestCase):
    """End-to-end tests invoking the real ./crucible entrypoint against a fake executable build/crucible."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "install"
        self.repo.mkdir()
        wrapper = self.repo / "crucible"
        wrapper.write_text((ROOT / "crucible").read_text(encoding="utf-8"), encoding="utf-8")
        wrapper.chmod(0o755)
        os.symlink(ROOT / "tools", self.repo / "tools")

    def _install_probe_binary(self, exit_code=0):
        script = (
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv, 'ld': os.environ.get('LD_LIBRARY_PATH')}))\n"
            f"sys.exit({exit_code})\n"
        )
        return _make_fake_binary(self.repo / "build" / "crucible", script)

    def _run(self, args, env=None):
        run_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        if env:
            run_env.update(env)
        return subprocess.run(
            [str(self.repo / "crucible"), *args],
            cwd=self.repo,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_real_exec_forwards_argv_ld_library_path_and_exit_code(self):
        binary = self._install_probe_binary(exit_code=42)
        lib = _make_private_rocm(self.repo, HIP_LIB)

        res = self._run(["serve", "nemochonk", "--port", "8791", "--offline"], env={"LD_LIBRARY_PATH": "/user/lib"})
        self.assertEqual(res.returncode, 42, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["argv"], [os.path.abspath(binary), "serve", "nemochonk", "--port", "8791", "--offline"])
        self.assertEqual(data["ld"], f"{os.path.abspath(lib)}:/user/lib")

    def test_real_exec_forwards_help_pull_and_list_without_python_argparse_interception(self):
        binary = self._install_probe_binary(exit_code=0)

        for args in (["serve", "--help"], ["pull", "qwen4", "--limit-rate", "60M"], ["list", "--json"]):
            with self.subTest(args=args):
                res = self._run(args)
                self.assertEqual(res.returncode, 0, res.stderr)
                data = json.loads(res.stdout)
                self.assertEqual(data["argv"], [os.path.abspath(binary), *args])
                self.assertIsNone(data["ld"])

    def test_real_exec_delivers_sigterm_directly_to_target_process(self):
        ready = self.repo / "ready.flag"
        got_sig = self.repo / "sigterm.flag"
        script = (
            f"#!{sys.executable}\n"
            "import pathlib, signal, sys, time\n"
            f"got = pathlib.Path({str(got_sig)!r})\n"
            "def on_term(signum, frame):\n"
            "    got.write_text('term')\n"
            "    sys.exit(143)\n"
            "signal.signal(signal.SIGTERM, on_term)\n"
            f"pathlib.Path({str(ready)!r}).write_text('ok')\n"
            "time.sleep(30)\n"
        )
        _make_fake_binary(self.repo / "build" / "crucible", script)

        proc = subprocess.Popen(
            [str(self.repo / "crucible"), "serve", "nemochonk"],
            cwd=self.repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(proc.kill)
        deadline = time.monotonic() + 10.0
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(ready.exists(), "target process did not start")
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10)
        self.assertEqual(rc, 143)
        self.assertTrue(got_sig.exists())

    def test_real_exec_handles_missing_and_non_executable_binary_cleanly(self):
        res_missing = self._run(["serve", "nemochonk"])
        self.assertEqual(res_missing.returncode, 1)
        self.assertIn("build/crucible", res_missing.stdout + res_missing.stderr)
        self.assertNotIn("Traceback", res_missing.stderr)

        binary = self._install_probe_binary(exit_code=0)
        binary.chmod(stat.S_IRUSR | stat.S_IWUSR)
        res_noexec = self._run(["serve", "nemochonk"])
        self.assertEqual(res_noexec.returncode, 126)
        self.assertNotIn("Traceback", res_noexec.stderr)


if __name__ == "__main__":
    unittest.main()
