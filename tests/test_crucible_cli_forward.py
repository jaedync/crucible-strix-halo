"""Tests for ./crucible forwarding serve, pull, list, and fetch-mtp to build/crucible with private ROCm LD_LIBRARY_PATH."""
import errno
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

from crucible_cli_fakes import FakeRunner, ROOT, make_repo, wire  # noqa: E402

from crucible_cli import cli, launcher, rocm  # noqa: E402
from crucible_cli.commands import command_text  # noqa: E402
from crucible_cli.host import Host  # noqa: E402
from crucible_cli.runner import Runner  # noqa: E402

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

    def test_leading_double_dash_forwards_instead_of_falling_into_setup(self):
        binary = _make_fake_binary(self.repo / "build" / "crucible")
        for argv in (["--", "serve", "nemochonk"], ["--", "pull", "qwen4"], ["--", "list", "--json"]):
            with self.subTest(argv=argv):
                host = wire(self.t)
                rc = cli.main(argv, host=host, repo=self.repo)
                self.assertEqual(rc, 0, "\n".join(host.lines))
                self.assertEqual(len(host.runner.execed), 1)
                self.assertEqual(host.runner.execed[0]["argv"], [os.path.abspath(binary), *argv[1:]])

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

    def test_exec_oserror_maps_non_executable_errnos_to_126_and_others_to_127(self):
        _make_fake_binary(self.repo / "build" / "crucible")

        class FailingExecRunner(FakeRunner):
            def __init__(self, err):
                super().__init__()
                self.err = err

            def exec(self, argv, env=None):
                raise OSError(self.err, os.strerror(self.err))

        for code, expected in (
            (errno.EACCES, 126),
            (errno.ENOEXEC, 126),
            (errno.EISDIR, 126),
            (errno.ETXTBSY, 126),
            (errno.ENOENT, 127),
        ):
            with self.subTest(err=code):
                host = wire(self.t, runner=FailingExecRunner(code))
                rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
                self.assertEqual(rc, expected)
                self.assertTrue(any("Failed to run" in line for line in host.lines))

    def test_prepends_private_rocm_lib_when_system_rocm_absent_or_old_and_avoids_duplicates(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        lib = _make_private_rocm(self.repo, HIP_LIB)
        lib_abs = os.path.abspath(lib)

        # No system ROCm, unset LD_LIBRARY_PATH
        host = wire(self.t, rocm=False, hipcc=False)
        env_before = dict(host.env)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], lib_abs)
        self.assertEqual(host.env, env_before)  # host.env not mutated

        # Old system ROCm 7.2.4, existing LD_LIBRARY_PATH -> prepended
        host2 = wire(self.t, version="7.2.4", env={"LD_LIBRARY_PATH": "/custom/lib:/opt/extra"})
        rc2 = cli.main(["pull", "qwen4"], host=host2, repo=self.repo)
        self.assertEqual(rc2, 0)
        self.assertEqual(host2.runner.execed[0]["env"]["LD_LIBRARY_PATH"], f"{lib_abs}:/custom/lib:/opt/extra")

        # Already present (including with trailing slash) -> not duplicated
        host3 = wire(self.t, rocm=False, hipcc=False, env={"LD_LIBRARY_PATH": f"{lib_abs}/:/custom/lib"})
        rc3 = cli.main(["list", "--json"], host=host3, repo=self.repo)
        self.assertEqual(rc3, 0)
        self.assertEqual(host3.runner.execed[0]["env"]["LD_LIBRARY_PATH"], f"{lib_abs}/:/custom/lib")

    def test_does_not_override_supported_system_rocm_with_private_runtime(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        _make_private_rocm(self.repo, HIP_LIB)

        for version in ("10.2.0", "10.3.0"):
            with self.subTest(version=version):
                host = wire(self.t, version=version, env={"LD_LIBRARY_PATH": "/user/lib"})
                rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
                self.assertEqual(rc, 0)
                self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], "/user/lib")

        # Supported ROCm 10.2 supplied via LD_LIBRARY_PATH also wins over private fallback
        env_rocm = self.t / "env-rocm-10-2"
        env_rocm.mkdir()
        (env_rocm / HIP_VER_LIB).write_text("", encoding="utf-8")
        host_env = wire(self.t, rocm=False, hipcc=False, env={"LD_LIBRARY_PATH": str(env_rocm)})
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host_env, repo=self.repo), 0)
        self.assertEqual(host_env.runner.execed[0]["env"]["LD_LIBRARY_PATH"], str(env_rocm))

    def test_prepends_private_rocm_with_versioned_hip_soname(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        lib = _make_private_rocm(self.repo, HIP_VER_LIB)
        host = wire(self.t, rocm=False, hipcc=False)
        rc = cli.main(["serve", "nemochonk"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], os.path.abspath(lib))

    def test_skips_prepending_private_rocm_lib_when_path_contains_colon(self):
        colon_repo = self.t / "install:with:colon"
        colon_repo.mkdir()
        _make_fake_binary(colon_repo / "build" / "crucible")
        _make_private_rocm(colon_repo, HIP_LIB)

        host = wire(self.t, rocm=False, hipcc=False, env={"LD_LIBRARY_PATH": "/existing/lib"})
        rc = cli.main(["serve", "nemochonk"], host=host, repo=colon_repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], "/existing/lib")

        host2 = wire(self.t, rocm=False, hipcc=False)
        rc2 = cli.main(["serve", "nemochonk"], host=host2, repo=colon_repo)
        self.assertEqual(rc2, 0)
        self.assertNotIn("LD_LIBRARY_PATH", host2.runner.execed[0]["env"])

    def test_does_not_modify_ld_library_path_without_usable_private_hip_lib(self):
        _make_fake_binary(self.repo / "build" / "crucible")

        # No .crucible/rocm-runtime directory at all
        host = wire(self.t, rocm=False, hipcc=False, env={"LD_LIBRARY_PATH": "/existing/lib"})
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host, repo=self.repo), 0)
        self.assertEqual(host.runner.execed[0]["env"]["LD_LIBRARY_PATH"], "/existing/lib")

        # Empty .crucible/rocm-runtime/lib
        _make_private_rocm(self.repo, filename=None)
        host2 = wire(self.t, rocm=False, hipcc=False)
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host2, repo=self.repo), 0)
        self.assertNotIn("LD_LIBRARY_PATH", host2.runner.execed[0]["env"])

        # Unrelated library or incompatible SONAME 6
        _make_private_rocm(self.repo, filename="libother.so.1")
        _make_private_rocm(self.repo, filename="libamdhip64.so.6")
        host3 = wire(self.t, rocm=False, hipcc=False)
        self.assertEqual(cli.main(["serve", "nemochonk"], host=host3, repo=self.repo), 0)
        self.assertNotIn("LD_LIBRARY_PATH", host3.runner.execed[0]["env"])

    def test_root_guard_blocks_write_commands_and_option_value_help_bypasses(self):
        _make_fake_binary(self.repo / "build" / "crucible")

        blocked = (
            ["serve", "nemochonk"],
            ["pull", "qwen4"],
            ["serve", "--", "--help"],
            ["fetch-mtp", "/tmp/t", "--from-local", "--help"],
            ["serve", "nemochonk", "--engine", "--help"],
            ["pull", "qwen4", "--limit-rate", "-h"],
        )
        for argv in blocked:
            with self.subTest(blocked=argv):
                host = wire(self.t)
                host.uid = 0
                rc = cli.main(argv, host=host, repo=self.repo)
                self.assertEqual(rc, 2)
                self.assertEqual(host.runner.execed, [])
                self.assertIn("without sudo", "\n".join(host.lines))

        for argv in (["list", "--json"], ["serve", "--help"], ["pull", "-h"]):
            with self.subTest(allowed=argv):
                host = wire(self.t)
                host.uid = 0
                rc = cli.main(argv, host=host, repo=self.repo)
                self.assertEqual(rc, 0, argv)
                self.assertEqual(len(host.runner.execed), 1, argv)
                self.assertEqual(host.runner.execed[0]["env"].get("CRUCIBLE_NO_UPDATE_CHECK"), "1")

        # Non-root runs do not inject CRUCIBLE_NO_UPDATE_CHECK
        host_user = wire(self.t)
        self.assertEqual(cli.main(["list", "--json"], host=host_user, repo=self.repo), 0)
        self.assertNotIn("CRUCIBLE_NO_UPDATE_CHECK", host_user.runner.execed[0]["env"])

    def test_models_keeps_python_catalog_behavior_even_when_binary_exists(self):
        _make_fake_binary(self.repo / "build" / "crucible")
        host = wire(self.t)
        rc = cli.main(["models", "--json"], host=host, repo=self.repo)
        self.assertEqual(rc, 0)
        self.assertEqual(host.runner.execed, [])
        payload = json.loads("\n".join(host.lines))
        self.assertIn("models", payload)
        self.assertTrue(any(m["alias"] == "nemochonk" for m in payload["models"]))


class StartupImportTest(unittest.TestCase):
    """Which modules each command loads: the start time of ./crucible is mostly import time."""

    def _loaded(self, code):
        """The names in sys.modules that CODE prints with report(), in a fresh interpreter."""
        script = ("import sys\n"
                  f"sys.path.insert(0, {str(ROOT / 'tools')!r})\n"
                  "def report(*_args, **_kwargs):\n"
                  "    print(' '.join(sys.modules))\n"
                  "    sys.stdout.flush()\n"
                  "    sys.exit(0)\n" + code)
        res = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        return set(res.stdout.split())

    def test_a_forwarded_command_loads_only_the_launcher_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_binary(Path(tmp) / "build" / "crucible")
            loaded = self._loaded("import os\nos.execvpe = report\n"
                                  "from crucible_cli.launcher import main\n"
                                  f"main(['serve', '--help'], repo={tmp!r})\n")
        package = {name for name in loaded if name.startswith("crucible_cli.")}
        self.assertEqual(package, {f"crucible_cli.{name}" for name in ("launcher", "rocm", "runner", "commands")})
        for name in ("argparse", "dataclasses", "typing", "subprocess", "socket", "http.client", "ssl"):
            self.assertNotIn(name, loaded)

    def test_the_parser_loads_no_module_of_doctor_setup_or_update(self):
        loaded = self._loaded("from crucible_cli import cli\ncli.parser().format_help()\nreport()\n")
        for name in ("doctor", "steps", "update", "runtime", "launch", "kernelparams", "http"):
            self.assertNotIn(f"crucible_cli.{name}", loaded)
        self.assertNotIn("http.client", loaded)

    def test_an_update_loads_every_module_before_it_starts(self):
        # The update exchanges the package folder while it runs. A later import would read a file of the other release.
        # The profile hook stops at the call of run_update, so this test itself imports no module but cli.
        loaded = self._loaded("import os\nos.geteuid = lambda: 1000\n"
                              "from crucible_cli import cli\n"
                              "def stop_at_update(frame, event, _arg):\n"
                              "    if event == 'call' and frame.f_code.co_name == 'run_update':\n"
                              "        sys.setprofile(None)\n"
                              "        report()\n"
                              "sys.setprofile(stop_at_update)\n"
                              "cli.main(['update', '--yes'])\n"
                              "raise SystemExit('run_update was not called')\n")
        package = {f"crucible_cli.{p.stem}" for p in (ROOT / "tools/crucible_cli").glob("*.py") if p.stem != "__init__"}
        self.assertEqual(package - loaded, set())

    def test_the_forward_host_has_the_values_of_the_real_host(self):
        real, small = Host.real(), launcher.ForwardHost()
        for name in ("uid", "env", "rocm", "out"):
            self.assertEqual(getattr(small, name), getattr(real, name), name)
        self.assertIsNot(small.env, os.environ)
        self.assertIs(type(small.runner), Runner)
        self.assertIs(type(real.runner), Runner)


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
        if rocm.detect(Host.real()).state in ("current", "tested"):
            self.assertEqual(data["ld"], "/user/lib")
        else:
            self.assertEqual(data["ld"], f"{os.path.abspath(lib)}:/user/lib")

        # When LD_LIBRARY_PATH already supplies ROCm 10.2, private runtime is never prepended
        env_rocm = Path(self.tmp.name) / "env-rocm"
        env_rocm.mkdir()
        (env_rocm / HIP_VER_LIB).write_text("", encoding="utf-8")
        res2 = self._run(["serve", "nemochonk"], env={"LD_LIBRARY_PATH": str(env_rocm)})
        self.assertEqual(res2.returncode, 42, res2.stderr)
        self.assertEqual(json.loads(res2.stdout)["ld"], str(env_rocm))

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

        with subprocess.Popen(
            [str(self.repo / "crucible"), "serve", "nemochonk"],
            cwd=self.repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                deadline = time.monotonic() + 10.0
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists(), "target process did not start")
                proc.send_signal(signal.SIGTERM)
                proc.communicate(timeout=10)
            except BaseException:
                proc.kill()
                proc.communicate(timeout=10)
                raise
            self.assertEqual(proc.returncode, 143)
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
