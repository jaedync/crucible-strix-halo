"""Exercise the same invalid archives through all three consumers, with a valid outer hash."""
import tarfile
import unittest
from pathlib import Path

import test_install_sh as ish
from bundle_fakes import FAMILIES, PLUGINS
from crucible_update_fakes import NEW, World, snapshot
from crucible_cli import bundle, cli, release
import version_gate

ROOT = Path(__file__).resolve().parents[1]


def damage(case):
    def change(entries, manifest):
        item, data = entries[1]
        if case == "missing":
            entries.pop(1)
        elif case == "duplicate":
            entries.append((item, data))
        elif case == "unlisted":
            manifest["members"].pop(item.name)
        elif case in ("sha256", "size"):
            manifest["members"][item.name][case] = 1 if case == "size" else "0" * 64
        elif case == "bad schema":
            manifest["schema_version"] = 1
        elif case == "extra":
            entries.append((tarfile.TarInfo("other"), b"extra"))
        elif case in ("symlink", "hardlink"):
            item.type = tarfile.SYMTYPE if case == "symlink" else tarfile.LNKTYPE
            item.linkname = "crucible"
        else:
            item.name = case
    return change


class BundleTest(unittest.TestCase):
    def test_standalone_installer_uses_the_same_verifier(self):
        self.assertEqual(bundle.FAMILIES, FAMILIES)
        self.assertIn(Path(bundle.__file__).read_text(), ish.INSTALL.read_text())

    def test_rejects_bad_archives_before_install_or_swap(self):
        env = ish.Env(self)
        world = World(self)
        before = snapshot(world.dir)
        for case in ("missing", "duplicate", "unlisted", "sha256", "size", "bad schema", "extra", "symlink",
                     "hardlink", "../escaped", "lib/../crucible", "/absolute"):
            with self.subTest(case=case):
                env.make_release(change=damage(case))
                result = env.install("--yes", via_pipe=True)
                self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
                self.assertFalse(env.dir.exists())
                self.assertFalse((env.t / "escaped").exists())
                world.make_release(change=damage(case))
                self.assertTrue(version_gate.check_manifest(NEW, world.src, world.release))
                host = world.host()
                self.assertEqual(cli.main(["update", "--yes"], host=host, repo=world.dir), 1, host.lines)
                self.assertEqual(snapshot(world.dir), before)
                self.assertNotIn("stop", world.machine.verbs)
                self.assertEqual(world.leftovers(), [])

    def test_install_and_repair_all_members(self):
        env = ish.Env(self)
        result = env.install("--yes", via_pipe=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(env.calls("curl")), 2)
        self.assertIn("SHA256SUMS", env.calls("curl")[0])
        self.assertIn(".tar.gz", env.calls("curl")[1])
        build = env.dir / "build"
        self.assertFalse((build / "engine/crucible").exists())
        self.assertFalse((build / "engine/crucible-qwen4").exists())
        for path in [build / "crucible", *(build / "lib" / name for name in PLUGINS)]:
            self.assertTrue(path.is_file())
            path.unlink()
            self.assertIsNone(release.engine_release(env.dir))
            result = env.install("--yes")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(release.engine_release(env.dir)["tag"], ish.TAG)
        record = build / "engine/release.json"
        original = record.rename(env.t / "original")
        record.symlink_to(original)
        self.assertIsNone(release.engine_release(env.dir))

    def test_install_rejects_an_unsafe_destination_before_replacing_the_server(self):
        env = ish.Env(self)
        self.assertEqual(env.install("--yes").returncode, 0)
        lib = env.dir / "build/lib"
        lib.rename(env.t / "old")
        lib.symlink_to(env.t / "old")
        before = snapshot(env.dir)
        env.make_release(engine=b"new server")
        self.assertEqual(env.install("engine").returncode, 4)
        self.assertEqual(snapshot(env.dir), before)

    def test_the_pin_is_checked_before_the_archive_download(self):
        env = ish.Env(self)
        self.assertEqual(env.install("--yes", CRUCIBLE_SUMS_SHA256="a" * 64).returncode, 4)
        self.assertEqual(len(env.calls("curl")), 1)


class UpdateUnifiedAssetsTest(unittest.TestCase):
    def cli(self, w, *args):
        host = w.host()
        code = cli.main(list(args), host=host, repo=w.dir)
        self.out = "\n".join(host.lines)
        return code

    def test_h3_source_build_update_builds_both_engine_and_crucible(self):
        w = World(self, release_engine=False)
        rc = self.cli(w, "update", "--yes", "--source-build")
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(len(w.machine.make_calls), 1)
        argv, _ = w.machine.make_calls[0]
        self.assertIn("build/lib/libcrucible_flashnext.so", argv)
        self.assertIn("crucible", argv)
        self.assertTrue((w.dir / "build/lib/libcrucible_flashnext.so").is_file())
        self.assertTrue((w.dir / "build/crucible").is_file())


class PluginBuildTest(unittest.TestCase):
    def test_build_release_plugins_rejects_bad_args_and_gpu_arch_and_dry_run_creates_nothing(self):
        import subprocess
        import tempfile
        r = subprocess.run(
            ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("requires a value", r.stderr)

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "should-not-exist"
            r_arch = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman", "GPU_ARCH": "gfx1151 -evil"},
            )
            self.assertEqual(r_arch.returncode, 2, r_arch.stdout + r_arch.stderr)
            self.assertIn("GPU_ARCH", r_arch.stderr)

            r2 = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"},
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("10.2.0-full", r2.stdout)
            for plugin in PLUGINS:
                self.assertIn(plugin, r2.stdout)
            self.assertFalse(target.exists())

            fake_bin = Path(td) / "crucible"
            fake_bin.write_bytes(b"")
            r_gate = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--crucible-bin", str(fake_bin), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"},
            )
            self.assertEqual(r_gate.returncode, 0, r_gate.stdout + r_gate.stderr)
            for plugin in PLUGINS:
                self.assertIn(f"{target}/{plugin}", r_gate.stdout)

            r_bad_rocm = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--rocm-dir", str(Path(td) / "no-such-rocm"), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"},
            )
            self.assertEqual(r_bad_rocm.returncode, 2, r_bad_rocm.stdout + r_bad_rocm.stderr)

            rocm_dir = Path(td) / "fake-rocm"
            rocm_dir.mkdir()
            r_rocm = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--rocm-dir", str(rocm_dir), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"},
            )
            self.assertEqual(r_rocm.returncode, 0, r_rocm.stdout + r_rocm.stderr)
            self.assertIn("rocm-dir:", r_rocm.stdout)


if __name__ == "__main__":
    unittest.main()
