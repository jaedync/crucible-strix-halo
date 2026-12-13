"""A legacy release migrates to in-process plugins. A failed restart restores both standalone binaries."""
import json
import shutil
import unittest

import test_install_sh as ish
from bundle_fakes import PLUGINS, write_bundle
from crucible_update_fakes import NEW, OLD, World, git, sha256_file, snapshot
from crucible_cli import cli, release


class LegacyUpgradeTest(unittest.TestCase):
    def test_piped_update_bootstraps_an_old_launcher_from_the_checked_tag(self):
        env = ish.Env(self)
        # The old launcher cannot read a bundle. Only the target tag contains the new updater.
        old = env.src / "tools/crucible_cli"
        old.mkdir()
        (old / "update.py").write_text("# legacy")
        git(env.src, "add", ".")
        git(env.src, "commit", "-qm", "old updater")
        git(env.src, "tag", OLD)
        git(env.src, "clone", "-q", "--branch", OLD, str(env.src), str(env.dir))
        engine = env.dir / "build/engine/crucible"
        engine.parent.mkdir(parents=True)
        engine.write_bytes(b"legacy")
        record = {"format": 1, "tag": OLD, "commit": git(env.dir, "rev-parse", "HEAD"), "arch": "gfx1151",
                  "rocm": "10.2", "asset": "old.gz", "engine_sha256": sha256_file(engine)}
        (engine.parent / "release.json").write_text(json.dumps(record))
        shutil.copytree(ish.ROOT / "tools/crucible_cli", old, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        git(env.src, "add", ".")
        git(env.src, "commit", "-qm", "bundle updater")
        git(env.src, "tag", NEW)
        write_bundle(env.release, NEW, git(env.src, "rev-parse", "HEAD"))
        env.ld_add.write_text("libstub.so.1 (libc6,x86-64) => /lib/libstub.so.1\n" * 500)
        result = env.install("update", "--yes", "--tag", NEW, via_pipe=True,
                             CRUCIBLE_SUMS_SHA256=sha256_file(env.release / "SHA256SUMS"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(release.engine_release(env.dir)["tag"], NEW)
        self.assertFalse(engine.exists())

    def test_engine_command_replaces_the_legacy_record_in_place(self):
        env = ish.Env(self)
        self.assertEqual(env.install("--yes", "--source-build").returncode, 0)
        engines = env.dir / "build/engine"
        engines.mkdir(parents=True)
        for name in ("crucible", "crucible-qwen4"):
            (engines / name).write_bytes(b"legacy")
        old_sha = sha256_file(engines / "crucible")
        record = {"format": 1, "tag": OLD, "engine_sha256": old_sha, "qwen4_sha256": old_sha}
        (engines / "release.json").write_text(json.dumps(record))
        (engines / "keep").write_bytes(b"local")
        result = env.install("engine")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((engines / "crucible").exists())
        self.assertFalse((engines / "crucible-qwen4").exists())
        self.assertEqual((engines / "keep").read_bytes(), b"local")
        self.assertEqual(release.engine_release(env.dir)["format"], 2)
        self.assertEqual(sha256_file(env.dir / "build/crucible"), env.engine_sha)
        self.assertTrue((env.dir / "build/lib/libcrucible_qwen4.so").is_file())
        self.assertIn("sha256 checked", env.install("status").stdout)

    def test_success_installs_every_plugin_and_drops_legacy_files(self):
        w = World(self)
        self.assertEqual(release.engine_release(w.dir)["format"], 1)
        host = w.host()
        self.assertEqual(cli.main(["update", "--yes"], host=host, repo=w.dir), 0, host.lines)
        record = release.engine_release(w.dir)
        self.assertEqual((record["format"], record["tag"]), (2, NEW))
        for name in PLUGINS:
            plugin = w.dir / "build/lib" / name
            self.assertEqual(plugin.read_bytes(), name.encode())
            self.assertEqual(record["members"][name]["sha256"], sha256_file(plugin))
        self.assertFalse((w.dir / "build/engine/crucible-qwen4").exists())

    def test_failed_smoke_restores_the_complete_legacy_build(self):
        w = World(self, bad_smoke=True)
        before = snapshot(w.dir / "build")
        host = w.host()
        self.assertEqual(cli.main(["update", "--yes"], host=host, repo=w.dir), 4, host.lines)
        self.assertEqual(snapshot(w.dir / "build"), before)
        self.assertEqual(release.engine_release(w.dir)["tag"], OLD)
        self.assertTrue(w.machine.active)
        self.assertEqual(w.leftovers(), [])
