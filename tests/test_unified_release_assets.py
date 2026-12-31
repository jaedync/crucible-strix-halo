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
        elif case == "dirty build_info":
            manifest["build_info"]["dirty"] = "1"
        elif case == "build_info commit":
            manifest["build_info"]["commit"] = "f" * 40 if manifest["commit"] != "f" * 40 else "e" * 40
        elif case == "build_info sha256":
            manifest["build_info"]["binary_sha256"] = "0" * 64
        elif case == "empty build_info":
            manifest["build_info"] = {}
        elif case == "extra":
            entries.append((tarfile.TarInfo("other"), b"extra"))
        elif case in ("symlink", "hardlink"):
            item.type = tarfile.SYMTYPE if case == "symlink" else tarfile.LNKTYPE
            item.linkname = "crucible"
        else:
            item.name = case
    return change


class BundleTest(unittest.TestCase):
    def test_hy4flash_and_historical_seven_plugin_releases(self):
        self.assertEqual(len(FAMILIES), 8)
        self.assertIn("libcrucible_hy4flash.so", PLUGINS)
        from bundle_fakes import SEVEN_FAMILIES, SEVEN_PLUGINS
        for tag in ("v0.56.0", "v0.57.0", "v0.58.0", "v0.58.1", "v0.58.2"):
            self.assertEqual(bundle.published_families(tag), SEVEN_FAMILIES)
            self.assertEqual(bundle.published_files(tag), ("crucible", *SEVEN_PLUGINS))
        self.assertEqual(bundle.published_files("v0.58.3"), ("crucible", *PLUGINS))

    def test_piped_install_accepts_seven_only_for_historical_tags(self):
        from bundle_fakes import SEVEN_PLUGINS, write_bundle
        env = ish.Env(self)
        tag = "v0.58.2"
        ish.run([ish.REAL_GIT, "-C", str(env.src), "tag", tag], check=True)
        write_bundle(env.release, tag, env.commit, plugins=SEVEN_PLUGINS)
        pin = ish.sha256(env.release / "SHA256SUMS")
        result = env.install("--yes", "--tag", tag, via_pipe=True, CRUCIBLE_SUMS_SHA256=pin)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lib = env.dir / "build/lib"
        self.assertEqual({p.name for p in lib.iterdir()}, set(SEVEN_PLUGINS))
        env.make_release(plugins=SEVEN_PLUGINS)
        pin = ish.sha256(env.release / "SHA256SUMS")
        result = env.install("--yes", via_pipe=True, CRUCIBLE_SUMS_SHA256=pin)
        self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
        self.assertEqual({p.name for p in lib.iterdir()}, set(SEVEN_PLUGINS))

    def test_standalone_installer_uses_the_same_verifier(self):
        self.assertEqual(bundle.FAMILIES, FAMILIES)
        self.assertIn(Path(bundle.__file__).read_text(), ish.INSTALL.read_text())

    def test_rejects_bad_archives_before_install_or_swap(self):
        env = ish.Env(self)
        world = World(self)
        before = snapshot(world.dir)
        for case in ("missing", "duplicate", "unlisted", "sha256", "size", "bad schema", "dirty build_info",
                     "build_info commit", "build_info sha256", "empty build_info", "extra", "symlink",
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

    def test_build_release_plugins_supports_cache_dir_and_families_and_rejects_bad_values(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "out"
            cache_dir = Path(td) / "plugin-cache"
            env = {"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"}

            r_ok = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--cache-dir", str(cache_dir), "--families", "nemochonk,glm5next", "--dry-run"],
                capture_output=True, text=True, check=False, env=env,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            self.assertIn("cache-dir:", r_ok.stdout)
            self.assertIn("libcrucible_nemochonk.so", r_ok.stdout)
            self.assertIn("libcrucible_glm5next.so", r_ok.stdout)
            self.assertNotIn("libcrucible_qwen4.so", r_ok.stdout)
            self.assertFalse(cache_dir.exists())

            r_bad_fam = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--families", "nemochonk,bogus", "--dry-run"],
                capture_output=True, text=True, check=False, env=env,
            )
            self.assertEqual(r_bad_fam.returncode, 2, r_bad_fam.stdout + r_bad_fam.stderr)
            self.assertIn("bogus", r_bad_fam.stderr)

            r_empty_fam = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--families", "", "--dry-run"],
                capture_output=True, text=True, check=False, env=env,
            )
            self.assertEqual(r_empty_fam.returncode, 2, r_empty_fam.stdout + r_empty_fam.stderr)
            self.assertIn("at least one family", r_empty_fam.stderr)

            r_bad_cache = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target),
                 "--cache-dir", "/tmp/sub/..", "--dry-run"],
                capture_output=True, text=True, check=False, env=env,
            )
            self.assertEqual(r_bad_cache.returncode, 2, r_bad_cache.stdout + r_bad_cache.stderr)
            self.assertIn("unsafe --cache-dir", r_bad_cache.stderr)

            real_dir = Path(td) / "real-dir"
            real_dir.mkdir()
            sym_live = Path(td) / "sym-live"
            sym_live.symlink_to(real_dir)
            sym_dangling = Path(td) / "sym-dangling"
            sym_dangling.symlink_to(Path(td) / "does-not-exist")
            for flag, bad_path in (
                ("--out", f"{sym_live}/"),
                ("--out", str(sym_dangling)),
                ("--cache-dir", f"{sym_live}/"),
                ("--cache-dir", str(sym_dangling)),
            ):
                with self.subTest(flag=flag, bad_path=bad_path):
                    args = ["bash", str(ROOT / "tools/build_release_plugins.sh")]
                    if flag == "--out":
                        args += ["--out", bad_path, "--dry-run"]
                    else:
                        args += ["--out", str(target), "--cache-dir", bad_path, "--dry-run"]
                    r_sym = subprocess.run(args, capture_output=True, text=True, check=False, env=env)
                    self.assertEqual(r_sym.returncode, 2, r_sym.stdout + r_sym.stderr)
                    self.assertIn("refusing symlink", r_sym.stderr)

            script = (ROOT / "tools/build_release_plugins.sh").read_text()
            self.assertIn("mktemp", script)
            self.assertNotIn(".tmp.$$", script)
            self.assertIn('chown -R "${HOST_UID}:${HOST_GID}" "${CCACHE_DIR}"', script)

    def test_unified_cmake_qwen4_plugin_matches_standalone_commands_and_dedups_host_builds(self):
        import re
        import shutil
        import subprocess
        import tempfile
        cmake = shutil.which("cmake")
        ninja = shutil.which("ninja")
        if not cmake or not ninja:
            self.skipTest("cmake or ninja not installed")

        def normalize_qwen4_cmd(cmd, bdir):
            text = cmd.replace(str(bdir), "<BDIR>")
            text = text.replace("hip_objs_qwen4/", "hip_objs/")
            text = text.replace("hip_objs_qwen4", "hip_objs")
            text = text.replace("libcrucible_engine_qwen4.a", "libcrucible_engine.a")
            text = text.replace("crucible_plugin_v1_qwen4_obj.dir", "crucible_plugin_v1_obj.dir")
            text = re.sub(r"CMakeFiles/d/[0-9a-f]+\.d", "CMakeFiles/d/<HASH>.d", text)
            return text

        with tempfile.TemporaryDirectory() as td:
            b_standalone = Path(td) / "standalone-qwen4"
            b_unified = Path(td) / "unified-all"
            for bdir, qflag in ((b_standalone, "ON"), (b_unified, "OFF")):
                cfg = subprocess.run(
                    [cmake, "-S", str(ROOT), "-B", str(bdir), "-G", "Ninja",
                     "-DGPU_ARCH=gfx1151", f"-DQWEN4_MODEL_TARGET={qflag}", "-DCRUCIBLE_EMBED_RPATH=OFF"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(cfg.returncode, 0, cfg.stdout + cfg.stderr)

            r_stand = subprocess.run(
                [ninja, "-C", str(b_standalone), "-t", "commands", "crucible_plugin"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_stand.returncode, 0, r_stand.stderr)
            r_uni_q = subprocess.run(
                [ninja, "-C", str(b_unified), "-t", "commands", "crucible_plugin_qwen4"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_uni_q.returncode, 0, r_uni_q.stderr)

            stand_hip = sorted(
                normalize_qwen4_cmd(line, b_standalone)
                for line in r_stand.stdout.splitlines() if "hipcc" in line
            )
            uni_q_hip = sorted(
                normalize_qwen4_cmd(line, b_unified)
                for line in r_uni_q.stdout.splitlines() if "hipcc" in line
            )
            self.assertEqual(len(stand_hip), 41)  # 40 HIP TUs + 1 shared-object link
            self.assertEqual(uni_q_hip, stand_hip)

            all_targets = [
                "crucible_plugin",
                "crucible_plugin_qwen4",
                "crucible_plugin_glm5next",
                "crucible_plugin_inkling2",
                "crucible_plugin_deepseekv41",
                "crucible_plugin_nemochonk",
                "crucible_plugin_muse_glimmer",
            ]
            r_all = subprocess.run(
                [ninja, "-C", str(b_unified), "-t", "commands", *all_targets],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_all.returncode, 0, r_all.stderr)
            all_cmds = r_all.stdout.splitlines()
            xgr_cmds = [c for c in all_cmds if any(k in c for k in ("third_party/xgrammar/", "constraint_xgr", "constraint_helper"))]
            # Single unified Ninja build builds xgrammar/constraint once (44 cmds with 8 patched vendored files) instead of 4x (168 cmds).
            self.assertLessEqual(len(xgr_cmds), 45, f"unexpected duplicate xgrammar commands: {len(xgr_cmds)}")
            self.assertLessEqual(len(all_cmds), 160, f"unexpected total command count: {len(all_cmds)}")


if __name__ == "__main__":
    unittest.main()
