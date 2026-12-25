"""Tests of tools/release_engine.py (the release engine and its library list) and crucible_cli/release.py.

The library tests compile tiny ELF files with the system C compiler and skip when there is none.
"""
import tarfile
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bundle_fakes import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import release_engine  # noqa: E402
from crucible_cli import release  # noqa: E402

TOOL = ROOT / "tools/release_engine.py"
CC = shutil.which("cc") or shutil.which("gcc")
READELF = shutil.which("readelf")
TAG = "v9.9.9"
COMMIT = "a" * 40
ASSET = f"crucible-{TAG}-linux-x86_64-gfx1151.tar.gz"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        (self.t / "VERSION").write_text("9.9.9\n")
        (self.t / "install.sh").write_text('#!/usr/bin/env bash\nPIN_TAG="v9.9.9"\n')

    def tool(self, *args, **kw):
        return sh([sys.executable, "-I", str(TOOL), *args], **kw)

    def stamp(self, binary, commit=COMMIT, dirty=0, sha=None, flags=None, drop=(), kind=None):
        """The build-info file that the engine recipe writes next to the binary (tools/release_engine.py stamp)."""
        binary = Path(binary)
        if binary.exists():
            sha = sha or sha256_file(binary)
            lines = [f"commit {commit}", f"dirty {dirty}", f"binary_sha256 {sha}"]
            if kind is not None:
                lines.append(f"kind {kind}")
            else:
                values = {**release_engine.DEFAULT_FLAGS, "hipcc_version": "HIP version: 7.2.0", **(flags or {})}
                lines += [f"{k} {v}" for k, v in values.items() if k not in drop]
            Path(str(binary) + ".build-info").write_text("\n".join(lines) + "\n")

    def release_args(self, binary, out, *more, commit=COMMIT):
        # A release server holds its commit (CRUCIBLE_GIT_SHA). Bytes after the end of an ELF file change nothing.
        if Path(binary).exists() and commit.encode() not in Path(binary).read_bytes():
            with open(binary, "ab") as f:
                f.write(commit.encode())
        self.stamp(binary, commit=commit)
        plugins = [arg for family in FAMILIES for arg in (f"--{family}-plugin", str(binary))]
        return ["release", "--server-binary", str(binary), *plugins, "--tag", TAG, "--commit", commit, "--out", str(out),
                "--version-file", str(self.t / "VERSION"), "--install-sh", str(self.t / "install.sh"), *more]


@unittest.skipUnless(CC and READELF, "needs a C compiler and readelf")
class LibraryListTest(Fixture):
    # Link flags that the system compiler adds by itself. Ubuntu's gcc adds --as-needed (the GitHub ubuntu-24.04 runner);
    # Arch's gcc adds nothing. The stand-ins must link and list the same libraries under both.
    compiler_default = ()

    def cc(self, out, src, *flags):
        c = self.t / (Path(out).name + ".c")
        c.write_text(src)
        # The source goes before the libraries, and --no-as-needed keeps each -l as a NEEDED entry whatever the default.
        r = sh([CC, *self.compiler_default, str(c), "-Wl,--no-as-needed", *flags, "-o", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr)

    def world(self, hip_needs="-lz", register_needs=None, with_register=True, engine_needs=(), with_rpath=True):
        rocm = self.t / "rocm"
        (rocm / "lib").mkdir(parents=True, exist_ok=True)
        (rocm / ".info").mkdir(parents=True, exist_ok=True)
        (rocm / ".info/version").write_text("10.2.0\n")
        extra = self.t / "extra"
        extra.mkdir(exist_ok=True)
        # a stand-in for libamdhip64: needs a system library, and (optionally) another ROCm library
        flags = ["-shared", "-fPIC", "-Wl,-soname,libamdhip64.so.7", hip_needs]
        if with_register:
            reg = rocm / "lib/librocprofiler-register.so.0"
            self.cc(reg, "int reg_f(void){return 1;}", "-shared", "-fPIC", "-Wl,-soname,librocprofiler-register.so.0",
                    *(register_needs or ["-lzstd"]))
            flags += [f"-L{rocm / 'lib'}", f"-l:{reg.name}", f"-Wl,-rpath,{rocm / 'lib'}"]
        hip = rocm / "lib/libamdhip64.so.7"
        self.cc(hip, "int hip_f(void){return 2;}", *flags)
        binary = self.t / "engine"
        rpath_flags = [f"-Wl,-rpath,{rocm / 'lib'}"] if with_rpath else []
        self.cc(binary, "int hip_f(void); int main(void){return hip_f()>9;}", f"-L{rocm / 'lib'}", f"-l:{hip.name}",
                "-lm", *rpath_flags, *(["-Wl,--no-as-needed", *engine_needs] if engine_needs else []))
        return binary, rocm

    def needs(self, binary, rocm, *more):
        r = self.tool("needs", "--binary", str(binary), "--rocm-path", str(rocm), "--json", *more)
        return r, (json.loads(r.stdout) if r.stdout.strip().startswith("{") else None)

    def test_the_stand_ins_link_the_same_when_the_compiler_adds_as_needed(self):
        # Ubuntu: "undefined reference to `hip_f'" (a library before the object is dropped), and a stand-in that does not
        # call libz would lose its NEEDED libz entry (CPU workflow, Nov 12).
        self.compiler_default = ("-Wl,--as-needed",)
        binary, rocm = self.world()
        r, data = self.needs(binary, rocm)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(data["external"], [])
        self.assertEqual(sorted(data["rocm_external"]), ["libz.so.1", "libzstd.so.1"])

    def test_the_list_holds_only_what_the_engine_itself_needs(self):
        # The engine needs ROCm and the base runtime. Its ROCm libraries need libz and libzstd on the BUILD host, but
        # the ROCm of the target brings its own: those two are information, never a requirement.
        binary, rocm = self.world()
        r, data = self.needs(binary, rocm)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(data["external"], [])
        self.assertEqual(sorted(data["rocm_external"]), ["libz.so.1", "libzstd.so.1"])
        self.assertIn("libamdhip64.so.7", data["rocm"])
        self.assertIn("librocprofiler-register.so.0", data["rocm"])
        for base in ("libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1"):
            self.assertNotIn(base, data["external"])
            self.assertNotIn(base, data["rocm_external"])

    def test_a_library_that_the_engine_needs_itself_is_listed_even_when_rocm_needs_it_too(self):
        binary, rocm = self.world(engine_needs=["-lz"])  # the hip stand-in needs libz as well
        _, data = self.needs(binary, rocm)
        self.assertEqual(data["external"], ["libz.so.1"])
        self.assertEqual(sorted(data["rocm_external"]), ["libzstd.so.1"])

    def test_a_library_of_a_rocm_library_goes_to_the_information_list(self):
        binary, rocm = self.world(hip_needs="-lm", register_needs=["-lzstd"])
        r, data = self.needs(binary, rocm)
        self.assertEqual(data["external"], [])
        self.assertEqual(sorted(data["rocm_external"]), ["libzstd.so.1"])
        text = self.tool("needs", "--binary", str(binary), "--rocm-path", str(rocm)).stdout
        self.assertRegex(text, r"libzstd\.so\.1\s+needed by librocprofiler-register\.so\.0")

    def test_needs_text_says_which_list_is_required(self):
        binary, rocm = self.world(engine_needs=["-lz"])
        r = self.tool("needs", "--binary", str(binary), "--rocm-path", str(rocm))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("libz.so.1", r.stdout)
        self.assertIn("the engine itself needs", r.stdout)
        self.assertIn("libzstd.so.1", r.stdout)
        self.assertIn("information only", r.stdout)

    def test_missing_rocm_library_stops_the_release_list(self):
        binary, rocm = self.world()
        (rocm / "lib/librocprofiler-register.so.0").unlink()
        r, _ = self.needs(binary, rocm)
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("librocprofiler-register.so.0", r.stderr)
        self.assertIn("--libdir", r.stderr)

    def test_extra_library_folder_completes_the_list(self):
        binary, rocm = self.world()
        keep = self.t / "keep"
        keep.mkdir()
        shutil.copy2(rocm / "lib/librocprofiler-register.so.0", keep)
        (rocm / "lib/librocprofiler-register.so.0").unlink()
        r, data = self.needs(binary, rocm, "--libdir", str(keep))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("libzstd.so.1", data["rocm_external"])

    def test_allow_incomplete_warns_and_goes_on(self):
        binary, rocm = self.world()
        (rocm / "lib/librocprofiler-register.so.0").unlink()
        r, data = self.needs(binary, rocm, "--allow-incomplete")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("incomplete", r.stderr)
        self.assertEqual(data["unresolved"], ["librocprofiler-register.so.0"])

    def test_version_floors_come_from_the_symbols(self):
        binary, rocm = self.world()
        _, data = self.needs(binary, rocm)
        text = sh([READELF, "-V", str(binary)]).stdout
        found = [tuple(int(x) for x in v.split(".")) for v in re.findall(r"GLIBC_(\d+(?:\.\d+)+)", text)]
        self.assertEqual(tuple(int(x) for x in data["glibc_min"].split(".")), max(found))

    def test_not_an_elf_file_is_refused(self):
        bad = self.t / "script"
        bad.write_text("#!/bin/sh\n")
        r = self.tool("needs", "--binary", str(bad), "--rocm-path", str(self.t))
        self.assertEqual(r.returncode, 2)
        self.assertIn("ELF", r.stderr)

    def test_release_writes_two_files_that_agree(self):
        binary, rocm = self.world(with_rpath=False)
        out = self.t / "dist"
        args = self.release_args(binary, out, "--rocm-path", str(rocm))
        plugin = self.t / "qwen4.so"
        self.cc(plugin, "int q(void){return 0;}", "-shared", "-fPIC")
        self.stamp(plugin, commit=COMMIT, dirty=0, kind="plugin")
        args[args.index("--qwen4-plugin") + 1] = str(plugin)
        dsv41_plugin = self.t / "deepseekv41.so"
        self.cc(dsv41_plugin, "int dsv41(void){return 41;}", "-shared", "-fPIC")
        self.stamp(dsv41_plugin, commit=COMMIT, dirty=0, kind="plugin")
        args[args.index("--deepseekv41-plugin") + 1] = str(dsv41_plugin)
        nemo_plugin = self.t / "nemochonk.so"
        self.cc(nemo_plugin, "int nemo(void){return 5;}", "-shared", "-fPIC")
        self.stamp(nemo_plugin, commit=COMMIT, dirty=0, kind="plugin")
        args[args.index("--nemochonk-plugin") + 1] = str(nemo_plugin)
        muse_plugin = self.t / "muse_glimmer.so"
        self.cc(muse_plugin, "int muse(void){return 7;}", "-shared", "-fPIC")
        self.stamp(muse_plugin, commit=COMMIT, dirty=0, kind="plugin")
        args[args.index("--muse_glimmer-plugin") + 1] = str(muse_plugin)
        r = self.tool(*args)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual({p.name for p in out.iterdir()}, {"SHA256SUMS", ASSET})
        self.assertEqual((out / "SHA256SUMS").read_text(), f"{sha256_file(out / ASSET)}  {ASSET}\n")
        self.assertEqual(sh(["sha256sum", "-c", "SHA256SUMS"], cwd=out).returncode, 0)
        self.assertEqual((out / ASSET).read_bytes()[4:8], bytes(4))
        names = {"crucible", *(f"libcrucible_{family}.so" for family in FAMILIES)}
        with tarfile.open(out / ASSET) as tar:
            self.assertEqual(tar.getnames(), sorted(names | {"manifest.json"}))
            for item in tar:
                self.assertTrue(item.isfile())
                self.assertEqual((item.uid, item.gid, item.mtime, item.uname, item.gname), (0, 0, 0, "", ""))
            manifest = json.load(tar.extractfile("manifest.json"))
            self.assertEqual(set(manifest["members"]), names)
            distinct = {"libcrucible_qwen4.so": plugin, "libcrucible_deepseekv41.so": dsv41_plugin,
                        "libcrucible_nemochonk.so": nemo_plugin, "libcrucible_muse_glimmer.so": muse_plugin}
            for name in names:
                expected = distinct.get(name, binary)
                self.assertEqual(tar.extractfile(name).read(), expected.read_bytes())
                self.assertEqual(manifest["members"][name], {"sha256": sha256_file(expected), "size": expected.stat().st_size})
        self.assertEqual((manifest["tag"], manifest["commit"], manifest["schema_version"]), (TAG, COMMIT, 2))
        self.assertEqual((manifest["arch"], manifest["rocm_series"]), ("gfx1151", "10.2"))
        self.assertEqual(manifest["build_info"]["commit"], COMMIT)
        self.assertEqual(manifest["glibc_floor"], release_engine.version_floors(binary)["glibc_min"])
        self.assertIn("glibcxx_floor", manifest)
        self.assertEqual(manifest["needs_extra"], [])
        self.assertEqual(manifest["rocm_needs"], ["libz.so.1", "libzstd.so.1"])

    def test_release_refuses_dirty_missing_or_wrong_build_info_on_any_plugin_or_server(self):
        binary, rocm = self.world(with_rpath=False)
        plugin = self.t / "qwen4_checked.so"
        self.cc(plugin, "int q(void){return 0;}", "-shared", "-fPIC")
        args = self.release_args(binary, self.t / "dist_missing_qwen4", "--rocm-path", str(rocm))
        args[args.index("--qwen4-plugin") + 1] = str(plugin)
        # Missing qwen4 build-info must fail.
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("build-info", r.stderr)
        # Dirty qwen4 build-info must fail.
        self.stamp(plugin, commit=COMMIT, dirty=1, kind="plugin")
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("local changes", r.stderr)
        # Clean qwen4 passes plugin check, then missing server build-info must fail.
        self.stamp(plugin, commit=COMMIT, dirty=0, kind="plugin")
        server = self.t / "server_checked"
        shutil.copy2(binary, server)
        args[args.index("--server-binary") + 1] = str(server)
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("build-info", r.stderr)
        # Clean server stamp allows release to succeed.
        self.stamp(server, commit=COMMIT, dirty=0, kind="server")
        r = self.tool(*args)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_release_fails_closed_on_missing_rocm_version_and_supports_core_fallback(self):
        binary, rocm = self.world(with_rpath=False)
        (rocm / ".info/version").unlink()
        # Missing .info/version must fail closed.
        r = self.tool(*self.release_args(binary, self.t / "dist_no_rocm_ver", "--rocm-path", str(rocm)))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("ROCm", r.stderr)
        # core-10.2/.info/version fallback with wrong version must fail.
        core_info = rocm / "core-10.2/.info"
        core_info.mkdir(parents=True)
        (core_info / "version").write_text("7.2.0\n")
        r = self.tool(*self.release_args(binary, self.t / "dist_bad_core_ver", "--rocm-path", str(rocm)))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("7.2.0", r.stderr)
        # core-10.2/.info/version fallback with 10.2.0 passes.
        (core_info / "version").write_text("10.2.0\n")
        r = self.tool(*self.release_args(binary, self.t / "dist_ok_core_ver", "--rocm-path", str(rocm)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_needs_prefers_matching_core_rocm_series_over_older_core_dir(self):
        rocm = self.t / "rocm_multi"
        old_lib = rocm / "core-10.1/lib"
        new_lib = rocm / "core-10.2/lib"
        old_lib.mkdir(parents=True)
        new_lib.mkdir(parents=True)
        old_hip = old_lib / "libamdhip64.so.7"
        new_hip = new_lib / "libamdhip64.so.7"
        self.cc(old_hip, "int hip_f(void){return 1;}", "-shared", "-fPIC", "-Wl,-soname,libamdhip64.so.7", "-lz")
        self.cc(new_hip, "int hip_f(void){return 2;}", "-shared", "-fPIC", "-Wl,-soname,libamdhip64.so.7", "-lzstd")
        binary = self.t / "engine_multi_core"
        self.cc(binary, "int hip_f(void); int main(void){return hip_f()>9;}", f"-L{new_lib}", f"-l:{new_hip.name}", "-lm")
        r, data = self.needs(binary, rocm)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(data["rocm_external"], ["libzstd.so.1"])
        self.assertNotIn("libz.so.1", data["rocm_external"])

    def test_release_refuses_rpath_needs_extra_and_elf_ceiling_violations(self):
        # 1. Embedded RPATH must be refused during release.
        binary_rpath, rocm = self.world(with_rpath=True)
        r = self.tool(*self.release_args(binary_rpath, self.t / "dist_rpath", "--rocm-path", str(rocm)))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertRegex(r.stderr, r"RPATH|RUNPATH")
        # 2. Non-empty needs_extra must be refused during release.
        binary, rocm2 = self.world(with_rpath=False)
        extra_plugin = self.t / "extra_z.so"
        self.cc(extra_plugin, "int z(void){return 0;}", "-shared", "-fPIC", "-lz")
        self.stamp(extra_plugin, commit=COMMIT, dirty=0, kind="plugin")
        args = self.release_args(binary, self.t / "dist_extra", "--rocm-path", str(rocm2))
        args[args.index("--qwen4-plugin") + 1] = str(extra_plugin)
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("libz.so.1", r.stderr)
        # 3. Direct ceiling check for glibc > 2.36, GLIBC_PRIVATE, GLIBC_3.0, GLIBCXX > 3.4.30, CXXABI > 1.3.13.
        release_engine.check_elf_ceilings(
            "ok.so",
            {"glibc_min": "2.36", "glibcxx_min": "3.4.30", "cxxabi_min": "1.3.13", "forbidden_glibc": []},
        )
        for bad in (
            {"glibc_min": "2.37", "glibcxx_min": "3.4.30", "cxxabi_min": "1.3.13", "forbidden_glibc": []},
            {"glibc_min": "2.34", "glibcxx_min": "3.4.31", "cxxabi_min": "1.3.13", "forbidden_glibc": []},
            {"glibc_min": "2.34", "glibcxx_min": "3.4.30", "cxxabi_min": "1.3.14", "forbidden_glibc": []},
            {"glibc_min": "2.34", "glibcxx_min": "", "cxxabi_min": "", "forbidden_glibc": ["GLIBC_PRIVATE"]},
            {"glibc_min": "2.34", "glibcxx_min": "", "cxxabi_min": "", "forbidden_glibc": ["GLIBC_3.0"]},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(release_engine.Refusal):
                    release_engine.check_elf_ceilings("bad.so", bad)

    def test_release_requires_every_plugin_argument(self):
        binary, rocm = self.world()
        for family in FAMILIES:
            with self.subTest(family=family):
                args = self.release_args(binary, self.t / "dist", "--rocm-path", str(rocm))
                flag = f"--{family}-plugin"
                idx = args.index(flag)
                del args[idx:idx + 2]
                r = self.tool(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn(flag, r.stderr)
                self.assertFalse((self.t / "dist").exists())

    def test_release_is_reproducible(self):
        binary, rocm = self.world(with_rpath=False)
        a, b = self.t / "a", self.t / "b"
        for d in (a, b):
            self.assertEqual(self.tool(*self.release_args(binary, d, "--rocm-path", str(rocm))).returncode, 0)
        self.assertEqual((a / "SHA256SUMS").read_text(), (b / "SHA256SUMS").read_text())

    def strix_machine(self):
        """The read-only machine checks of install.sh see a Strix Halo machine with a free disk, not the test host
        (the test machine and CI have no gfx1151 GPU, less memory and a small /tmp)."""
        proc, sys_dir, shims = self.t / "machine/proc", self.t / "machine/sys", self.t / "shims"
        proc.mkdir(parents=True)
        (proc / "meminfo").write_text("MemTotal:       130000000 kB\nMemAvailable:   65000000 kB\n")
        card = sys_dir / "class/drm/card0/device"
        card.mkdir(parents=True)
        (card / "mem_info_gtt_total").write_text("133000000000\n")
        node = sys_dir / "class/kfd/kfd/topology/nodes/1"
        node.mkdir(parents=True)
        (node / "properties").write_text("cpu_cores_count 0\ngfx_target_version 110501\n")
        shims.mkdir()
        df = shims / "df"
        df.write_text('#!/bin/sh\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted on\\n"\n'
                      'printf "fake 9999999999 0 999999999 1%% /\\n"\n')
        df.chmod(0o755)
        return proc, sys_dir, shims

    def test_the_release_files_install_with_install_sh(self):
        binary, rocm = self.world(with_rpath=False)
        out = self.t / "dist"
        self.assertEqual(self.tool(*self.release_args(binary, out, "--rocm-path", str(rocm))).returncode, 0)
        src = self.t / "src"
        src.mkdir()
        env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
        git = shutil.which("git")
        for args in (["init", "-q", "-b", "main"], ["config", "user.email", "test-user"], ["config", "user.name", "t"]):
            sh([git, "-C", str(src), *args], env=env)
        (src / "crucible").write_text("#!/bin/sh\nexit 0\n")
        (src / "crucible").chmod(0o755)
        sh([git, "-C", str(src), "add", "-A"], env=env)
        sh([git, "-C", str(src), "commit", "-q", "-m", "r"], env=env)
        sh([git, "-C", str(src), "tag", TAG], env=env)
        commit = sh([git, "-C", str(src), "rev-parse", "HEAD"], env=env).stdout.strip()
        # the manifest names the real commit of the test repo
        out2 = self.t / "dist2"
        args = self.release_args(binary, out2, "--rocm-path", str(rocm), commit=commit)
        self.assertEqual(self.tool(*args).returncode, 0)
        home = self.t / "home"
        home.mkdir()
        tty = self.t / "tty"
        tty.write_text("")
        proc, sys_dir, shims = self.strix_machine()
        r = sh(["bash", str(ROOT / "install.sh"), "--yes"], stdin=subprocess.DEVNULL, start_new_session=True, env={
            "HOME": str(home), "TMPDIR": str(self.t), "PATH": f"{shims}:{os.environ['PATH']}",
            "CRUCIBLE_RELEASE_BASE": f"file://{out2}",
            "CRUCIBLE_REPO_URL": f"file://{src}", "CRUCIBLE_TAG": TAG, "CRUCIBLE_DIR": str(home / "c"),
            "CRUCIBLE_TTY": str(tty), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "CRUCIBLE_PROC": str(proc), "CRUCIBLE_SYS": str(sys_dir)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sha256_file(home / "c/build/crucible"), sha256_file(binary))
        for family in FAMILIES:
            self.assertEqual(sha256_file(home / f"c/build/lib/libcrucible_{family}.so"), sha256_file(binary))
        self.assertIn("Libraries: all", r.stdout)


REAL_ENGINE = os.environ.get("CRUCIBLE_TEST_ENGINE")
REAL_ROCM = os.environ.get("CRUCIBLE_TEST_ROCM")
REAL_LIBDIR = os.environ.get("CRUCIBLE_TEST_LIBDIR")


@unittest.skipUnless(REAL_ENGINE and REAL_ROCM and Path(REAL_ENGINE).is_file() and READELF,
                     "set CRUCIBLE_TEST_ENGINE and CRUCIBLE_TEST_ROCM (and CRUCIBLE_TEST_LIBDIR) to check a real engine build")
class RealEngineTest(Fixture):
    """Distinguish the bundled SDK dependencies from the host libraries of a system ROCm build."""

    def test_real_engine_lists_the_libraries_that_are_not_rocm(self):
        args = ["needs", "--binary", REAL_ENGINE, "--rocm-path", REAL_ROCM, "--json"]
        if REAL_LIBDIR:
            args += ["--libdir", REAL_LIBDIR]
        r = self.tool(*args)
        if not REAL_LIBDIR and "librocprofiler-register" in r.stderr:
            self.assertEqual(r.returncode, 2)  # this ROCm tree is incomplete: the check says so instead of a short list
            return
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        # The ROCm 10.2 wheel uses namespaced libraries instead of the host's fmt and NUMA packages.
        if (Path(REAL_ROCM) / "lib/rocm_sysdeps/lib/librocm_sysdeps_numa.so.1").is_file():
            pin = json.loads((ROOT / "tools/crucible_cli/runtime-pin.json").read_text())
            bundled = {Path(m["to"]).name for m in pin["members"] if m["to"].startswith("lib/rocm_sysdeps/lib/")}
            self.assertIn("librocm_sysdeps_numa.so.1", bundled)
            self.assertEqual({name for name in data["rocm"] if name.startswith("librocm_sysdeps_")}, bundled)
            self.assertEqual(data["rocm_external"], [])
        else:
            self.assertIn("libfmt.so.12", data["rocm_external"])
            self.assertIn("libnuma.so.1", data["rocm_external"])
        self.assertNotIn("libfmt.so.12", data["external"])
        for rocm_lib in ("libamdhip64.so.7", "libhsa-runtime64.so.1"):
            self.assertIn(rocm_lib, data["rocm"])
            self.assertNotIn(rocm_lib, data["external"])
        self.assertRegex(data["glibc_min"], r"^2\.\d+")


class BuildInfoTest(Fixture):
    """The release refuses a binary that is not the build of the commit it claims, or that was built from a dirty tree."""

    def setUp(self):
        super().setUp()
        self.binary = self.t / "engine"
        self.binary.write_bytes(b"\x7fELF-not-real")

    def refused(self, why):
        r = self.tool(*self.release_args(self.binary, self.t / "dist"))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn(why, r.stderr)
        self.assertFalse((self.t / "dist").exists())

    def args_without_stamp(self):
        args = self.release_args(self.binary, self.t / "dist")
        Path(str(self.binary) + ".build-info").unlink(missing_ok=True)
        return args

    def test_no_build_info_is_refused(self):
        r = self.tool(*self.args_without_stamp())
        self.assertEqual(r.returncode, 2)
        self.assertIn("build-info", r.stderr)

    def test_a_binary_that_changed_after_the_build_is_refused(self):
        args = self.release_args(self.binary, self.t / "dist")
        self.binary.write_bytes(b"\x7fELF-other" + COMMIT.encode())
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2)
        self.assertIn("does not match the binary", r.stderr)

    def test_a_build_of_another_commit_is_refused(self):
        args = self.release_args(self.binary, self.t / "dist")
        self.stamp(self.binary, commit="b" * 40)
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2)
        self.assertIn("another commit", r.stderr)

    def test_a_server_without_its_commit_is_refused(self):
        args = self.release_args(self.binary, self.t / "dist")
        server = self.t / "server"
        for data in (b"\x7fELF-not-real", b"\x7fELF-not-real" + b"b" * 40):
            server.write_bytes(data)
            args[args.index("--server-binary") + 1] = str(server)
            r = self.tool(*args)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("CRUCIBLE_GIT_SHA", r.stderr)
            self.assertFalse((self.t / "dist").exists())

    def test_a_build_of_a_dirty_tree_is_refused(self):
        args = self.release_args(self.binary, self.t / "dist")
        self.stamp(self.binary, dirty=1)
        r = self.tool(*args)
        self.assertEqual(r.returncode, 2)
        self.assertIn("local changes", r.stderr)

    def test_an_engine_built_with_other_flags_is_refused(self):
        for name, value, shown in (("hipflags", "-O0 -DLOCAL_EXPERIMENT", "HIPFLAGS"), ("cppflags", "-DX=1", "CPPFLAGS"),
                                   ("ldflags", "-L/tmp/x", "LDFLAGS"), ("ldlibs", "-pthread -lfoo", "LDLIBS"),
                                   ("gpu_arch", "gfx1100", "GPU_ARCH"), ("cxx", "clang++", "CXX"),
                                   ("xgr_defines", "-DXGRAMMAR_ENABLE_CPPTRACE=1 -DXGRAMMAR_LOG_CUSTOMIZE=1", "XGR_DEFINES"),
                                   ("xgr_includes", "-I/tmp/other/include", "XGR_INCLUDES")):
            with self.subTest(name=name):
                args = self.release_args(self.binary, self.t / "dist")
                self.stamp(self.binary, flags={name: value})
                r = self.tool(*args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn(shown, r.stderr)
                self.assertFalse((self.t / "dist").exists())

    def test_an_engine_with_no_compile_settings_in_the_build_info_is_refused(self):
        for drop in (("hipflags",), ("cppflags",), ("hipcc_version",), ("cxx",), ("xgr_defines",), ("xgr_includes",)):
            with self.subTest(drop=drop):
                args = self.release_args(self.binary, self.t / "dist")
                self.stamp(self.binary, drop=drop)
                r = self.tool(*args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertRegex(r.stderr, "no value for|compiler version")

    def test_the_default_settings_are_accepted_and_spaces_do_not_matter(self):
        args = self.release_args(self.binary, self.t / "dist")
        self.stamp(self.binary, flags={"hipflags": "  -O3  "})
        self.assertNotRegex(self.tool(*args).stderr, "built with|no value for|compiler version")  # it goes on to the library check


class StampTest(Fixture):
    """stamp begin / stamp end: the build info of one engine build."""

    def setUp(self):
        super().setUp()
        self.repo = self.t / "repo"
        self.repo.mkdir()
        self.git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=test-user"]
        sh([*self.git, "init", "-q"], check=True)
        (self.repo / "a.txt").write_text("a\n")
        sh([*self.git, "add", "-A"], check=True)
        sh([*self.git, "commit", "-q", "-m", "t"], check=True)
        self.head = sh([*self.git, "rev-parse", "HEAD"]).stdout.strip()
        self.binary = self.t / "engine"

    def stamp(self, phase):
        return self.tool("stamp", phase, "--binary", str(self.binary), "--repo", str(self.repo))

    def info(self):
        return dict(line.split(" ", 1) for line in Path(str(self.binary) + ".build-info").read_text().splitlines())

    def test_release_accepts_a_clean_plugin_stamp_without_make_linker_flags(self):
        plugin = self.repo / "libcrucible_flashnext.so"
        info = Path(str(plugin) + ".build-info")
        for phase in ("begin", "end"):
            if phase == "end":
                plugin.write_bytes(b"plugin")
            result = self.tool("stamp", phase, "--plugin", str(plugin), "--repo", str(self.repo))
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(release_engine.check_build_info(plugin, info, self.head)["binary_sha256"], sha256_file(plugin))
        plugin.write_bytes(b"changed")
        with self.assertRaises(release_engine.Refusal):
            release_engine.check_build_info(plugin, info, self.head)

    def test_stamp_server_cli_writes_kind_server_and_passes_check_build_info(self):
        server = self.repo / "crucible"
        info = Path(str(server) + ".build-info")
        r_begin = self.tool("stamp", "begin", "--server", str(server), "--repo", str(self.repo))
        self.assertEqual(r_begin.returncode, 0, r_begin.stderr)
        server.write_bytes(b"server-binary")
        r_end = self.tool("stamp", "end", "--server", str(server), "--repo", str(self.repo))
        self.assertEqual(r_end.returncode, 0, r_end.stderr)
        parsed = dict(line.split(" ", 1) for line in info.read_text().splitlines())
        self.assertEqual(parsed, {"commit": self.head, "dirty": "0", "binary_sha256": sha256_file(server), "kind": "server"})
        self.assertEqual(release_engine.check_build_info(server, info, self.head)["binary_sha256"], sha256_file(server))
        server.write_bytes(b"tampered")
        with self.assertRaises(release_engine.Refusal):
            release_engine.check_build_info(server, info, self.head)

    def test_end_writes_commit_clean_and_the_hash_of_the_binary(self):
        self.assertEqual(self.stamp("begin").returncode, 0)
        self.binary.write_bytes(b"engine")
        r = self.stamp("end")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.info(), {"commit": self.head, "dirty": "0", "binary_sha256": sha256_file(self.binary)})

    def test_end_with_the_compiler_writes_the_settings_and_the_compiler_version(self):
        fake = self.t / "hipcc"
        fake.write_text('#!/bin/sh\n[ "$1" = "--version" ] && echo "HIP version: 7.2.4-fake"; echo "more"\n')
        fake.chmod(0o755)
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        r = self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.repo), "--hipcc", str(fake),
                      "--gpu-arch=gfx1151", "--hipflags=-O0  -DX='y'", "--cppflags=", "--ldflags=", "--ldlibs=-pthread")
        self.assertEqual(r.returncode, 0, r.stderr)
        text = Path(str(self.binary) + ".build-info").read_text()
        self.assertIn("hipflags -O0 -DX='y'\n", text)
        self.assertIn("cppflags \n", text)
        self.assertIn("hipcc_version HIP version: 7.2.4-fake\n", text)

    def test_end_records_the_hip_clang_and_device_library_variables_of_the_environment(self):
        fake = self.t / "hipcc"
        fake.write_text('#!/bin/sh\necho "HIP version: 7.2.4-fake"\n')
        fake.chmod(0o755)
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        r = self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.repo), "--hipcc", str(fake),
                      env={**os.environ, "HIP_CLANG_PATH": "/tmp/other/clang", "HIP_DEVICE_LIB_PATH": "/tmp/other/lib"})
        self.assertEqual(r.returncode, 0, r.stderr)
        text = Path(str(self.binary) + ".build-info").read_text()
        self.assertIn("hip_clang_path /tmp/other/clang\n", text)
        self.assertIn("hip_device_lib_path /tmp/other/lib\n", text)

    def test_end_with_the_host_compiler_records_its_path_version_and_the_library_settings(self):
        fake = self.t / "g++"
        fake.write_text('#!/bin/sh\n[ "$1" = "--version" ] && echo "g++ (GCC) 15.2.1-fake"; echo "more"\n')
        fake.chmod(0o755)
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        r = self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.repo), "--hipcc", "/no/such/hipcc",
                      "--cxx=g++", "--xgr-defines=-DA=0  -DB=1", "--xgr-includes=-Iinc -isystem x",
                      env={**os.environ, "PATH": f"{self.t}{os.pathsep}{os.environ.get('PATH', '')}"})
        self.assertEqual(r.returncode, 0, r.stderr)
        info = self.info()
        self.assertEqual((info["cxx"], info["cxx_path"], info["cxx_version"]), ("g++", str(fake), "g++ (GCC) 15.2.1-fake"))
        self.assertEqual((info["xgr_defines"], info["xgr_includes"]), ("-DA=0 -DB=1", "-Iinc -isystem x"))

    def test_a_host_compiler_that_cannot_run_gives_unknown(self):
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.repo), "--hipcc", "/no/such/hipcc", "--cxx=/no/such/g++")
        info = self.info()
        self.assertEqual((info["cxx_path"], info["cxx_version"]), ("unknown", "unknown"))

    def test_a_compiler_that_cannot_run_gives_unknown(self):
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.repo), "--hipcc", "/no/such/hipcc")
        self.assertIn("hipcc_version unknown\n", Path(str(self.binary) + ".build-info").read_text())

    def test_a_tree_with_local_changes_is_dirty(self):
        (self.repo / "a.txt").write_text("changed\n")
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        self.stamp("end")
        self.assertEqual(self.info()["dirty"], "1")

    def test_a_change_during_the_build_makes_it_dirty(self):
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        (self.repo / "a.txt").write_text("edited while the compiler ran\n")
        self.stamp("end")
        self.assertEqual(self.info()["dirty"], "1")

    def test_a_new_commit_during_the_build_makes_it_dirty(self):
        self.stamp("begin")
        self.binary.write_bytes(b"engine")
        sh([*self.git, "commit", "-q", "--allow-empty", "-m", "more"], check=True)
        self.stamp("end")
        self.assertEqual(self.info()["dirty"], "1")

    def test_begin_removes_an_old_build_info(self):
        Path(str(self.binary) + ".build-info").write_text("commit x\n")
        self.stamp("begin")
        self.assertFalse(Path(str(self.binary) + ".build-info").exists())

    def test_end_without_a_binary_or_without_begin_refuses(self):
        self.stamp("begin")
        r = self.stamp("end")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no binary", r.stderr)
        self.binary.write_bytes(b"engine")
        Path(str(self.binary) + ".build-info.pending").unlink()
        self.assertEqual(self.stamp("end").returncode, 2)

    def test_a_folder_that_is_not_a_git_repo_gives_no_usable_info(self):
        r = self.tool("stamp", "begin", "--binary", str(self.binary), "--repo", str(self.t))
        self.binary.write_bytes(b"engine")
        self.tool("stamp", "end", "--binary", str(self.binary), "--repo", str(self.t))
        self.assertEqual(self.info()["commit"], "none")


class PinTest(Fixture):
    def make_elf(self):
        # not a real ELF: the pin checks run before the binary is read
        p = self.t / "engine"
        p.write_bytes(b"\x7fELF")
        return p

    def test_tag_must_match_install_sh(self):
        (self.t / "install.sh").write_text('PIN_TAG="v1.0.0"\n')
        r = self.tool(*self.release_args(self.make_elf(), self.t / "dist"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("PIN_TAG", r.stderr)
        self.assertFalse((self.t / "dist").exists())

    def test_tag_must_match_version_file(self):
        (self.t / "VERSION").write_text("1.0.0\n")
        r = self.tool(*self.release_args(self.make_elf(), self.t / "dist"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("VERSION", r.stderr)

    def test_tag_and_commit_format(self):
        for bad_tag, bad_commit in (("0.34.0", COMMIT), ("v0.34", COMMIT), (TAG, "abc")):
            args = self.release_args(self.make_elf(), self.t / "dist")
            args[args.index("--tag") + 1] = bad_tag
            args[args.index("--commit") + 1] = bad_commit
            self.assertEqual(self.tool(*args).returncode, 2, (bad_tag, bad_commit))

    def test_out_folder_must_be_new(self):
        out = self.t / "dist"
        out.mkdir()
        (out / "keep").write_text("x")
        r = self.tool(*self.release_args(self.make_elf(), out))
        self.assertEqual(r.returncode, 2)
        self.assertTrue((out / "keep").exists())

    def test_compat_series_option_is_removed(self):
        eng = self.make_elf()
        for bad in ("7.2", "10.2", "../7.2", "rocm7.2", ""):
            r = self.tool(*self.release_args(eng, self.t / f"bad-{abs(hash(bad))}"), "--compat-series", bad)
            self.assertEqual(r.returncode, 2, (bad, r.stderr))
            self.assertIn("--compat-series", r.stderr)


class EngineReleaseRecordTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        (self.repo / "build/engine").mkdir(parents=True)
        self.engine = self.repo / "build/engine/crucible"
        self.engine.write_bytes(b"engine bytes")
        self.record = {"format": 1, "tag": "v0.34.0", "commit": "b" * 40, "engine_sha256": hashlib.sha256(b"engine bytes").hexdigest(),
                       "arch": "gfx1151", "rocm": "7.2", "asset": "x.gz", "glibc_min": "2.38", "glibcxx_min": "3.4.32"}
        self.write()

    def write(self, record=None):
        (self.repo / "build/engine/release.json").write_text(json.dumps(self.record if record is None else record))

    def test_valid_record(self):
        info = release.engine_release(self.repo)
        self.assertEqual(info["tag"], "v0.34.0")

    def test_changed_engine_is_not_a_release_engine(self):
        self.engine.write_bytes(b"rebuilt from source")
        self.assertIsNone(release.engine_release(self.repo))

    def test_no_record_or_no_engine(self):
        (self.repo / "build/engine/release.json").unlink()
        self.assertIsNone(release.engine_release(self.repo))
        self.write()
        self.engine.unlink()
        self.assertIsNone(release.engine_release(self.repo))

    def test_bad_records(self):
        for bad in ("not json", "[]", json.dumps({"format": 2, **{k: v for k, v in self.record.items() if k != "format"}}),
                    json.dumps({k: v for k, v in self.record.items() if k != "tag"}),
                    json.dumps({**self.record, "engine_sha256": "xyz"}), json.dumps({**self.record, "tag": "main"})):
            (self.repo / "build/engine/release.json").write_text(bad)
            self.assertIsNone(release.engine_release(self.repo), bad)

    def test_symlinked_engine_is_refused(self):
        real = self.repo / "elsewhere"
        real.write_bytes(b"engine bytes")
        self.engine.unlink()
        self.engine.symlink_to(real)
        self.assertIsNone(release.engine_release(self.repo))

    def _write_four_plugin_format2(self, bundle_text=None):
        self.engine.unlink()
        (self.repo / "build/lib").mkdir(parents=True, exist_ok=True)
        cli_dir = self.repo / "tools/crucible_cli"
        cli_dir.mkdir(parents=True, exist_ok=True)
        four_families = ("flashnext", "glm5next", "inkling2", "qwen4")
        if bundle_text is None:
            bundle_text = (
                'ARCH = "gfx1151"\n'
                'ROCM_SERIES = "10.2"\n'
                f"FAMILIES = {four_families!r}\n"
            )
        (cli_dir / "bundle.py").write_text(bundle_text)
        members = {}
        srv = self.repo / "build/crucible"
        srv.write_bytes(b"server-v4425")
        members["crucible"] = {"size": srv.stat().st_size, "sha256": hashlib.sha256(srv.read_bytes()).hexdigest()}
        for family in four_families:
            name = f"libcrucible_{family}.so"
            p = self.repo / "build/lib" / name
            data = f"plugin-{family}".encode()
            p.write_bytes(data)
            members[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        rec = {
            "schema_version": 2,
            "format": 2,
            "tag": "v0.44.25",
            "commit": "c" * 40,
            "arch": "gfx1151",
            "rocm_series": "10.2",
            "asset": "crucible-v0.44.25-linux-x86_64-gfx1151.tar.gz",
            "glibc_floor": "",
            "glibcxx_floor": "",
            "needs_extra": [],
            "rocm_needs": ["libamdhip64.so.7"],
            "build_info": {
                "commit": "c" * 40,
                "dirty": "0",
                "binary_sha256": members["libcrucible_flashnext.so"]["sha256"],
            },
            "members": members,
        }
        self.write(rec)

    def test_prior_four_plugin_format2_requires_opt_in_and_checks_hashes(self):
        self._write_four_plugin_format2()
        self.assertIsNone(release.engine_release(self.repo))
        info = release.engine_release(self.repo, allow_prior_bundle=True)
        self.assertIsNotNone(info)
        self.assertEqual(info["tag"], "v0.44.25")
        (self.repo / "build/crucible").write_bytes(b"locally-rebuilt")
        self.assertIsNone(release.engine_release(self.repo, allow_prior_bundle=True))

    def test_prior_format2_refuses_symlink_and_unsafe_family_names(self):
        self._write_four_plugin_format2()
        bundle_path = self.repo / "tools/crucible_cli/bundle.py"
        real_bundle = self.repo / "real_bundle.py"
        bundle_path.rename(real_bundle)
        bundle_path.symlink_to(real_bundle)
        self.assertIsNone(release.engine_release(self.repo, allow_prior_bundle=True))
        bundle_path.unlink()
        bundle_path.write_text('ARCH = "gfx1151"\nROCM_SERIES = "10.2"\nFAMILIES = ("../evil",)\n')
        self.assertIsNone(release.engine_release(self.repo, allow_prior_bundle=True))
        bundle_path.write_text('ARCH = "gfx1151"\nROCM_SERIES = "10.2"\nFAMILIES = ([],)\n')
        self.assertIsNone(release.engine_release(self.repo, allow_prior_bundle=True))


if __name__ == "__main__":
    unittest.main()
