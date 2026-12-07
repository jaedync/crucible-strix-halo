"""Tests for unified crucible binary and per-family .so plugin release assets in release_engine.py, install.sh,
crucible update, crucible_cli.release, and version_gate.py."""
import gzip
import hashlib
import json
import shutil
import stat
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tests", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import test_install_sh as ish  # noqa: E402
import test_release_engine as tre  # noqa: E402
import version_gate  # noqa: E402
from crucible_cli import cli, release  # noqa: E402
from crucible_update_fakes import NEW, World, sha256_bytes, sha256_file  # noqa: E402


def _write_gz(path: Path, payload: bytes) -> str:
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def add_unified_to_install_release(
    env,
    *,
    server_payload=b"#!/bin/sh\necho crucible-server\n",
    fn_plugin_payload=b"ELF-fake-flashnext-plugin",
    q4_plugin_payload=b"ELF-fake-qwen4-plugin",
    manifest_overrides=None,
):
    overrides = manifest_overrides or {}
    tag = ish.TAG
    assets = {
        "server": (f"crucible-{tag}-linux-x86_64.gz", "server_binary_sha256", server_payload),
        "fn_plugin": (
            f"libcrucible_flashnext-{tag}-gfx1151-rocm7.2-linux-x86_64.so.gz",
            "flashnext_plugin_sha256",
            fn_plugin_payload,
        ),
        "q4_plugin": (
            f"libcrucible_qwen4-{tag}-gfx1151-rocm7.2-linux-x86_64.so.gz",
            "qwen4_plugin_sha256",
            q4_plugin_payload,
        ),
    }
    needs_path = env.release / f"{ish.STEM}.needs"
    needs_extra = []
    names = [f"{ish.STEM}.gz", f"{ish.STEM}.needs"]
    out = {}
    for key, (gz_name, man_key, payload) in assets.items():
        if payload is None:
            continue
        sha = _write_gz(env.release / gz_name, payload)
        needs_extra.append(f"{man_key} {overrides.get(man_key, sha)}\n")
        names.append(gz_name)
        out[key] = (gz_name, sha)
    needs_path.write_text(needs_path.read_text() + "".join(needs_extra))
    sums = [f"{ish.sha256(env.release / n)}  {n}" for n in sorted(names)]
    (env.release / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return out


def add_unified_to_update_release(
    world,
    *,
    server_payload=b"#!/bin/sh\necho crucible-server-new\n",
    fn_plugin_payload=b"ELF-fake-flashnext-new",
    q4_plugin_payload=b"ELF-fake-qwen4-new",
    manifest_overrides=None,
):
    overrides = manifest_overrides or {}
    assets = {
        "server": (f"crucible-{NEW}-linux-x86_64.gz", "server_binary_sha256", server_payload),
        "fn_plugin": (
            f"libcrucible_flashnext-{NEW}-gfx1151-rocm7.2-linux-x86_64.so.gz",
            "flashnext_plugin_sha256",
            fn_plugin_payload,
        ),
        "q4_plugin": (
            f"libcrucible_qwen4-{NEW}-gfx1151-rocm7.2-linux-x86_64.so.gz",
            "qwen4_plugin_sha256",
            q4_plugin_payload,
        ),
    }
    needs_path = world.asset("needs", NEW)
    needs_extra = []
    out = {}
    for key, (gz_name, man_key, payload) in assets.items():
        if payload is None:
            continue
        sha = _write_gz(world.release / gz_name, payload)
        needs_extra.append(f"{man_key} {overrides.get(man_key, sha)}\n")
        out[key] = (gz_name, sha)
    needs_path.write_text(needs_path.read_text() + "".join(needs_extra))
    world.write_sums(NEW)
    return out


class InstallShUnifiedAssetsTest(unittest.TestCase):
    def setUp(self):
        self.w = ish.Env(self)

    def test_installs_server_binary_and_plugins_and_records_release_json(self):
        assets = add_unified_to_install_release(self.w)
        r = self.w.install("--yes")
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)

        srv = self.w.dir / "build/crucible"
        fn = self.w.dir / "build/lib/libcrucible_flashnext.so"
        q4 = self.w.dir / "build/lib/libcrucible_qwen4.so"
        for path, key in ((srv, "server"), (fn, "fn_plugin"), (q4, "q4_plugin")):
            self.assertTrue(path.is_file() and not path.is_symlink(), f"missing {path}\n{out}")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o755)
            self.assertEqual(ish.sha256(path), assets[key][1])

        info = json.loads((self.w.dir / "build/engine/release.json").read_text())
        self.assertEqual(info["server_asset"], assets["server"][0])
        self.assertEqual(info["server_sha256"], assets["server"][1])
        self.assertEqual(info["flashnext_plugin_asset"], assets["fn_plugin"][0])
        self.assertEqual(info["flashnext_plugin_sha256"], assets["fn_plugin"][1])
        self.assertEqual(info["qwen4_plugin_asset"], assets["q4_plugin"][0])
        self.assertEqual(info["qwen4_plugin_sha256"], assets["q4_plugin"][1])

        # engine_release verifies server_sha256 and rejects tampering.
        self.assertIsNotNone(release.engine_release(self.w.dir))
        srv.write_bytes(b"tampered")
        self.assertIsNone(release.engine_release(self.w.dir))

    def test_reinstall_repairs_missing_server_binary_and_plugin(self):
        assets = add_unified_to_install_release(self.w)
        r1 = self.w.install("--yes")
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        (self.w.dir / "build/crucible").unlink()
        (self.w.dir / "build/lib/libcrucible_qwen4.so").unlink()
        r2 = self.w.install("--yes")
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertEqual(ish.sha256(self.w.dir / "build/crucible"), assets["server"][1])
        self.assertEqual(ish.sha256(self.w.dir / "build/lib/libcrucible_qwen4.so"), assets["q4_plugin"][1])

    def test_refuses_corrupt_server_gz_and_installs_nothing(self):
        assets = add_unified_to_install_release(self.w)
        (self.w.release / assets["server"][0]).write_bytes(b"corrupt")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertFalse(self.w.dir.exists())

    def test_refuses_mismatched_plugin_manifest_sha_and_installs_nothing(self):
        add_unified_to_install_release(self.w, manifest_overrides={"qwen4_plugin_sha256": "0" * 64})
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertFalse(self.w.dir.exists())


class UpdateUnifiedAssetsTest(unittest.TestCase):
    def cli(self, w, *args):
        host = w.host()
        code = cli.main(list(args), host=host, repo=w.dir)
        self.out = "\n".join(host.lines)
        return code

    def test_update_installs_server_binary_and_plugins_and_records_release_json(self):
        w = World(self)
        assets = add_unified_to_update_release(w)
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 0, self.out)

        srv = w.dir / "build/crucible"
        fn = w.dir / "build/lib/libcrucible_flashnext.so"
        q4 = w.dir / "build/lib/libcrucible_qwen4.so"
        for path, key in ((srv, "server"), (fn, "fn_plugin"), (q4, "q4_plugin")):
            self.assertTrue(path.is_file() and not path.is_symlink(), f"missing {path}\n{self.out}")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o755)
            self.assertEqual(sha256_file(path), assets[key][1])

        info = json.loads((w.dir / "build/engine/release.json").read_text())
        self.assertEqual(info["server_asset"], assets["server"][0])
        self.assertEqual(info["server_sha256"], assets["server"][1])
        self.assertEqual(info["flashnext_plugin_asset"], assets["fn_plugin"][0])
        self.assertEqual(info["flashnext_plugin_sha256"], assets["fn_plugin"][1])
        self.assertEqual(info["qwen4_plugin_asset"], assets["q4_plugin"][0])
        self.assertEqual(info["qwen4_plugin_sha256"], assets["q4_plugin"][1])

    def test_update_refuses_bad_server_manifest_sha_before_any_change(self):
        w = World(self)
        add_unified_to_update_release(w, manifest_overrides={"server_binary_sha256": "0" * 64})
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 1, self.out)
        self.assertFalse((w.dir / "build/crucible").exists())
        self.assertEqual((w.dir / "VERSION").read_text().strip(), "0.1.0")


@unittest.skipUnless(tre.CC and tre.READELF, "needs a C compiler and readelf")
class ReleaseEngineUnifiedTest(tre.Fixture):
    def test_release_with_server_and_plugins_writes_gz_needs_and_sums(self):
        helper = tre.LibraryListTest()
        helper.t = self.t
        helper.assertEqual = self.assertEqual
        binary, rocm = helper.world()
        server_bin = self.t / "crucible"
        helper.cc(server_bin, "int main(void){return 0;}", "-lm")
        fn_so = self.t / "libcrucible_flashnext.so"
        q4_so = self.t / "libcrucible_qwen4.so"
        helper.cc(fn_so, "int crucible_plugin_v1(void){return 1;}", "-shared", "-fPIC")
        helper.cc(q4_so, "int crucible_plugin_v1(void){return 2;}", "-shared", "-fPIC")

        out = self.t / "dist"
        r = self.tool(
            *self.release_args(
                binary,
                out,
                "--rocm-path", str(rocm),
                "--server-binary", str(server_bin),
                "--flashnext-plugin", str(fn_so),
                "--qwen4-plugin", str(q4_so),
            )
        )
        self.assertEqual(r.returncode, 0, r.stderr)

        srv_gz = out / f"crucible-{tre.TAG}-linux-x86_64.gz"
        fn_gz = out / f"libcrucible_flashnext-{tre.TAG}-gfx1151-rocm7.2-linux-x86_64.so.gz"
        q4_gz = out / f"libcrucible_qwen4-{tre.TAG}-gfx1151-rocm7.2-linux-x86_64.so.gz"
        for gz, raw in ((srv_gz, server_bin), (fn_gz, fn_so), (q4_gz, q4_so)):
            self.assertTrue(gz.is_file(), f"missing {gz}")
            with gzip.open(gz, "rb") as f:
                self.assertEqual(f.read(), raw.read_bytes())

        needs_text = (out / f"{tre.STEM}.needs").read_text()
        self.assertIn(f"server_binary_sha256 {tre.sha256_file(server_bin)}\n", needs_text)
        self.assertIn(f"flashnext_plugin_sha256 {tre.sha256_file(fn_so)}\n", needs_text)
        self.assertIn(f"qwen4_plugin_sha256 {tre.sha256_file(q4_so)}\n", needs_text)

        sums_text = (out / "SHA256SUMS").read_text()
        for gz in (srv_gz, fn_gz, q4_gz):
            self.assertIn(f"{tre.sha256_file(gz)}  {gz.name}\n", sums_text)


class VersionGateAssetsChecksumTest(unittest.TestCase):
    def test_version_gate_verifies_all_assets_in_sha256sums(self):
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "pub"
            (repo / "engine/cli").mkdir(parents=True)
            (repo / "VERSION").write_text("0.43.0\n")
            (repo / "engine/cli/version.h").write_text('#define ENGINE_BUILD_VERSION "0.43.0"\n')
            env = {
                "PATH": "/usr/bin:/bin",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_SYSTEM": "/dev/null",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "t" + chr(64) + "example.org",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "t" + chr(64) + "example.org",
            }
            for cmd in (
                ["git", "init", "-q"],
                ["git", "add", "."],
                ["git", "commit", "-q", "-m", "feat: v0.43.0"],
                ["git", "tag", "-a", "v0.43.0", "-m", "v0.43.0"],
            ):
                subprocess.run(cmd, cwd=repo, env=env, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "refs/tags/v0.43.0^{commit}"], cwd=repo, text=True).strip()

            dist = root / "dist"
            dist.mkdir()
            stem = "crucible-engine-v0.43.0-gfx1151-rocm7.2-linux-x86_64"
            srv = dist / "crucible-v0.43.0-linux-x86_64.gz"
            srv.write_bytes(b"server-bytes")
            needs = dist / f"{stem}.needs"
            needs.write_text(
                f"format 1\ntag v0.43.0\ncommit {commit}\narch gfx1151\nrocm 7.2\n"
                f"server_binary_sha256 {'a' * 64}\n"
            )
            sums = "\n".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
                for p in sorted((needs, srv), key=lambda x: x.name)
            ) + "\n"
            (dist / "SHA256SUMS").write_text(sums)
            self.assertEqual(version_gate.check_manifest("v0.43.0", repo, dist), [])

            # Corrupt server asset must fail version_gate.
            srv.write_bytes(b"corrupted")
            problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any(srv.name in p for p in problems), problems)

            # High 1 regression: path traversal and symlink entries in SHA256SUMS must be refused.
            escape = root / "outside.txt"
            escape.write_bytes(b"secret")
            escape_sha = hashlib.sha256(b"secret").hexdigest()
            needs_sha = hashlib.sha256(needs.read_bytes()).hexdigest()
            (dist / "SHA256SUMS").write_text(
                f"{needs_sha}  {needs.name}\n{escape_sha}  /etc/hosts\n{escape_sha}  ../outside.txt\n"
            )
            trav_problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("unsafe asset name" in p for p in trav_problems), trav_problems)

            sym = dist / "crucible-v0.43.0-linux-x86_64.gz"
            sym.unlink()
            sym.symlink_to(escape)
            (dist / "SHA256SUMS").write_text(f"{needs_sha}  {needs.name}\n{escape_sha}  {sym.name}\n")
            sym_problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("non-regular asset" in p for p in sym_problems), sym_problems)
            sym.unlink()

            # High 2 regression: duplicate conflicting SHA256SUMS lines must fail even when --assets is a .needs file.
            (dist / "SHA256SUMS").write_text(f"{'0' * 64}  {needs.name}\n{needs_sha}  {needs.name}\n")
            dup_problems = version_gate.check_manifest("v0.43.0", repo, needs)
            self.assertTrue(any("duplicate entry" in p for p in dup_problems), dup_problems)

            # Medium 4 regression: .needs declaring server_binary_sha256 omitted from SHA256SUMS must fail.
            (dist / "SHA256SUMS").write_text(f"{needs_sha}  {needs.name}\n")
            omit_problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("omits crucible-v0.43.0-linux-x86_64.gz" in p for p in omit_problems), omit_problems)

            # R2 M1 regression: double-star ** prefix must be rejected.
            (dist / "SHA256SUMS").write_text(f"{needs_sha}  **{needs.name}\n")
            star_problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("malformed" in p for p in star_problems), star_problems)

            # R2 M2 regression: embedded NUL byte must return a failure list, not raise ValueError.
            (dist / "SHA256SUMS").write_text(f"{needs_sha}  {needs.name}\n{escape_sha}  foo\x00bar\n")
            nul_problems = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("malformed" in p for p in nul_problems), nul_problems)

            # R2 H1 regression: missing or symlinked SHA256SUMS in an assets directory must fail.
            (dist / "SHA256SUMS").unlink()
            missing_sums = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("SHA256SUMS is missing" in p for p in missing_sums), missing_sums)

            (dist / "SHA256SUMS").symlink_to(escape)
            sym_sums = version_gate.check_manifest("v0.43.0", repo, dist)
            self.assertTrue(any("must not be a symlink" in p for p in sym_sums), sym_sums)

    def test_build_release_plugins_rejects_missing_flag_value_and_dry_run_creates_nothing(self):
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
            r2 = subprocess.run(
                ["bash", str(ROOT / "tools/build_release_plugins.sh"), "--out", str(target), "--dry-run"],
                capture_output=True, text=True, check=False,
                env={"PATH": "/usr/bin:/bin", "CONTAINER_RUNTIME": "podman"},
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
