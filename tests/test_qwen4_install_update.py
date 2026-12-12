"""Tests for prebuilt crucible-qwen4 support in install.sh, crucible update, and release_engine.py."""
import gzip
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tests", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import test_install_sh as ish  # noqa: E402
import test_release_engine as tre  # noqa: E402
from crucible_cli import cli  # noqa: E402
from crucible_update_fakes import NEW, World, sha256_bytes, sha256_file  # noqa: E402

QWEN4_INSTALL_STEM = f"crucible-qwen4-{ish.TAG}-gfx1151-rocm10.2-linux-x86_64"
QWEN4_UPDATE_STEM = f"crucible-qwen4-{NEW}-gfx1151-rocm10.2-linux-x86_64"


def add_qwen4_to_install_release(env, payload=b"#!/bin/sh\necho qwen4-engine\n", *,
                                 include_manifest_sha=True, manifest_sha_override=None):
    gz_name = f"{QWEN4_INSTALL_STEM}.gz"
    gz_path = env.release / gz_name
    with gzip.GzipFile(gz_path, "wb", mtime=0) as f:
        f.write(payload)
    qwen4_sha = hashlib.sha256(payload).hexdigest()
    if include_manifest_sha:
        needs_path = env.release / f"{ish.STEM}.needs"
        needs_path.write_text(
            needs_path.read_text() + f"qwen4_binary_sha256 {manifest_sha_override or qwen4_sha}\n"
        )
    names = sorted((f"{ish.STEM}.gz", f"{ish.STEM}.needs", gz_name))
    sums = [f"{ish.sha256(env.release / n)}  {n}" for n in names]
    (env.release / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return gz_name, qwen4_sha


def add_qwen4_to_update_release(world, payload=b"#!/bin/sh\necho qwen4-new\n", *,
                                include_manifest_sha=True, manifest_sha_override=None):
    gz_name = f"{QWEN4_UPDATE_STEM}.gz"
    gz_path = world.release / gz_name
    with gzip.GzipFile(gz_path, "wb", mtime=0) as f:
        f.write(payload)
    qwen4_sha = sha256_bytes(payload)
    if include_manifest_sha:
        needs_path = world.asset("needs", NEW)
        needs_path.write_text(
            needs_path.read_text() + f"qwen4_binary_sha256 {manifest_sha_override or qwen4_sha}\n"
        )
    world.write_sums(NEW)
    return gz_name, qwen4_sha


class InstallShQwen4Test(unittest.TestCase):
    def setUp(self):
        self.w = ish.Env(self)

    def test_installs_prebuilt_qwen4_binary_and_records_release_json(self):
        gz_name, qwen4_sha = add_qwen4_to_install_release(self.w)
        r = self.w.install("--yes")
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        q4 = self.w.dir / "build/engine/crucible-qwen4"
        self.assertTrue(q4.is_file() and not q4.is_symlink(), out)
        self.assertEqual(stat.S_IMODE(q4.stat().st_mode), 0o755)
        self.assertEqual(ish.sha256(q4), qwen4_sha)
        info = json.loads((self.w.dir / "build/engine/release.json").read_text())
        self.assertEqual(info["qwen4_asset"], gz_name)
        self.assertEqual(info["qwen4_sha256"], qwen4_sha)

    def test_reinstall_repairs_missing_qwen4_binary_when_recorded(self):
        _, qwen4_sha = add_qwen4_to_install_release(self.w)
        r1 = self.w.install("--yes")
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        q4 = self.w.dir / "build/engine/crucible-qwen4"
        q4.unlink()
        r2 = self.w.install("--yes")
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertTrue(q4.is_file())
        self.assertEqual(ish.sha256(q4), qwen4_sha)

    def test_refuses_corrupt_qwen4_gz_and_installs_nothing(self):
        gz_name, _ = add_qwen4_to_install_release(self.w)
        (self.w.release / gz_name).write_bytes(b"corrupt")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertFalse(self.w.dir.exists())

    def test_refuses_mismatched_qwen4_manifest_sha_and_installs_nothing(self):
        add_qwen4_to_install_release(self.w, manifest_sha_override="0" * 64)
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertFalse(self.w.dir.exists())

    def test_backwards_compatible_when_qwen4_not_in_sha256sums(self):
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((self.w.dir / "build/engine/crucible-qwen4").exists())
        info = json.loads((self.w.dir / "build/engine/release.json").read_text())
        self.assertNotIn("qwen4_asset", info)
        self.assertNotIn("qwen4_sha256", info)


class UpdateQwen4Test(unittest.TestCase):
    def cli(self, w, *args):
        host = w.host()
        code = cli.main(list(args), host=host, repo=w.dir)
        self.out = "\n".join(host.lines)
        return code

    def test_update_installs_prebuilt_qwen4_binary_and_records_release_json(self):
        w = World(self)
        gz_name, qwen4_sha = add_qwen4_to_update_release(w)
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 0, self.out)
        q4 = w.dir / "build/engine/crucible-qwen4"
        self.assertTrue(q4.is_file() and not q4.is_symlink(), self.out)
        self.assertEqual(stat.S_IMODE(q4.stat().st_mode), 0o755)
        self.assertEqual(sha256_file(q4), qwen4_sha)
        info = json.loads((w.dir / "build/engine/release.json").read_text())
        self.assertEqual(info["qwen4_asset"], gz_name)
        self.assertEqual(info["qwen4_sha256"], qwen4_sha)

    def test_update_works_when_qwen4_in_sums_without_manifest_sha(self):
        w = World(self)
        gz_name, qwen4_sha = add_qwen4_to_update_release(w, include_manifest_sha=False)
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 0, self.out)
        q4 = w.dir / "build/engine/crucible-qwen4"
        self.assertTrue(q4.is_file(), self.out)
        self.assertEqual(sha256_file(q4), qwen4_sha)
        info = json.loads((w.dir / "build/engine/release.json").read_text())
        self.assertEqual(info["qwen4_asset"], gz_name)
        self.assertEqual(info["qwen4_sha256"], qwen4_sha)

    def test_update_refuses_corrupt_qwen4_gz_before_any_change(self):
        w = World(self)
        gz_name, _ = add_qwen4_to_update_release(w)
        (w.release / gz_name).write_bytes(b"corrupt")
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 1, self.out)
        self.assertFalse((w.dir / "build/engine/crucible-qwen4").exists())
        self.assertEqual((w.dir / "VERSION").read_text().strip(), "0.1.0")

    def test_update_refuses_bad_qwen4_manifest_sha_before_any_change(self):
        w = World(self)
        add_qwen4_to_update_release(w, manifest_sha_override="0" * 64)
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 1, self.out)
        self.assertFalse((w.dir / "build/engine/crucible-qwen4").exists())
        self.assertEqual((w.dir / "VERSION").read_text().strip(), "0.1.0")

    def test_update_backwards_compatible_without_qwen4_asset(self):
        w = World(self)
        rc = self.cli(w, "update", "--yes")
        self.assertEqual(rc, 0, self.out)
        self.assertFalse((w.dir / "build/engine/crucible-qwen4").exists())
        info = json.loads((w.dir / "build/engine/release.json").read_text())
        self.assertNotIn("qwen4_asset", info)
        self.assertNotIn("qwen4_sha256", info)


@unittest.skipUnless(tre.CC and tre.READELF, "needs a C compiler and readelf")
class ReleaseEngineQwen4Test(tre.Fixture):
    def test_release_with_qwen4_binary_writes_qwen4_gz_needs_and_sums(self):
        helper = tre.LibraryListTest()
        helper.t = self.t
        helper.assertEqual = self.assertEqual
        binary, rocm = helper.world()
        qwen4 = self.t / "crucible-qwen4"
        shutil.copy2(binary, qwen4)
        out = self.t / "dist"
        r = self.tool(*self.release_args(binary, out, "--rocm-path", str(rocm), "--qwen4-binary", str(qwen4)))
        self.assertEqual(r.returncode, 0, r.stderr)
        q4_gz = out / f"crucible-qwen4-{tre.TAG}-gfx1151-rocm10.2-linux-x86_64.gz"
        self.assertTrue(q4_gz.is_file())
        with gzip.open(q4_gz, "rb") as f:
            self.assertEqual(f.read(), qwen4.read_bytes())
        needs_text = (out / f"{tre.STEM}.needs").read_text()
        self.assertIn(f"qwen4_binary_sha256 {tre.sha256_file(qwen4)}\n", needs_text)
        sums_text = (out / "SHA256SUMS").read_text()
        self.assertIn(f"{tre.sha256_file(q4_gz)}  {q4_gz.name}\n", sums_text)


if __name__ == "__main__":
    unittest.main()
