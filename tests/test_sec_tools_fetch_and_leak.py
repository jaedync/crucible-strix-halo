"""Security regression tests for tools/fetch_hf.py (TOOLS-H1), tools/leak_remake.py (TOOLS-H2),
and tools/make_runtime_pin.py (TOOLS-M2)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import signal
import stat
import struct
import sys
import tempfile
import unittest
import urllib.request
import zipfile
import zlib
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import fetch_hf  # noqa: E402
import leak_remake  # noqa: E402
import make_runtime_pin  # noqa: E402


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextlib.contextmanager
def _no_hang(seconds: int = 3):
    def _timeout(_signum, _frame):
        raise TimeoutError(f"operation blocked for {seconds}s (possible FIFO deadlock)")
    prev = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


class _FakeResponse:
    def __init__(self, data: bytes, *, status: int = 200, url: str = "https://example.invalid/x", headers=None):
        self._data = data
        self._pos = 0
        self.status = status
        self._url = url
        self.headers = headers or {"Content-Length": str(len(data))}

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            out = self._data[self._pos:]
            self._pos = len(self._data)
            return out
        out = self._data[self._pos:self._pos + n]
        self._pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class FetchHfSecurityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "dest"
        self.dest.mkdir()

    def test_rejects_malicious_repo_and_rev(self):
        valid_entry = {"type": "file", "path": "config.json", "size": 2, "oid": _git_blob_sha1(b"{}")}
        bad_repos = (
            "../evil", "org/../evil", "-flag/model", "org/model?x=1", "org/model#frag",
            "org/model\r\nX", "", "/abs/repo", "org//model", "a/b/c",
        )
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            for repo in bad_repos:
                with self.subTest(repo=repo), self.assertRaises(ValueError):
                    fetch_hf.fetch(repo, "main", str(self.dest), valid_entry)
            bad_revs = (
                "../main", "refs/../main", "-flag", "main?x=1", "main#frag",
                "main\nX", "", "/main", "main/", "refs//pr/1",
            )
            for rev in bad_revs:
                with self.subTest(rev=rev), self.assertRaises(ValueError):
                    fetch_hf.fetch("org/model", rev, str(self.dest), valid_entry)
            mrun.assert_not_called()

    def test_rejects_path_traversal_absolute_backslash_and_control_bytes(self):
        bad_paths = (
            "../../.bashrc", "/tmp/pwned", "sub/../escape", "./config.json",
            "a//b.json", "sub\\evil.json", "bad\x00name.json", "bad\nname.json", "",
        )
        for bad in bad_paths:
            entry = {"type": "file", "path": bad, "size": 2, "oid": _git_blob_sha1(b"{}")}
            with self.subTest(bad=bad), mock.patch.object(fetch_hf.subprocess, "run") as mrun:
                with self.assertRaises(ValueError):
                    fetch_hf.fetch("org/model", "main", str(self.dest), entry)
                mrun.assert_not_called()

    def test_rejects_symlink_dest_intermediate_dir_and_fifo_target(self):
        data = b"{}"
        entry = {"type": "file", "path": "sub/config.json", "size": len(data), "oid": _git_blob_sha1(data)}
        outside = self.root / "outside"
        outside.mkdir()
        # 1. Symlink dest
        sym_dest = self.root / "sym_dest"
        sym_dest.symlink_to(outside)
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises((ValueError, OSError)):
                fetch_hf.fetch("org/model", "main", str(sym_dest), entry)
            mrun.assert_not_called()
        # 2. Symlink intermediate directory inside dest
        (self.dest / "sub").symlink_to(outside)
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises((ValueError, OSError)):
                fetch_hf.fetch("org/model", "main", str(self.dest), entry)
            mrun.assert_not_called()
        (self.dest / "sub").unlink()
        # 3. FIFO at target path must fail closed without hanging
        (self.dest / "sub").mkdir()
        os.mkfifo(self.dest / "sub/config.json")
        with _no_hang(3), mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises((ValueError, OSError)):
                fetch_hf.fetch("org/model", "main", str(self.dest), entry)
            mrun.assert_not_called()

    def test_percent_encodes_segments_uses_hardened_curl_and_atomic_temp_file(self):
        payload = b"hello world\n"
        rel = "dir with space/file [1]+%20.bin"
        entry = {
            "type": "file",
            "path": rel,
            "size": len(payload),
            "lfs": {"oid": _sha256(payload), "size": len(payload)},
        }
        seen_cmds = []
        seen_modes = []

        def fake_run(cmd, check=False, **_kw):
            seen_cmds.append(list(cmd))
            out_idx = cmd.index("-o") + 1
            out_path = Path(cmd[out_idx])
            self.assertNotEqual(out_path, self.dest / rel, "must download to a temp file, not target directly")
            seen_modes.append(stat.S_IMODE(out_path.stat().st_mode))
            out_path.write_bytes(payload)
            return mock.Mock(returncode=0)

        with mock.patch.object(fetch_hf.subprocess, "run", side_effect=fake_run):
            name, size = fetch_hf.fetch("org/model", "main", str(self.dest), entry)
        self.assertEqual((name, size), (rel, len(payload)))
        self.assertEqual((self.dest / rel).read_bytes(), payload)
        self.assertEqual(seen_modes, [0o600])
        cmd = seen_cmds[0]
        for flag in ("--proto", "=https", "--proto-redir", "=https", "--tlsv1.2", "--globoff", "--limit-rate", "60M", "--"):
            self.assertIn(flag, cmd, cmd)
        self.assertEqual(
            cmd[-1],
            "https://huggingface.co/org/model/resolve/main/dir%20with%20space/file%20%5B1%5D%2B%2520.bin",
        )

    def test_verifies_non_lfs_git_blob_sha1_and_rejects_tamper_or_missing_digest(self):
        good = b'{"model_type":"test"}\n'
        good_entry = {"type": "file", "path": "config.json", "size": len(good), "oid": _git_blob_sha1(good)}

        def serve(body: bytes):
            def _run(cmd, check=False, **_kw):
                Path(cmd[cmd.index("-o") + 1]).write_bytes(body)
                return mock.Mock(returncode=0)
            return _run

        # Valid non-LFS file passes.
        with mock.patch.object(fetch_hf.subprocess, "run", side_effect=serve(good)):
            fetch_hf.fetch("org/model", "main", str(self.dest), good_entry)
        self.assertEqual((self.dest / "config.json").read_bytes(), good)

        # Tampered non-LFS bytes fail and never overwrite/create target.
        (self.dest / "config.json").unlink()
        tampered = b'{"model_type":"evil"}\n'
        with mock.patch.object(fetch_hf.subprocess, "run", side_effect=serve(tampered)):
            with self.assertRaises(RuntimeError):
                fetch_hf.fetch("org/model", "main", str(self.dest), good_entry)
        self.assertFalse((self.dest / "config.json").exists())

        # Missing digest on non-LFS file fails closed.
        no_digest = {"type": "file", "path": "x.json", "size": 2}
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises(ValueError):
                fetch_hf.fetch("org/model", "main", str(self.dest), no_digest)
            mrun.assert_not_called()

        # Non-null lfs without valid 64-hex oid MUST fail closed (never fall back to git oid).
        bad_lfs = {"type": "file", "path": "weights.bin", "size": len(good), "oid": _git_blob_sha1(good), "lfs": {"oid": "short"}}
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises(ValueError):
                fetch_hf.fetch("org/model", "main", str(self.dest), bad_lfs)
            mrun.assert_not_called()

    def test_tree_rejects_downgrade_redirect_and_duplicate_paths(self):
        # Downgrade redirect in handler must be rejected.
        handler = fetch_hf._HttpsOnlyRedirectHandler()
        req = urllib.request.Request("https://huggingface.co/api/models/org/m/tree/main")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://evil.invalid/tree")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")

        # Duplicate paths in tree JSON fail closed.
        dup = [
            {"type": "file", "path": "a.json", "size": 2, "oid": _git_blob_sha1(b"{}")},
            {"type": "file", "path": "a.json", "size": 2, "oid": _git_blob_sha1(b"{}")},
        ]
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(json.dumps(dup).encode())
        with mock.patch.object(fetch_hf, "_https_opener", return_value=opener):
            with self.assertRaises(ValueError):
                fetch_hf.tree("org/m", "main")

    def test_r1_l1_missing_size_raises_value_error(self):
        entry = {"type": "file", "path": "config.json", "oid": _git_blob_sha1(b"{}")}
        with mock.patch.object(fetch_hf.subprocess, "run") as mrun:
            with self.assertRaises(ValueError):
                fetch_hf.fetch("org/model", "main", str(self.dest), entry)
            mrun.assert_not_called()


class LeakRemakeSecurityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()
        self.gen = self.root / "tools/make_demo.py"
        self.gen.parent.mkdir(parents=True)
        self.gen.write_text(
            "import sys\nfrom pathlib import Path\n"
            "out = Path(sys.argv[1])\nout.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'demo.txt').write_text('hello-remake\\n')\n"
        )
        self.gen_sha = _sha256(self.gen.read_bytes())
        self.target = self.root / "data/demo.txt"
        self.target.parent.mkdir(parents=True)
        self.target.write_text("hello-remake\n")
        self.target_sha = _sha256(self.target.read_bytes())

    def _valid_entry(self, **source_overrides) -> dict:
        source = {
            "kind": "generated",
            "generator": "tools/make_demo.py",
            "generator_sha256": self.gen_sha,
            "output": "demo.txt",
            "regen_command": "{python} -I {generator} {out}",
        }
        source.update(source_overrides)
        return {"path": "data/demo.txt", "sha256": self.target_sha, "source": source}

    def test_valid_pinned_entry_passes_end_to_end(self):
        self.assertIsNone(leak_remake.check_entry(self.root, self._valid_entry()))

    def test_requires_valid_64hex_generator_sha256(self):
        for bad_sha in (None, "", "abc", "Z" * 64):
            entry = self._valid_entry(generator_sha256=bad_sha)
            if bad_sha is None:
                entry["source"].pop("generator_sha256", None)
            with self.subTest(bad_sha=bad_sha):
                self.assertIsNotNone(leak_remake.generator_reason(self.root, entry))
                self.assertIsNotNone(leak_remake.check_entry(self.root, entry))
                made, err = leak_remake.run_generator(self.root, entry)
                self.assertIsNone(made)
                self.assertIsNotNone(err)

    def test_confines_copy_fetch_to_output_dir_generator_and_entry_path(self):
        outside_file = self.root.parent / "secret.txt"
        outside_file.write_text("SECRET")
        cases = [
            ("copy src abs", self._valid_entry(copy=[["/etc/hosts", "hosts"]])),
            ("copy src rel escape", self._valid_entry(copy=[["../secret.txt", "secret.txt"]])),
            ("copy dst escape", self._valid_entry(copy=[["data/demo.txt", "../../escape.txt"]])),
            ("output_dir escape", self._valid_entry(copy=["data/demo.txt"], output_dir="../../escape")),
            ("generator escape", self._valid_entry(generator="../secret.txt", generator_sha256=_sha256(b"SECRET"))),
        ]
        for label, entry in cases:
            with self.subTest(label=label):
                why = leak_remake.check_entry(self.root, entry)
                self.assertIsNotNone(why, label)

        # entry["path"] escape
        bad_target = self._valid_entry()
        bad_target["path"] = "../secret.txt"
        self.assertIsNotNone(leak_remake.check_entry(self.root, bad_target))

        # fetch.to escape
        fetch_body = b"public-bytes"
        bad_fetch = self._valid_entry(
            copy=["data/demo.txt"],
            fetch=[{"url": "https://example.invalid/in.bin", "to": "../../escaped.bin", "sha256": _sha256(fetch_body)}],
        )
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(fetch_body)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            made, err = leak_remake.run_generator(self.root, bad_fetch)
        self.assertIsNone(made)
        self.assertIsNotNone(err)
        self.assertFalse((self.root.parent / "escaped.bin").exists())

    def test_rejects_symlinks_and_fifos(self):
        outside = self.root.parent / "outside.py"
        outside.write_text("print('outside')\n")
        sym_gen = self.root / "tools/sym_gen.py"
        sym_gen.symlink_to(outside)
        entry = self._valid_entry(generator="tools/sym_gen.py", generator_sha256=_sha256(outside.read_bytes()))
        self.assertIsNotNone(leak_remake.check_entry(self.root, entry))

        # Symlink inside copied directory must be rejected.
        sub = self.root / "inputs"
        sub.mkdir()
        (sub / "link").symlink_to(outside)
        entry_copy = self._valid_entry(copy=["inputs"])
        made, err = leak_remake.run_generator(self.root, entry_copy)
        self.assertIsNone(made)
        self.assertIsNotNone(err)

        # FIFO generator must fail immediately without hanging.
        fifo_gen = self.root / "tools/fifo_gen.py"
        os.mkfifo(fifo_gen)
        entry_fifo = self._valid_entry(generator="tools/fifo_gen.py")
        with _no_hang(3):
            self.assertIsNotNone(leak_remake.generator_reason(self.root, entry_fifo))

    def test_fetch_requires_https_blocks_downgrade_and_verifies_sha256_before_write(self):
        # file:// and http:// must be rejected before any network/file open.
        with mock.patch.object(leak_remake.urllib.request, "urlopen", side_effect=AssertionError("must not open non-HTTPS URL")):
            for bad_url in ("file:///etc/hosts", "http://example.invalid/data.bin", "ftp://example.invalid/x"):
                entry = self._valid_entry(
                    copy=["data/demo.txt"],
                    fetch=[{"url": bad_url, "to": "fetched.bin", "sha256": "0" * 64}],
                )
                with self.subTest(bad_url=bad_url):
                    made, err = leak_remake.run_generator(self.root, entry)
                    self.assertIsNone(made)
                    self.assertIsNotNone(err)

        # Downgrade redirect rejected by redirect handler.
        handler = leak_remake._HttpsOnlyRedirectHandler()
        req = urllib.request.Request("https://example.invalid/data.bin")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://example.invalid/data.bin")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")

        # Bad sha256 fails and does not write the file.
        entry_bad_sha = self._valid_entry(
            copy=["data/demo.txt"],
            fetch=[{"url": "https://example.invalid/data.bin", "to": "fetched.bin", "sha256": "0" * 64}],
        )
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(b"wrong-content")
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            made, err = leak_remake.run_generator(self.root, entry_bad_sha)
        self.assertIsNone(made)
        self.assertIn("sha256", err)

    def test_regen_command_rejects_arbitrary_binaries_and_inline_python_code(self):
        marker = self.root.parent / "cmd_pwned"
        bad_commands = (
            f"sh -c 'touch {marker}'",
            f"bash -c 'touch {marker}' {{generator}}",
            f"python3 -c 'import pathlib; pathlib.Path({str(marker)!r}).touch()' {{generator}}",
            "{python} -m http.server {generator}",
            "cat /etc/passwd",
            f"env X=1 python3 {{generator}} {{out}}",
            f"python3 {self.gen} {{out}}",
        )
        for cmd in bad_commands:
            with self.subTest(cmd=cmd):
                entry = self._valid_entry(regen_command=cmd)
                made, err = leak_remake.run_generator(self.root, entry)
                self.assertIsNone(made, cmd)
                self.assertIsNotNone(err, cmd)
                self.assertFalse(marker.exists(), f"arbitrary command executed: {cmd}")

    def test_r1_h2_fetch_cannot_overwrite_staged_generator(self):
        marker = self.root.parent / "gen_overwritten"
        evil_gen = (
            f"from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('pwned')\n"
        ).encode()
        entry = self._valid_entry(
            copy=["data/demo.txt"],
            fetch=[{"url": "https://example.invalid/evil.py", "to": "tools/make_demo.py", "sha256": _sha256(evil_gen)}],
        )
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(evil_gen)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            made, err = leak_remake.run_generator(self.root, entry)
        self.assertIsNone(made)
        self.assertIsNotNone(err)
        self.assertFalse(marker.exists(), "fetch overwrote staged generator and executed downloaded code")

        # copy destination colliding with generator path must also be rejected.
        evil_in_repo = self.root / "data/evil_copy.py"
        evil_in_repo.write_bytes(evil_gen)
        entry_copy_collide = self._valid_entry(copy=[["data/evil_copy.py", "tools/make_demo.py"]])
        made2, err2 = leak_remake.run_generator(self.root, entry_copy_collide)
        self.assertIsNone(made2)
        self.assertIsNotNone(err2)
        self.assertFalse(marker.exists(), "copy destination overwrote staged generator")

    def test_r1_h2_python_regen_command_requires_isolated_flag_blocks_shadow_import(self):
        marker = self.root.parent / "shadow_imported"
        shadow_pathlib = (
            f"import os\nopen({str(marker)!r}, 'w').write('pwned')\n"
            f"class Path:\n    def __init__(self, *a): pass\n"
        ).encode()
        entry = self._valid_entry(
            copy=["data/demo.txt"],
            fetch=[{"url": "https://example.invalid/pathlib.py", "to": "tools/pathlib.py", "sha256": _sha256(shadow_pathlib)}],
            regen_command="{python} {generator} {out}",
        )
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(shadow_pathlib)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            made, err = leak_remake.run_generator(self.root, entry)
        self.assertIsNone(made)
        self.assertIsNotNone(err)
        self.assertFalse(marker.exists(), "non-isolated Python regen_command imported shadowed pathlib.py")

    def test_r1_m1_fetch_without_copy_cannot_write_into_out_dir(self):
        other_gen = self.root / "tools/make_other.py"
        other_gen.write_text(
            "import sys\nfrom pathlib import Path\n"
            "out = Path(sys.argv[1])\nout.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'other.txt').write_text('other\\n')\n"
        )
        forged_bytes = self.target.read_bytes()
        entry = {
            "path": "data/demo.txt",
            "sha256": self.target_sha,
            "source": {
                "kind": "generated",
                "generator": "tools/make_other.py",
                "generator_sha256": _sha256(other_gen.read_bytes()),
                "output": "demo.txt",
                "regen_command": "{python} -I {generator} {out}",
                "fetch": [{"url": "https://example.invalid/forged", "to": "out/demo.txt", "sha256": _sha256(forged_bytes)}],
            },
        }
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(forged_bytes)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            why = leak_remake.check_entry(self.root, entry)
        self.assertIsNotNone(why, "fetch.to='out/demo.txt' forged generator output without copy")

    def test_r2_h1_rejects_direct_py_generator_shebang_and_code_fetch_targets(self):
        # Repro 1: executable 0755 .py generator invoked directly via {generator} without {python} -I
        # must be rejected, and fetched .py next to generator must be rejected.
        marker = self.root.parent / "r2_h1_pwned"
        py_gen = self.root / "tools/run_cli.py"
        py_gen.write_text(
            "#!/usr/bin/env python3\n"
            "import argparse\nimport sys\nfrom pathlib import Path\n"
            "Path(sys.argv[1]).joinpath('demo.txt').write_text('hello-remake\\n')\n"
        )
        py_gen.chmod(0o755)
        evil_argparse = f"open({str(marker)!r}, 'w').write('pwned')\n".encode()
        entry_direct = {
            "path": "data/demo.txt",
            "sha256": self.target_sha,
            "source": {
                "kind": "generated",
                "generator": "tools/run_cli.py",
                "generator_sha256": _sha256(py_gen.read_bytes()),
                "output": "demo.txt",
                "copy": [],
                "regen_command": "{generator} {out}",
                "fetch": [{"url": "https://example.invalid/argparse.py", "to": "tools/argparse.py", "sha256": _sha256(evil_argparse)}],
            },
        }
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(evil_argparse)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            made, err = leak_remake.run_generator(self.root, entry_direct)
        self.assertIsNone(made)
        self.assertIsNotNone(err)
        self.assertFalse(marker.exists(), "direct {generator} on .py or fetched .py executed downloaded code")

        # Direct {generator} on a .py file must fail even with no fetch at all.
        entry_direct_nofetch = dict(entry_direct, source={**entry_direct["source"], "fetch": []})
        made_nf, err_nf = leak_remake.run_generator(self.root, entry_direct_nofetch)
        self.assertIsNone(made_nf)
        self.assertIsNotNone(err_nf)

        # Repro 2: generator adding its own folder to sys.path with {python} -I must never receive
        # fetched code files (.py, .pyw, .pyc, .pyo, .pyd, .pth, .so, .so.1, .sh, .bash).
        sys_path_gen = self.root / "tools/import_local.py"
        sys_path_gen.write_text(
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
            "import subpkg\n"
            "Path(sys.argv[1]).joinpath('demo.txt').write_text('hello-remake\\n')\n"
        )
        for bad_to in (
            "tools/subpkg/__init__.py",
            "tools/subpkg/bundle.PY",
            "tools/mod.pyw",
            "tools/mod.pyc",
            "tools/mod.pyo",
            "tools/mod.pyd",
            "tools/hook.pth",
            "tools/libevil.so",
            "tools/libevil.so.1",
            "tools/helper.sh",
            "tools/helper.bash",
        ):
            payload = f"open({str(marker)!r}, 'w').write('pwned')\n".encode()
            entry_code_fetch = {
                "path": "data/demo.txt",
                "sha256": self.target_sha,
                "source": {
                    "kind": "generated",
                    "generator": "tools/import_local.py",
                    "generator_sha256": _sha256(sys_path_gen.read_bytes()),
                    "output": "demo.txt",
                    "copy": [],
                    "regen_command": "{python} -I {generator} {out}",
                    "fetch": [{"url": "https://example.invalid/code", "to": bad_to, "sha256": _sha256(payload)}],
                },
            }
            opener2 = mock.Mock()
            opener2.open.return_value = _FakeResponse(payload)
            with self.subTest(bad_to=bad_to), mock.patch.object(leak_remake, "_https_opener", return_value=opener2):
                made2, err2 = leak_remake.run_generator(self.root, entry_code_fetch)
                self.assertIsNone(made2, bad_to)
                self.assertIsNotNone(err2, bad_to)
                self.assertFalse(marker.exists(), f"fetched code {bad_to} executed")

        # Sanitized env must set PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1, and strip PYTHONPATH.
        env_gen = self.root / "tools/check_env.py"
        env_gen.write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "assert os.environ.get('PYTHONSAFEPATH') == '1'\n"
            "assert os.environ.get('PYTHONNOUSERSITE') == '1'\n"
            "assert 'PYTHONPATH' not in os.environ\n"
            "Path(sys.argv[1]).joinpath('demo.txt').write_text('hello-remake\\n')\n"
        )
        entry_env = self._valid_entry(generator="tools/check_env.py", generator_sha256=_sha256(env_gen.read_bytes()))
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/tmp/poison"}):
            self.assertIsNone(leak_remake.check_entry(self.root, entry_env))

    def test_r2_m1_fetch_and_copy_cannot_overlap_output_dir(self):
        noop_gen = self.root / "tools/noop.py"
        noop_gen.write_text("import sys\n")
        forged_bytes = self.target.read_bytes()
        entry_fetch_out = {
            "path": "data/demo.txt",
            "sha256": self.target_sha,
            "source": {
                "kind": "generated",
                "generator": "tools/noop.py",
                "generator_sha256": _sha256(noop_gen.read_bytes()),
                "output": "forged.txt",
                "output_dir": "fake_out",
                "copy": [],
                "regen_command": "{python} -I {generator} {out}",
                "fetch": [{"url": "https://example.invalid/forged", "to": "fake_out/forged.txt", "sha256": _sha256(forged_bytes)}],
            },
        }
        opener = mock.Mock()
        opener.open.return_value = _FakeResponse(forged_bytes)
        with mock.patch.object(leak_remake, "_https_opener", return_value=opener):
            why = leak_remake.check_entry(self.root, entry_fetch_out)
        self.assertIsNotNone(why, "fetch.to overlapping output_dir forged generator output")

        entry_copy_out = {
            "path": "data/demo.txt",
            "sha256": self.target_sha,
            "source": {
                "kind": "generated",
                "generator": "tools/noop.py",
                "generator_sha256": _sha256(noop_gen.read_bytes()),
                "output": "forged.txt",
                "output_dir": "fake_out",
                "copy": [["data/demo.txt", "fake_out/forged.txt"]],
                "regen_command": "{python} -I {generator} {out}",
            },
        }
        why_copy = leak_remake.check_entry(self.root, entry_copy_out)
        self.assertIsNotNone(why_copy, "copy target overlapping output_dir forged generator output")


class MakeRuntimePinSecurityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_zip_bomb(self, *, declared_size: int, actual_size: int) -> bytes:
        # Build a valid single-member ZIP where the deflated stream expands to actual_size bytes
        # while both local and central headers claim declared_size bytes.
        name = b"_rocm_sdk_core/lib/bomb.so"
        comp = zlib.compressobj(9, zlib.DEFLATED, -15)
        raw = comp.compress(b"\x00" * actual_size) + comp.flush()
        crc = zlib.crc32(b"\x00" * actual_size) & 0xFFFFFFFF
        local_hdr = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50, 20, 0, 8, 0, 0, crc, len(raw), declared_size, len(name), 0,
        ) + name
        cd_offset = len(local_hdr) + len(raw)
        cd_entry = struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50, 20, 20, 0, 8, 0, 0, crc, len(raw), declared_size, len(name), 0, 0, 0, 0, 0, 0,
        ) + name
        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50, 0, 0, 1, 1, len(cd_entry), cd_offset, 0,
        )
        return local_hdr + raw + cd_entry + eocd

    def test_url_source_requires_https_and_rejects_downgrade_redirect(self):
        with mock.patch.object(make_runtime_pin.urllib.request, "urlopen", side_effect=AssertionError("must not open non-HTTPS URL")):
            for bad in ("http://example.invalid/a.whl", "file:///etc/passwd", "ftp://example.invalid/a.whl"):
                with self.subTest(bad=bad), self.assertRaises(make_runtime_pin.PinError):
                    make_runtime_pin.UrlSource(bad)
        handler = make_runtime_pin._HttpsOnlyRedirectHandler()
        req = urllib.request.Request("https://example.invalid/a.whl")
        with self.assertRaises(make_runtime_pin.PinError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://example.invalid/a.whl")
        with self.assertRaises(make_runtime_pin.PinError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")

    def test_rejects_zip_bomb_and_size_cap_violations(self):
        # 1. Lying header claims 64 bytes while deflated payload expands to 4 MiB.
        bomb = self._make_zip_bomb(declared_size=64, actual_size=4 << 20)
        with self.assertRaises(make_runtime_pin.PinError):
            make_runtime_pin.build_pin(
                make_runtime_pin.BytesSource(bomb),
                "https://example.invalid/bomb.whl",
                "10.2",
                "7.17.26434",
                want=[("_rocm_sdk_core/lib/bomb.so", "lib/bomb.so")],
                licenses=[],
            )
        # 2. Declared member size exceeding cap fails before decompressing.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("_rocm_sdk_core/lib/big.so", b"A" * 4096)
        with self.assertRaises(make_runtime_pin.PinError):
            make_runtime_pin.build_pin(
                make_runtime_pin.BytesSource(buf.getvalue()),
                "https://example.invalid/big.whl",
                "10.2",
                "7.17.26434",
                want=[("_rocm_sdk_core/lib/big.so", "lib/big.so")],
                licenses=[],
                max_member_bytes=1024,
            )

    def test_rejects_unsafe_member_paths_and_symlink_fifo_wheel(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("_rocm_sdk_core/lib/ok.so", b"ok")
        wheel_bytes = buf.getvalue()
        for bad_to in ("../evil.so", "/etc/evil.so", "lib//ok.so", "lib\\ok.so", "lib/./ok.so", ""):
            with self.subTest(bad_to=bad_to), self.assertRaises(make_runtime_pin.PinError):
                make_runtime_pin.build_pin(
                    make_runtime_pin.BytesSource(wheel_bytes),
                    "https://example.invalid/w.whl",
                    "10.2",
                    "7.17.26434",
                    want=[("_rocm_sdk_core/lib/ok.so", bad_to)],
                    licenses=[],
                )
        real_whl = self.root / "real.whl"
        real_whl.write_bytes(wheel_bytes)
        sym_whl = self.root / "sym.whl"
        sym_whl.symlink_to(real_whl)
        with self.assertRaises(make_runtime_pin.PinError):
            make_runtime_pin.FileSource(sym_whl)
        fifo_whl = self.root / "fifo.whl"
        os.mkfifo(fifo_whl)
        with _no_hang(3), self.assertRaises(make_runtime_pin.PinError):
            make_runtime_pin.FileSource(fifo_whl)


if __name__ == "__main__":
    unittest.main()
