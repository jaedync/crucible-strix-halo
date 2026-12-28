"""Tests for tools/version_gate.py: tree version, served /v1/models, and bundle commit check."""

from __future__ import annotations

from bundle_fakes import FIVE_PLUGINS, SIX_PLUGINS, write_bundle
import contextlib
import http.server
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import version_gate  # noqa: E402

GATE = ROOT / "tools/version_gate.py"


def make_tree(root: Path, version: str = "0.34.0", header: str | None = None) -> Path:
    (root / "engine/cli").mkdir(parents=True, exist_ok=True)
    (root / "VERSION").write_text(version + "\n")
    (root / "engine/cli/version.h").write_text(f'#define ENGINE_BUILD_VERSION "{header or version}"\n')
    return root


def _git_env() -> dict[str, str]:
    email = "test" + chr(64) + "example.org"
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": email,
    }


def make_tagged_repo(root: Path, tag: str = "v0.34.0") -> tuple[Path, str]:
    make_tree(root, version=tag.lstrip("v"))
    env = _git_env()
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "commit", "-q", "-m", f"feat: {tag}"],
        ["git", "tag", "-a", tag, "-m", tag],
    ):
        subprocess.run(cmd, cwd=root, env=env, check=True)
    commit = subprocess.check_output(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], cwd=root, text=True).strip()
    return root, commit


def make_assets(root: Path, tag: str, commit: str, *, manifest_tag: str | None = None, sums_ok: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_bundle(root, tag, commit, change=lambda entries, m: m.update(tag=manifest_tag or tag))
    if not sums_ok:
        (root / "SHA256SUMS").write_text("invalid\n")
    return root


class Models(http.server.BaseHTTPRequestHandler):
    reply: dict = {}

    def do_GET(self) -> None:  # noqa: N802
        data = json.dumps(Models.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Models)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-I", str(GATE), *args], capture_output=True, text=True, check=False)


def test_tree_version_matching_and_mismatch(tmp_path):
    assert version_gate.check_tree("v0.34.0", make_tree(tmp_path / "ok")) == []
    problems = version_gate.check_tree("v0.34.0", make_tree(tmp_path / "bad", "0.33.1", header="0.34.0"))
    assert len(problems) == 1 and "VERSION" in problems[0]
    # Regression (review A6): missing engine/cli/version.h when engine/ exists must fail.
    no_hdr = tmp_path / "no_hdr"
    (no_hdr / "engine").mkdir(parents=True)
    (no_hdr / "VERSION").write_text("0.34.0\n")
    missing_problems = version_gate.check_tree("v0.34.0", no_hdr)
    assert any("version.h" in p for p in missing_problems)


def test_served_version_matching_and_mismatch(server):
    Models.reply = {"object": "list", "crucible_version": "0.34.0", "data": [{"id": "c", "crucible_version": "0.34.0"}]}
    assert version_gate.check_served("v0.34.0", server) == []
    Models.reply = {"object": "list", "crucible_version": "0.33.1", "data": [{"id": "c", "crucible_version": "0.33.1"}]}
    assert version_gate.check_served("v0.34.0", server)


def test_manifest_commit_matching_public_tag_passes(tmp_path):
    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.34.0")
    assets = make_assets(tmp_path / "dist", "v0.34.0", commit)
    assert version_gate.check_manifest("v0.34.0", repo, assets) == []
    done = cli("v0.34.0", "--tree", str(repo), "--assets", str(assets))
    assert done.returncode == 0 and "VERSION GATE PASS v0.34.0" in done.stdout


@pytest.mark.parametrize("tag,accepted", [
    ("v0.44.27", True), ("v0.44.34", False), ("v0.45.1", True), ("v0.45.2", False),
])
def test_five_plugins_only_match_their_published_tags(tmp_path, tag, accepted):
    repo, commit = make_tagged_repo(tmp_path / "pub", tag)
    assets = tmp_path / "dist"
    assets.mkdir()
    write_bundle(assets, tag, commit, plugins=FIVE_PLUGINS)
    problems = version_gate.check_manifest(tag, repo, assets)
    assert (not problems) == accepted, problems


@pytest.mark.parametrize("tag,accepted", [
    ("v0.46.0", True), ("v0.54.0", True), ("v0.55.0", True), ("v0.55.1", False), ("v0.56.0", False),
])
def test_six_plugins_only_match_their_published_tags(tmp_path, tag, accepted):
    repo, commit = make_tagged_repo(tmp_path / "pub", tag)
    assets = tmp_path / "dist"
    assets.mkdir()
    write_bundle(assets, tag, commit, plugins=SIX_PLUGINS)
    problems = version_gate.check_manifest(tag, repo, assets)
    assert (not problems) == accepted, problems


def test_manifest_commit_differing_from_public_tag_fails(tmp_path):
    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.34.0")
    wrong = "1" * 40 if commit != "1" * 40 else "2" * 40
    assets = make_assets(tmp_path / "dist", "v0.34.0", wrong)
    problems = version_gate.check_manifest("v0.34.0", repo, assets)
    assert len(problems) == 1 and wrong in problems[0] and commit in problems[0]
    done = cli("v0.34.0", "--tree", str(repo), "--assets", str(assets))
    assert done.returncode == 1 and "VERSION GATE FAIL v0.34.0" in done.stdout


def test_manifest_wrong_tag_and_stale_sha256sums_fail(tmp_path):
    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.34.0")
    assets = make_assets(tmp_path / "dist", "v0.34.0", commit, manifest_tag="v0.33.9")
    problems = version_gate.check_manifest("v0.34.0", repo, assets)
    assert any("tag" in p and "v0.33.9" in p for p in problems)
    make_assets(assets, "v0.34.0", commit, sums_ok=False)
    assert "SHA256SUMS" in version_gate.check_manifest("v0.34.0", repo, assets)[0]


def test_gate_requires_exactly_two_regular_files(tmp_path):
    repo, commit = make_tagged_repo(tmp_path / "pub")
    assets = make_assets(tmp_path / "dist", "v0.34.0", commit)
    extra = assets / "stale.gz"
    extra.touch()
    assert version_gate.check_manifest("v0.34.0", repo, assets)
    extra.unlink()
    for path in list(assets.iterdir()):
        moved = path.rename(tmp_path / path.name)
        path.symlink_to(moved)
        assert version_gate.check_manifest("v0.34.0", repo, assets)
        moved.replace(path)


@pytest.mark.parametrize("label,mutate,want", [
    ("dirty build_info", lambda m: m["build_info"].update(dirty="1"), "dirty"),
    ("missing dirty", lambda m: m["build_info"].pop("dirty", None), "dirty"),
    ("mismatched build_info commit", lambda m: m["build_info"].update(commit="0" * 40), "commit"),
    ("mismatched build_info binary_sha256", lambda m: m["build_info"].update(binary_sha256="0" * 64), "binary_sha256"),
    ("empty build_info", lambda m: m["build_info"].clear(), "dirty"),
])
def test_manifest_rejects_dirty_or_mismatched_build_info(tmp_path, label, mutate, want):
    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.34.0")
    assets = tmp_path / "dist"
    assets.mkdir()
    write_bundle(assets, "v0.34.0", commit, change=lambda _entries, m: mutate(m))
    problems = version_gate.check_manifest("v0.34.0", repo, assets)
    assert problems and any(want in p for p in problems), (label, problems)


@pytest.mark.parametrize("bad_url", [
    "file:///etc/passwd",
    "ftp://example.invalid/v1/models",
    "http://example.invalid:8790",
    "http://198.51.100.10:8790",
    "https://user:pass@example.org:8790",
    "http://127.0.0.1:8790?query=1",
    "http://127.0.0.1:8790?",
    "https://example.org?",
    "https://example.org#",
    "https://example.invalid/path#frag",
])
def test_check_served_rejects_unsafe_url_schemes_and_remote_http(tmp_path, bad_url, monkeypatch):
    called = False

    def fail_opener(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("network opener must not be called for invalid URL")

    monkeypatch.setattr(version_gate.urllib.request, "build_opener", fail_opener)
    key = tmp_path / "key"
    key.write_text("secret-token\n")
    with pytest.raises(version_gate.GateError):
        version_gate.check_served("v0.34.0", bad_url, key_file=key)
    assert not called
    done = cli("v0.34.0", "--url", bad_url)
    assert done.returncode == 2


def test_check_served_caps_response_size(monkeypatch):
    class FakeReply:
        def __init__(self, payload: bytes):
            self._payload = payload
            self._pos = 0

        def read(self, n: int = -1) -> bytes:
            if n < 0:
                chunk = self._payload[self._pos:]
                self._pos = len(self._payload)
                return chunk
            chunk = self._payload[self._pos:self._pos + n]
            self._pos += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class FakeOpener:
        def open(self, _req, timeout=15):
            return FakeReply(b'{"crucible_version":"0.34.0","pad":"' + b"x" * (2 << 20) + b'"}')

    monkeypatch.setattr(version_gate.urllib.request, "build_opener", lambda *_a: FakeOpener())
    problems = version_gate.check_served("v0.34.0", "https://example.invalid:8790")
    assert problems and any("size" in p.lower() or "bytes" in p.lower() or "large" in p.lower() for p in problems), problems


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


def test_check_served_rejects_symlink_fifo_and_crlf_key_file(tmp_path):
    real_key = tmp_path / "real.key"
    real_key.write_text("tok\n")
    sym_key = tmp_path / "sym.key"
    sym_key.symlink_to(real_key)
    with pytest.raises(version_gate.GateError):
        version_gate.check_served("v0.34.0", "https://example.invalid", key_file=sym_key)

    fifo_key = tmp_path / "fifo.key"
    os.mkfifo(fifo_key)
    with _no_hang(3), pytest.raises(version_gate.GateError):
        version_gate.check_served("v0.34.0", "https://example.invalid", key_file=fifo_key)

    crlf_key = tmp_path / "crlf.key"
    crlf_key.write_text("tok\r\nX-Injected: 1")
    with pytest.raises(version_gate.GateError):
        version_gate.check_served("v0.34.0", "https://example.invalid", key_file=crlf_key)


def test_check_manifest_rejects_fifo_sums_file(tmp_path):
    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.34.0")
    assets = make_assets(tmp_path / "dist", "v0.34.0", commit)
    (assets / "SHA256SUMS").unlink()
    os.mkfifo(assets / "SHA256SUMS")
    with _no_hang(3):
        problems = version_gate.check_manifest("v0.34.0", repo, assets)
    assert problems

