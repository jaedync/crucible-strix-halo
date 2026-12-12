"""Tests for tools/version_gate.py: tree version, served /v1/models, and .needs manifest commit check."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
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
    stem = f"crucible-engine-{tag}-gfx1151-rocm10.2-linux-x86_64"
    needs = root / f"{stem}.needs"
    needs.write_text(f"format 1\ntag {manifest_tag or tag}\ncommit {commit}\narch gfx1151\nrocm 10.2\n")
    digest = hashlib.sha256(needs.read_bytes()).hexdigest() if sums_ok else "0" * 64
    (root / "SHA256SUMS").write_text(f"{digest}  {needs.name}\n")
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
    assets = make_assets(tmp_path / "dist", "v0.34.0", commit, manifest_tag="v0.33.9", sums_ok=False)
    problems = version_gate.check_manifest("v0.34.0", repo, assets)
    assert any("tag" in p and "v0.33.9" in p for p in problems)
    assert any("SHA256SUMS" in p for p in problems)


def test_manifest_with_compat_series_passes_and_rejects_stray_or_tampered_compat(tmp_path):
    import gzip

    repo, commit = make_tagged_repo(tmp_path / "pub", "v0.44.7")
    dist = tmp_path / "dist"
    dist.mkdir()

    def write_gz(path: Path, data: bytes) -> str:
        with gzip.GzipFile(path, "wb", mtime=0) as gz:
            gz.write(data)
        return hashlib.sha256(data).hexdigest()

    def write_sums(paths: list[Path]) -> None:
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(paths, key=lambda x: x.name)]
        (dist / "SHA256SUMS").write_text("\n".join(lines) + "\n")

    eng_sha = write_gz(dist / "crucible-engine-v0.44.7-gfx1151-rocm10.2-linux-x86_64.gz", b"engine-bytes")
    write_gz(dist / "crucible-engine-v0.44.7-gfx1151-rocm7.2-linux-x86_64.gz", b"engine-bytes")
    srv_sha = write_gz(dist / "crucible-v0.44.7-linux-x86_64.gz", b"server-bytes")
    fn_sha = write_gz(dist / "libcrucible_flashnext-v0.44.7-gfx1151-rocm10.2-linux-x86_64.so.gz", b"fn-bytes")
    write_gz(dist / "libcrucible_flashnext-v0.44.7-gfx1151-rocm7.2-linux-x86_64.so.gz", b"fn-bytes")

    p_needs = dist / "crucible-engine-v0.44.7-gfx1151-rocm10.2-linux-x86_64.needs"
    c_needs = dist / "crucible-engine-v0.44.7-gfx1151-rocm7.2-linux-x86_64.needs"
    body = (
        f"format 1\ntag v0.44.7\ncommit {commit}\narch gfx1151\nrocm {{series}}\n"
        f"binary_sha256 {eng_sha}\nserver_binary_sha256 {srv_sha}\nflashnext_plugin_sha256 {fn_sha}\n"
    )
    p_needs.write_text(body.format(series="10.2"))
    c_needs.write_text(body.format(series="7.2"))

    all_files = [
        p_needs, c_needs,
        dist / "crucible-engine-v0.44.7-gfx1151-rocm10.2-linux-x86_64.gz",
        dist / "crucible-engine-v0.44.7-gfx1151-rocm7.2-linux-x86_64.gz",
        dist / "crucible-v0.44.7-linux-x86_64.gz",
        dist / "libcrucible_flashnext-v0.44.7-gfx1151-rocm10.2-linux-x86_64.so.gz",
        dist / "libcrucible_flashnext-v0.44.7-gfx1151-rocm7.2-linux-x86_64.so.gz",
    ]
    write_sums(all_files)
    assert version_gate.check_manifest("v0.44.7", repo, dist) == []
    assert version_gate.check_manifest("v0.44.7", repo, p_needs) == []

    # Truly unmanifested stray file must still fail.
    stray = dist / "stray-extra.gz"
    write_gz(stray, b"stray")
    write_sums(all_files + [stray])
    stray_problems = version_gate.check_manifest("v0.44.7", repo, dist)
    assert any("unmanifested asset stray-extra.gz" in p for p in stray_problems), stray_problems
    stray.unlink()

    # Orphan compat .gz without its compat .needs manifest must fail as unmanifested.
    write_sums([p for p in all_files if p != c_needs])
    orphan_problems = version_gate.check_manifest("v0.44.7", repo, dist)
    assert any("unmanifested asset crucible-engine-v0.44.7-gfx1151-rocm7.2-linux-x86_64.gz" in p for p in orphan_problems), orphan_problems

    # Tampered compat .needs with a different binary_sha256 than primary must fail.
    c_needs.write_text(body.format(series="7.2").replace(eng_sha, "0" * 64))
    write_sums(all_files)
    mismatch_problems = version_gate.check_manifest("v0.44.7", repo, dist)
    assert any("differ from primary" in p for p in mismatch_problems), mismatch_problems
