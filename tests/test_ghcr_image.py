"""Tests for Dockerfile.ghcr, .github/workflows/ghcr.yml, and docs/DOCKER.md GHCR guide."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE_GHCR = ROOT / "Dockerfile.ghcr"
WORKFLOW_GHCR = ROOT / ".github/workflows/ghcr.yml"
DOCKER_DOC = ROOT / "docs/DOCKER.md"

sys.path.insert(0, str(ROOT / "tools"))
from crucible_cli import bundle  # noqa: E402


def _stages(dockerfile: str) -> list[str]:
    return re.split(r"^FROM\s+", dockerfile, flags=re.M)[1:]


def _extract_unpack_verifier(dockerfile: str) -> str:
    """Extract the inline Python archive-verification script from Dockerfile.ghcr."""
    match = re.search(
        r"RUN printf '%s\\n' \\\n(.*?)\n\s+\| CRUCIBLE_VERSION=",
        dockerfile,
        flags=re.S,
    )
    if not match:
        raise AssertionError("Could not locate inline Python verifier in Dockerfile.ghcr")
    lines: list[str] = []
    for raw_line in match.group(1).splitlines():
        stripped = raw_line.strip()
        if stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        if not (stripped.startswith("'") and stripped.endswith("'")):
            raise AssertionError(f"Expected single-quoted shell literal line: {stripped!r}")
        lines.append(stripped[1:-1])
    return "\n".join(lines) + "\n"


def _make_release_bundle(
    dest: Path,
    *,
    tag: str = "v0.44.32",
    commit: str = "a" * 40,
    dirty: str = "0",
    tamper_member: str | None = None,
    extra_member: tuple[str, bytes] | None = None,
    symlink_member: str | None = None,
    corrupt_sums: bool = False,
) -> tuple[Path, Path]:
    """Create a synthetic release archive and SHA256SUMS matching tools/release_engine.py."""
    asset = bundle.asset_name(tag)
    archive = dest / asset
    payloads = {name: f"synthetic-{name}-{tag}\n".encode() for name in bundle.FILES}
    members = {
        name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in payloads.items()
    }
    manifest = {
        "schema_version": 2,
        "tag": tag,
        "commit": commit,
        "arch": bundle.ARCH,
        "rocm_series": bundle.ROCM_SERIES,
        "glibc_floor": "2.34",
        "glibcxx_floor": "3.4.30",
        "needs_extra": [],
        "rocm_needs": [],
        "build_info": {
            "commit": commit,
            "dirty": dirty,
            "binary_sha256": members["libcrucible_flashnext.so"]["sha256"],
        },
        "members": members,
    }
    if tamper_member is not None:
        payloads[tamper_member] = b"tampered-binary-content\n"

    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    with archive.open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=9
    ) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(payloads):
                data = payloads[name]
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755
                tar.addfile(info, io.BytesIO(data))
            if extra_member is not None:
                ename, edata = extra_member
                info = tarfile.TarInfo(ename)
                info.size = len(edata)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(edata))
            if symlink_member is not None:
                info = tarfile.TarInfo(symlink_member)
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tar.addfile(info)
            minfo = tarfile.TarInfo("manifest.json")
            minfo.size = len(manifest_bytes)
            tar.addfile(minfo, io.BytesIO(manifest_bytes))

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if corrupt_sums:
        digest = ("0" if digest[0] != "0" else "1") + digest[1:]
    sums = dest / "SHA256SUMS"
    sums.write_text(f"{digest}  {asset}\n", encoding="utf-8")
    return archive, sums


class DockerfileGhcrStaticTests(unittest.TestCase):
    def test_structure_is_lightweight_runtime_only_two_stage(self):
        text = DOCKERFILE_GHCR.read_text(encoding="utf-8")
        stages = _stages(text)
        self.assertEqual(len(stages), 2, "Dockerfile.ghcr must have release-unpack and runtime stages")
        self.assertIn("AS release-unpack", stages[0])

        # Zero 22.6 GB ROCm SDK base image and zero C++/HIP/Rust compilation.
        for forbidden in ("rocm/dev-ubuntu-24.04", "cargo build", "cmake", "ninja", "git clone", "hipcc"):
            self.assertNotIn(forbidden, text, f"Unexpected build dependency in Dockerfile.ghcr: {forbidden}")

        # Version default matches VERSION file.
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertRegex(text, rf"(?m)^ARG CRUCIBLE_VERSION=v{re.escape(version)}$")

    def test_amd_rocm_apt_keyring_is_https_and_sha256_pinned(self):
        text = DOCKERFILE_GHCR.read_text(encoding="utf-8")
        runtime = _stages(text)[-1]
        self.assertIn("ARG AMD_ROCM_GPG_URL=https://stable.repo.amd.com/rocm/gpg/packages.gpg", text)
        self.assertRegex(text, r"(?m)^ARG AMD_ROCM_GPG_SHA256=[0-9a-f]{64}$")
        self.assertIn("sha256sum -c -", runtime)
        self.assertIn("URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/", runtime)
        self.assertIn("Signed-By: /etc/apt/keyrings/amdrocm.asc", runtime)
        self.assertIn("ARG ROCM_RUNTIME_PKG=amdrocm-runtime10.2", text)
        self.assertIn("apt-get purge -y --auto-remove curl", runtime)
        self.assertIn("/etc/ld.so.conf.d/rocm.conf", runtime)
        self.assertIn("ldconfig", runtime)

    def test_runtime_stage_preserves_env_labels_ldd_and_entrypoint(self):
        text = DOCKERFILE_GHCR.read_text(encoding="utf-8")
        runtime = _stages(text)[-1]
        self.assertNotIn("python3", runtime)
        self.assertNotRegex(runtime, r"(?m)^USER\s+")
        for token in (
            "ARG CRUCIBLE_VERSION",
            "ARG CRUCIBLE_COMMIT",
            "ENV ROCM_PATH=/opt/rocm",
            "ENV CRUCIBLE_NO_UPDATE_CHECK=1",
            "ENV CRUCIBLE_PLE_HOST=1",
            "ENV CRUCIBLE_CONTAINER_OPEN_BIND=1",
            "EXPOSE 8790",
            'ENTRYPOINT ["/opt/crucible/bin/crucible", "serve"]',
            'org.opencontainers.image.title="crucible"',
            'org.opencontainers.image.version="${CRUCIBLE_VERSION}"',
            'org.opencontainers.image.source="https://github.com/jaedync/crucible-strix-halo"',
            'org.opencontainers.image.licenses="Apache-2.0"',
            'org.opencontainers.image.description=',
            'org.opencontainers.image.revision="${CRUCIBLE_COMMIT}"',
            "! ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/*.so | grep 'not found'",
        ):
            self.assertIn(token, runtime, f"Missing required runtime directive: {token}")


class DockerfileGhcrVerifierTests(unittest.TestCase):
    def setUp(self):
        self.script = _extract_unpack_verifier(DOCKERFILE_GHCR.read_text(encoding="utf-8"))

    def _run_verifier(self, rel_dir: Path, out_dir: Path, *, version: str = "v0.44.32", commit: str = "a" * 40):
        env = {
            **os.environ,
            "CRUCIBLE_VERSION": version,
            "CRUCIBLE_COMMIT": commit,
            "RELEASE_DIR": str(rel_dir),
            "OUT_DIR": str(out_dir),
        }
        return subprocess.run(
            [sys.executable, "-I", "-"],
            input=self.script,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_valid_release_archive_verifies_and_extracts_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp) / "rel"
            out = Path(tmp) / "out"
            rel.mkdir()
            _make_release_bundle(rel, tag="v0.44.32", commit="a" * 40)
            proc = self._run_verifier(rel, out, version="v0.44.32", commit="a" * 40)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual((out / "VERSION").read_text(encoding="utf-8"), "0.44.32\n")
            self.assertEqual((out / "bin/crucible").stat().st_mode & 0o777, 0o755)
            for family in bundle.FAMILIES:
                plugin = out / "lib/crucible" / f"libcrucible_{family}.so"
                self.assertTrue(plugin.is_file(), f"missing {plugin}")
                self.assertEqual(plugin.stat().st_mode & 0o777, 0o755)

    def test_rejects_bad_checksum_dirty_build_wrong_commit_and_tampered_archive(self):
        cases = [
            ("corrupt SHA256SUMS", {"corrupt_sums": True}, "v0.44.32", "a" * 40),
            ("dirty build_info", {"dirty": "1"}, "v0.44.32", "a" * 40),
            ("commit mismatch", {"commit": "a" * 40}, "v0.44.32", "b" * 40),
            ("tampered binary", {"tamper_member": "crucible"}, "v0.44.32", "a" * 40),
            ("unexpected extra member", {"extra_member": ("evil.so", b"x")}, "v0.44.32", "a" * 40),
            ("symlink member", {"symlink_member": "escape"}, "v0.44.32", "a" * 40),
            ("invalid version format", {}, "v0.44.32;id", "a" * 40),
        ]
        for label, kwargs, ver, commit in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                out = Path(tmp) / "out"
                rel.mkdir()
                _make_release_bundle(rel, **kwargs)
                proc = self._run_verifier(rel, out, version=ver, commit=commit)
                self.assertNotEqual(proc.returncode, 0, f"Verifier unexpectedly accepted: {label}")


class GhcrWorkflowTests(unittest.TestCase):
    def test_triggers_permissions_pinning_and_timeouts(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        self.assertRegex(wf, r"(?m)^  release:\n    types: \[published\]$")
        self.assertIn("workflow_dispatch:", wf)
        self.assertIn("update_latest:", wf)
        self.assertIn("default: false", wf)

        # Minimal permissions: read at workflow level, read + packages:write on publish job only.
        self.assertNotIn("write-all", wf)
        self.assertNotIn("contents: write", wf)
        self.assertNotIn("id-token: write", wf)
        self.assertRegex(wf, r"(?m)^permissions:\n  contents: read$")
        self.assertRegex(wf, r"(?m)^    permissions:\n      contents: read\n      packages: write$")

        # All third-party actions pinned to 40-char commit SHAs.
        refs = re.findall(r"uses:\s+(\S+)", wf)
        self.assertGreaterEqual(len(refs), 2)
        for ref in refs:
            self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$", f"Unpinned action: {ref}")

        timeouts = [int(m) for m in re.findall(r"timeout-minutes:\s+(\d+)", wf)]
        self.assertTrue(timeouts)
        for timeout in timeouts:
            self.assertLessEqual(timeout, 15)

    def test_no_expression_injection_in_run_blocks(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        lines = wf.splitlines()
        i = 0
        run_blocks = 0
        while i < len(lines):
            line = lines[i]
            m = re.match(r"^(\s*)run:\s*(.*)$", line)
            if m:
                run_blocks += 1
                indent = len(m.group(1))
                inline = m.group(2).strip()
                if inline and inline not in ("|", "|-", ">", ">-"):
                    self.assertNotIn("${{", inline, f"Inline expression in run: at line {i + 1}")
                else:
                    i += 1
                    while i < len(lines):
                        body_line = lines[i]
                        if body_line.strip() and (len(body_line) - len(body_line.lstrip(" "))) <= indent:
                            i -= 1
                            break
                        self.assertNotIn(
                            "${{",
                            body_line,
                            f"GitHub Actions expression in run block at line {i + 1}: {body_line}",
                        )
                        i += 1
            i += 1
        self.assertGreaterEqual(run_blocks, 5)

    def test_verifies_bundle_smokes_before_push_and_guards_prereleases(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        for token in (
            "sha256sum -c SHA256SUMS",
            "bundle.verify(archive, tag, commit)",
            'build_info.get("dirty") != "0"',
            "Dockerfile.ghcr",
            "setup --help",
            "libamdhip64",
            "--password-stdin",
            "docker logout ghcr.io",
            "isPrerelease",
            "Refusing to update latest for prerelease",
        ):
            self.assertIn(token, wf, f"Missing safeguard in ghcr.yml: {token}")

        # Smoke test must precede docker login and docker push.
        smoke_pos = wf.index("Smoke test built runtime image")
        login_pos = wf.index("docker login ghcr.io")
        push_pos = wf.index("docker push")
        self.assertLess(smoke_pos, login_pos)
        self.assertLess(login_pos, push_pos)


class DockerDocsGhcrTests(unittest.TestCase):
    def test_docs_docker_md_has_synchronized_ghcr_section(self):
        doc = DOCKER_DOC.read_text(encoding="utf-8")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        expected_ref = f"ghcr.io/jaedync/crucible-strix-halo:v{version}"

        self.assertIn("## Prebuilt image from GHCR", doc)
        self.assertLess(doc.index("## Prebuilt image from GHCR"), doc.index("## Tested setup"))

        ghcr_tags = set(re.findall(r"ghcr\.io/jaedync/crucible-strix-halo:v\d+\.\d+\.\d+", doc))
        self.assertEqual(ghcr_tags, {expected_ref})

        section = doc[doc.index("## Prebuilt image from GHCR") : doc.index("## Tested setup")]
        for token in (
            "podman pull",
            "podman run",
            "docker run",
            "--device /dev/kfd --device /dev/dri",
            "--group-add keep-groups",
            "--ipc=host",
            ":/models:ro",
            "Dockerfile.ghcr",
            "amdrocm-runtime10.2",
            'USER',
        ):
            self.assertIn(token, section, f"Missing {token!r} in GHCR docs section")

        self.assertNotIn("\u2014", section, "No em dashes in ASD-STE100 docs")
        self.assertNotIn("\u2013", section, "No en dashes in ASD-STE100 docs")


if __name__ == "__main__":
    unittest.main()
