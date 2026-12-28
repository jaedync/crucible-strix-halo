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
import textwrap
import types
import unittest
from pathlib import Path

from bundle_fakes import (
    FAMILIES, FIVE_FAMILIES, FIVE_PLUGINS, PLUGINS, SEVEN_FAMILIES, SEVEN_PLUGINS, SIX_FAMILIES, SIX_PLUGINS,
)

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


def _load_workflow_policy_module(workflow: str) -> types.ModuleType:
    """Extract and load the release-policy Python block from .github/workflows/ghcr.yml."""
    match = re.search(r"python3 -I - <<'PY'\n(.*?)\n\s+PY\n", workflow, flags=re.S)
    if not match:
        raise AssertionError("Could not locate Python policy block in .github/workflows/ghcr.yml")
    source = textwrap.dedent(match.group(1))
    mod = types.ModuleType("ghcr_workflow_policy")
    exec(compile(source, str(WORKFLOW_GHCR), "exec"), mod.__dict__)
    return mod


def _make_release_bundle(
    dest: Path,
    *,
    tag: str = "v0.44.32",
    plugins: tuple[str, ...] = FIVE_PLUGINS,
    commit: str = "a" * 40,
    dirty: str = "0",
    build_info_commit: str | None = None,
    build_info_binary_sha256: str | None = None,
    schema_version: object = 2,
    glibc_floor: object = "2.34",
    glibcxx_floor: object = "3.4.30",
    needs_extra: object = None,
    rocm_needs: object = None,
    raw_manifest_bytes: bytes | None = None,
    tamper_member: str | None = None,
    extra_member: tuple[str, bytes] | None = None,
    symlink_member: str | None = None,
    hardlink_member: str | None = None,
    corrupt_sums: bool = False,
    oversized_sums: bool = False,
    trailing_garbage: bytes = b"",
    corrupt_padding: bool = False,
) -> tuple[Path, Path]:
    """Create a synthetic release archive and SHA256SUMS matching tools/release_engine.py."""
    asset = bundle.asset_name(tag)
    archive = dest / asset
    payloads = {name: f"synthetic-{name}-{tag}\n".encode() for name in ("crucible", *plugins)}
    members = {
        name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in payloads.items()
    }
    manifest = {
        "schema_version": schema_version,
        "tag": tag,
        "commit": commit,
        "arch": bundle.ARCH,
        "rocm_series": bundle.ROCM_SERIES,
        "glibc_floor": glibc_floor,
        "glibcxx_floor": glibcxx_floor,
        "needs_extra": [] if needs_extra is None else needs_extra,
        "rocm_needs": [] if rocm_needs is None else rocm_needs,
        "build_info": {
            "commit": commit if build_info_commit is None else build_info_commit,
            "dirty": dirty,
            "binary_sha256": (
                members["libcrucible_flashnext.so"]["sha256"]
                if build_info_binary_sha256 is None
                else build_info_binary_sha256
            ),
        },
        "members": members,
    }
    if tamper_member is not None:
        payloads[tamper_member] = b"tampered-binary-content\n"

    manifest_bytes = (
        raw_manifest_bytes
        if raw_manifest_bytes is not None
        else (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    )
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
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
        if hardlink_member is not None:
            info = tarfile.TarInfo(hardlink_member)
            info.type = tarfile.LNKTYPE
            info.linkname = "crucible"
            tar.addfile(info)
        minfo = tarfile.TarInfo("manifest.json")
        minfo.size = len(manifest_bytes)
        tar.addfile(minfo, io.BytesIO(manifest_bytes))

    tar_bytes = bytearray(tar_buf.getvalue())
    if corrupt_padding:
        # First member starts at offset 512 and its payload is < 512 bytes; flip the final padding byte.
        tar_bytes[1023] = 0xFF
    if trailing_garbage:
        tar_bytes.extend(trailing_garbage)

    with archive.open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=9
    ) as gz:
        gz.write(bytes(tar_bytes))

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if corrupt_sums:
        digest = ("0" if digest[0] != "0" else "1") + digest[1:]
    sums = dest / "SHA256SUMS"
    if oversized_sums:
        sums.write_text((f"{digest}  {asset}\n") * 20, encoding="utf-8")
    else:
        sums.write_text(f"{digest}  {asset}\n", encoding="utf-8")
    return archive, sums


class DockerfileGhcrStaticTests(unittest.TestCase):
    def test_structure_is_lightweight_runtime_only_two_stage(self):
        text = DOCKERFILE_GHCR.read_text(encoding="utf-8")
        stages = _stages(text)
        self.assertEqual(len(stages), 2, "Dockerfile.ghcr must have release-unpack and runtime stages")
        self.assertIn("AS release-unpack", stages[0])
        self.assertIn("python3 -I -", stages[0])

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
        self.assertIn("curl --proto '=https' --tlsv1.2 -fsSL", runtime)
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

    def test_valid_release_archive_verifies_with_commit_and_empty_commit(self):
        cases = (("v0.44.32", FIVE_PLUGINS, ""), ("v0.45.1", FIVE_PLUGINS, "a" * 40),
                 ("v0.46.0", SIX_PLUGINS, ""), ("v0.54.0", SIX_PLUGINS, "a" * 40),
                 *((tag, SEVEN_PLUGINS, "a" * 40) for tag in bundle.SEVEN_PLUGIN_TAGS),
                 ("v0.56.0", SEVEN_PLUGINS, ""), ("v0.58.3", PLUGINS, ""), ("v0.58.3", PLUGINS, "a" * 40))
        for tag, plugins, commit in cases:
            with self.subTest(tag=tag, commit=commit), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                out = Path(tmp) / "out"
                rel.mkdir()
                _make_release_bundle(rel, tag=tag, plugins=plugins)
                proc = self._run_verifier(rel, out, version=tag, commit=commit)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual((out / "VERSION").read_text(encoding="utf-8"), tag[1:] + "\n")
                self.assertEqual((out / "VERSION").stat().st_mode & 0o777, 0o644)
                self.assertEqual((out / "bin/crucible").stat().st_mode & 0o777, 0o755)
                lib = out / "lib/crucible"
                self.assertEqual({p.name for p in lib.iterdir()}, set(plugins))
                for name in plugins:
                    self.assertEqual((lib / name).stat().st_mode & 0o777, 0o755)

    def test_new_release_requires_an_intact_nemochonk_plugin(self):
        tag = "v0.46.0"
        for plugins, tamper in ((FIVE_PLUGINS, None), (SIX_PLUGINS, "libcrucible_nemochonk.so")):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                rel.mkdir()
                _make_release_bundle(rel, tag=tag, plugins=plugins, tamper_member=tamper)
                proc = self._run_verifier(rel, Path(tmp) / "out", version=tag)
                self.assertNotEqual(proc.returncode, 0)
                if tamper:
                    self.assertIn("member hash/size mismatch for libcrucible_nemochonk.so", proc.stderr)

    def test_new_release_requires_an_intact_muse_glimmer_plugin(self):
        tag = "v0.56.0"
        for plugins, tamper in ((SIX_PLUGINS, None), (SEVEN_PLUGINS, "libcrucible_muse_glimmer.so")):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                rel.mkdir()
                _make_release_bundle(rel, tag=tag, plugins=plugins, tamper_member=tamper)
                proc = self._run_verifier(rel, Path(tmp) / "out", version=tag)
                self.assertNotEqual(proc.returncode, 0)
                if tamper:
                    self.assertIn("member hash/size mismatch for libcrucible_muse_glimmer.so", proc.stderr)

    def test_hy4flash_is_required_only_after_the_last_seven_plugin_release(self):
        for tag, plugins, tamper in (("v0.58.2", PLUGINS, None), ("v0.58.3", SEVEN_PLUGINS, None),
                                     ("v0.58.3", PLUGINS, "libcrucible_hy4flash.so")):
            with self.subTest(tag=tag, tamper=tamper), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                rel.mkdir()
                _make_release_bundle(rel, tag=tag, plugins=plugins, tamper_member=tamper)
                proc = self._run_verifier(rel, Path(tmp) / "out", version=tag)
                self.assertNotEqual(proc.returncode, 0)
                if tamper:
                    self.assertIn("member hash/size mismatch for libcrucible_hy4flash.so", proc.stderr)

    def test_rejects_invalid_and_tampered_inputs_with_specific_errors(self):
        dup_manifest = b'{"schema_version": 2, "schema_version": 2}'
        cases = [
            ("corrupt SHA256SUMS", {"corrupt_sums": True}, "v0.44.32", "a" * 40, "SHA256SUMS mismatch"),
            ("oversized SHA256SUMS", {"oversized_sums": True}, "v0.44.32", "a" * 40, "too large"),
            ("dirty build_info", {"dirty": "1"}, "v0.44.32", "a" * 40, "dirty=0"),
            ("build_info commit mismatch", {"build_info_commit": "c" * 40}, "v0.44.32", "a" * 40, "dirty=0"),
            ("build_info binary_sha256 mismatch", {"build_info_binary_sha256": "0" * 64}, "v0.44.32", "a" * 40, "binary_sha256"),
            ("commit mismatch", {"commit": "a" * 40}, "v0.44.32", "b" * 40, "manifest commit"),
            ("whitespace CRUCIBLE_COMMIT", {}, "v0.44.32", "   ", "invalid CRUCIBLE_COMMIT"),
            ("tampered binary", {"tamper_member": "crucible"}, "v0.44.32", "a" * 40, "member hash/size mismatch"),
            ("unexpected extra member", {"extra_member": ("evil.so", b"x")}, "v0.44.32", "a" * 40, "unexpected archive member"),
            ("path traversal member", {"extra_member": ("../evil.so", b"x")}, "v0.44.32", "a" * 40, "unexpected archive member"),
            ("absolute path member", {"extra_member": ("/etc/evil", b"x")}, "v0.44.32", "a" * 40, "unexpected archive member"),
            ("symlink member", {"symlink_member": "escape"}, "v0.44.32", "a" * 40, "unexpected archive member"),
            ("hardlink member", {"hardlink_member": "escape"}, "v0.44.32", "a" * 40, "unexpected archive member"),
            ("duplicate JSON key", {"raw_manifest_bytes": dup_manifest}, "v0.44.32", "a" * 40, "duplicate key"),
            ("boolean schema_version", {"schema_version": True}, "v0.44.32", "a" * 40, "invalid manifest schema_version"),
            ("string schema_version", {"schema_version": "2"}, "v0.44.32", "a" * 40, "invalid manifest schema_version"),
            ("invalid glibc_floor", {"glibc_floor": "bad!"}, "v0.44.32", "a" * 40, "invalid glibc_floor"),
            ("invalid needs_extra", {"needs_extra": ["../../evil.so"]}, "v0.44.32", "a" * 40, "invalid library list: needs_extra"),
            ("invalid rocm_needs", {"rocm_needs": ["../bad.so"]}, "v0.44.32", "a" * 40, "invalid library list: rocm_needs"),
            ("corrupt tar padding", {"corrupt_padding": True}, "v0.44.32", "a" * 40, "invalid tar padding"),
            ("trailing archive garbage", {"trailing_garbage": b"JUNK" * 128}, "v0.44.32", "a" * 40, "invalid end of release archive"),
            ("invalid version format", {}, "v0.44.32;id", "a" * 40, "invalid CRUCIBLE_VERSION"),
        ]
        for label, kwargs, ver, commit, want_err in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                out = Path(tmp) / "out"
                rel.mkdir()
                _make_release_bundle(rel, **kwargs)
                proc = self._run_verifier(rel, out, version=ver, commit=commit)
                self.assertNotEqual(proc.returncode, 0, f"Verifier unexpectedly accepted: {label}")
                self.assertIn(want_err, proc.stderr, f"{label}: expected {want_err!r} in stderr={proc.stderr!r}")


class GhcrWorkflowTests(unittest.TestCase):
    def test_triggers_permissions_pinning_concurrency_and_timeouts(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        self.assertRegex(wf, r"(?m)^  release:\n    types: \[published\]$")
        self.assertIn("workflow_dispatch:", wf)
        self.assertRegex(wf, r"(?ms)update_latest:.*?default:\s*false\b")

        # Serialized concurrency prevents cross-tag :latest races without canceling in-flight pushes.
        self.assertRegex(wf, r"(?m)^concurrency:\n  group: ghcr-publish\n  cancel-in-progress: false$")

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

    def test_checkout_disables_credentials_and_smoke_runs_disable_network(self):
        import yaml

        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        doc = yaml.safe_load(wf)
        checkouts = [
            step
            for job in doc["jobs"].values()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("actions/checkout@")
        ]
        self.assertEqual(len(checkouts), 1)
        self.assertIs(checkouts[0].get("with", {}).get("persist-credentials"), False)

        smoke_lines = [line.strip() for line in wf.splitlines() if "docker run " in line]
        self.assertEqual(len(smoke_lines), 5, f"Expected 5 docker run smoke commands, found {len(smoke_lines)}")
        for line in smoke_lines:
            self.assertIn("docker run --rm --network none ", line, f"Smoke docker run lacks --network none: {line}")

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

    def test_workflow_checks_the_plugins_for_the_requested_tag(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        block = re.search(r'python3 -I - "\$ctx" .*?<<\'PY\'\n(.*?)\n\s+PY\n', wf, re.S)
        self.assertIsNotNone(block)
        script = textwrap.dedent(block.group(1))
        cases = (("v0.45.1", FIVE_PLUGINS, FIVE_FAMILIES), ("v0.46.0", SIX_PLUGINS, SIX_FAMILIES),
                 ("v0.46.0", FIVE_PLUGINS, None), ("v0.56.0", SIX_PLUGINS, None),
                 *((tag, SEVEN_PLUGINS, SEVEN_FAMILIES) for tag in bundle.SEVEN_PLUGIN_TAGS),
                 ("v0.58.2", PLUGINS, None), ("v0.58.3", SEVEN_PLUGINS, None), ("v0.58.3", PLUGINS, FAMILIES))
        for tag, plugins, families in cases:
            with self.subTest(tag=tag, plugins=plugins), tempfile.TemporaryDirectory() as tmp:
                rel = Path(tmp) / "rel"
                rel.mkdir()
                archive, _ = _make_release_bundle(rel, tag=tag, plugins=plugins)
                output = Path(tmp) / "output"
                result = subprocess.run([sys.executable, "-I", "-", str(rel), tag, "a" * 40, archive.name],
                                        input=script, cwd=ROOT, env={**os.environ, "GITHUB_OUTPUT": str(output)},
                                        text=True, capture_output=True)
                if families is None:
                    self.assertNotEqual(result.returncode, 0)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("families=" + " ".join(families), output.read_text().splitlines())

    def test_verifies_bundle_before_sha256sum_smokes_nonroot_before_push(self):
        wf = WORKFLOW_GHCR.read_text(encoding="utf-8")
        for token in (
            "bundle.sums_hash(sums.read_bytes(), asset)",
            "bundle.verify(archive, tag, commit, published=True)",
            "FAMILIES: ${{ steps.assets.outputs.families }}",
            'for family in "${families[@]}"; do',
            'build_info.get("dirty") != "0"',
            'build_info.get("binary_sha256") != flashnext_sha',
            "sha256sum -c SHA256SUMS",
            "Dockerfile.ghcr",
            "--user 65534:65534",
            "setup --help",
            "setup --check",
            "ROCm runtime: system (state=current, version=10\\.2\\.",
            "libamdhip64",
            "--password-stdin",
            "docker logout ghcr.io",
            "isPrerelease",
            "Refusing to update latest for prerelease",
        ):
            self.assertIn(token, wf, f"Missing safeguard in ghcr.yml: {token}")

        # Python SHA256SUMS validation must run before sha256sum -c SHA256SUMS.
        self.assertLess(wf.index("bundle.sums_hash"), wf.index("sha256sum -c SHA256SUMS"))

        # Smoke test must precede docker login and docker push.
        smoke_pos = wf.index("Smoke test built runtime image")
        login_pos = wf.index("docker login ghcr.io")
        push_pos = wf.index("docker push")
        self.assertLess(smoke_pos, login_pos)
        self.assertLess(login_pos, push_pos)

        # No silent API error suppression on releases/latest.
        self.assertNotIn("2>/dev/null || true", wf)

    def test_workflow_policy_tag_validation_and_latest_decisions(self):
        mod = _load_workflow_policy_module(WORKFLOW_GHCR.read_text(encoding="utf-8"))

        # Strict tag validation rejects multiline injection, trailing newlines, and bad tags.
        self.assertEqual(mod.validate_tag("v0.44.33"), "v0.44.33")
        for bad in ("v0.44.33\n", "evil-flag\nv0.44.32\nfoo=bar", "--help", "v1.0.0", "v0.04.1", "0.44.33"):
            with self.subTest(bad_tag=bad):
                with self.assertRaises(ValueError):
                    mod.validate_tag(bad)
        self.assertNotIn("\n", mod.sanitize("bad\n::add-mask::secret\r"))

        # release: newest stable pushes :latest.
        self.assertTrue(mod.decide_push_latest("release", "v0.44.33", False, "v0.44.33", "v0.44.33", False))
        # release: prerelease never pushes :latest.
        self.assertFalse(mod.decide_push_latest("release", "v0.44.34", True, None, None, False))
        # release: older patch backfill never downgrades :latest even if GitHub /releases/latest returned it.
        self.assertFalse(mod.decide_push_latest("release", "v0.44.20", False, "v0.44.20", "v0.44.33", False))
        self.assertFalse(mod.decide_push_latest("release", "v0.44.20", False, "v0.44.33", "v0.44.33", False))

        # workflow_dispatch: default update_latest=False never touches :latest.
        self.assertFalse(mod.decide_push_latest("workflow_dispatch", "v0.44.33", False, "v0.44.33", "v0.44.33", False))
        self.assertFalse(mod.decide_push_latest("workflow_dispatch", "v0.44.20", False, "v0.44.33", "v0.44.33", False))
        # workflow_dispatch: update_latest=True succeeds ONLY for the newest non-prerelease release.
        self.assertTrue(mod.decide_push_latest("workflow_dispatch", "v0.44.33", False, "v0.44.33", "v0.44.33", True))
        # workflow_dispatch: update_latest=True refuses prereleases and older backfills.
        with self.assertRaisesRegex(ValueError, "prerelease"):
            mod.decide_push_latest("workflow_dispatch", "v0.44.34", True, None, None, True)
        with self.assertRaisesRegex(ValueError, "Refusing to update latest"):
            mod.decide_push_latest("workflow_dispatch", "v0.44.20", False, "v0.44.33", "v0.44.33", True)
        with self.assertRaisesRegex(ValueError, "Refusing to update latest"):
            mod.decide_push_latest("workflow_dispatch", "v0.44.20", False, "v0.44.20", "v0.44.33", True)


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
            "--shm-size=4g",
            "--cap-drop=ALL",
            "--security-opt no-new-privileges",
            '--user "$(id -u):$(id -g)"',
            ":/models:ro",
            "Dockerfile.ghcr",
            "amdrocm-runtime10.2",
            "USER",
        ):
            self.assertIn(token, section, f"Missing {token!r} in GHCR docs section")

        self.assertNotIn("\u2014", section, "No em dashes in ASD-STE100 docs")
        self.assertNotIn("\u2013", section, "No en dashes in ASD-STE100 docs")

    def test_docs_docker_md_hardens_all_run_commands_and_documents_default_host_allowlist(self):
        doc = DOCKER_DOC.read_text(encoding="utf-8")
        blocks = re.findall(r"```sh\n(.*?)```", doc, flags=re.S)
        run_blocks = [b for b in blocks if re.search(r"\b(?:docker|podman) run\b", b)]
        self.assertEqual(len(run_blocks), 5, f"Expected 5 container run blocks, found {len(run_blocks)}")

        docker_blocks = 0
        podman_blocks = 0
        for block in run_blocks:
            self.assertNotIn("--ipc=host", block, f"Container run block still uses --ipc=host:\n{block}")
            self.assertIn("--shm-size=4g", block, f"Missing --shm-size=4g:\n{block}")
            self.assertIn("--cap-drop=ALL", block, f"Missing --cap-drop=ALL:\n{block}")
            self.assertIn("--security-opt no-new-privileges", block, f"Missing no-new-privileges:\n{block}")
            self.assertIn("--security-opt seccomp=unconfined", block, f"Keep ROCm seccomp option:\n{block}")
            if "podman run" in block:
                podman_blocks += 1
                self.assertNotIn("--user", block, f"Rootless Podman block must omit --user:\n{block}")
            else:
                docker_blocks += 1
                self.assertIn('--user "$(id -u):$(id -g)"', block, f"Docker block missing --user:\n{block}")
        self.assertEqual(podman_blocks, 1)
        self.assertEqual(docker_blocks, 4)

        dns_start = doc.index("### DNS rebinding with no key")
        dns_section = doc[dns_start : doc.index("```sh", dns_start)]
        self.assertNotIn("The image has no Host list by default", dns_section)
        for token in ("localhost", "127.0.0.1", "[::1]", "403", "CRUCIBLE_ALLOWED_HOSTS", "--api-key-file"):
            self.assertIn(token, dns_section, f"Missing {token!r} in DNS rebinding docs")


if __name__ == "__main__":
    unittest.main()
