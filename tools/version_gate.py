#!/usr/bin/env python3
"""Release gate: the version of the exported tree and of a running server must equal the release tag.

Usage:
    python3 version_gate.py v0.34.0 --tree PUBLIC_TREE [--assets ASSETS_DIR] [--url http://127.0.0.1:8790 [--api-key-file FILE]]

--tree    an exported tree (or a public checkout): VERSION and the ENGINE_BUILD_VERSION line of engine/cli/version.h.
--assets  a release assets folder (or .needs file): verifies the .needs tag, commit == public tag commit, and SHA256SUMS.
--url     a running server of the release build: GET /v1/models must report crucible_version, and data[0].crucible_version,
          equal to the tag. The key file is read only to send it as a Bearer header; its text is never printed.

Prints one line: `VERSION GATE PASS <tag>` (exit 0), or `VERSION GATE FAIL <tag>` and one line for each difference (exit 1).
A usage error exits 2. The tool changes no file and sends one GET request, only to the URL that you give.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

TAG_RE = re.compile(r"v(0\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))")
HEADER_RE = re.compile(r'#define ENGINE_BUILD_VERSION "([^"]*)"')
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ENGINE_ARCH = "gfx1151"
ENGINE_ROCM = "10.2"
MAX_UNPACKED_BYTES = 4 << 30


class GateError(Exception):
    pass


def plain_version(tag: str) -> str:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise GateError(f"'{tag}' is not a release tag. Use v0.<train>.<fix>, for example v0.34.0.")
    return match.group(1)


def check_tree(tag: str, tree: Path) -> list[str]:
    want = plain_version(tag)
    problems: list[str] = []
    version = tree / "VERSION"
    try:
        have = version.read_text().strip()
    except OSError:
        return [f"VERSION: cannot read {version}"]
    if have != want:
        problems.append(f"VERSION says {have}, the tag {tag} needs {want}")
    header = tree / "engine/cli/version.h"
    if (tree / "engine").is_dir() or header.exists():
        if not header.is_file():
            problems.append("engine/cli/version.h is missing")
        else:
            found = HEADER_RE.search(header.read_text())
            if not found:
                problems.append("engine/cli/version.h has no ENGINE_BUILD_VERSION line")
            elif found.group(1) != want:
                problems.append(f"engine/cli/version.h says {found.group(1)}, the tag {tag} needs {want}")
    return problems


def _unpacked_gzip_sha256(path: Path) -> tuple[str | None, str | None]:
    h = hashlib.sha256()
    total = 0
    try:
        with gzip.open(path, "rb") as gz:
            for chunk in iter(lambda: gz.read(1 << 20), b""):
                total += len(chunk)
                if total > MAX_UNPACKED_BYTES:
                    return None, f"{path.name}: unpacked size exceeds {MAX_UNPACKED_BYTES} bytes"
                h.update(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        return None, f"{path.name}: gzip decompress failed ({exc})"
    return h.hexdigest(), None


SHA_KEYS = (
    "binary_sha256",
    "qwen4_binary_sha256",
    "server_binary_sha256",
    "flashnext_plugin_sha256",
    "qwen4_plugin_sha256",
    "glm5next_plugin_sha256",
    "inkling2_plugin_sha256",
)


def _manifest_assets_for(tag: str, series: str) -> dict[str, str]:
    stem = f"crucible-engine-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64"
    return {
        "binary_sha256": f"{stem}.gz",
        "qwen4_binary_sha256": f"crucible-qwen4-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64.gz",
        "server_binary_sha256": f"crucible-{tag}-linux-x86_64.gz",
        "flashnext_plugin_sha256": f"libcrucible_flashnext-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64.so.gz",
        "qwen4_plugin_sha256": f"libcrucible_qwen4-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64.so.gz",
        "glm5next_plugin_sha256": f"libcrucible_glm5next-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64.so.gz",
        "inkling2_plugin_sha256": f"libcrucible_inkling2-{tag}-{ENGINE_ARCH}-rocm{series}-linux-x86_64.so.gz",
    }


def _parse_needs(path: Path) -> tuple[bytes | None, dict[str, str], str | None]:
    if path.is_symlink():
        return None, {}, f"manifest: must not be a symlink: {path}"
    try:
        raw = path.read_bytes()
    except OSError:
        return None, {}, f"manifest: cannot read {path}"
    fields: dict[str, str] = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] not in fields:
            fields[parts[0]] = parts[1]
    return raw, fields, None


def _check_needs_fields(needs_name: str, fields: dict[str, str], tag: str, series: str,
                        tag_commit: str | None) -> list[str]:
    problems: list[str] = []
    man_tag = fields.get("tag", "")
    if man_tag != tag:
        problems.append(f"{needs_name} tag says {man_tag!r}, expected {tag!r}")
    man_rocm = fields.get("rocm", "")
    if man_rocm and man_rocm != series:
        problems.append(f"{needs_name} rocm says {man_rocm!r}, expected {series!r}")
    man_commit = fields.get("commit", "")
    if not SHA40_RE.fullmatch(man_commit):
        problems.append(f"{needs_name} commit is not a 40-hex SHA: {man_commit!r}")
    elif tag_commit is not None and man_commit != tag_commit:
        problems.append(
            f"{needs_name} commit {man_commit} differs from public tag {tag} commit {tag_commit} "
            "(install.sh refuses a mismatch)"
        )
    for sha_key in SHA_KEYS:
        if sha_key in fields and not re.fullmatch(r"[0-9a-f]{64}", fields[sha_key]):
            problems.append(f"{needs_name} {sha_key} is not a 64-hex SHA-256: {fields[sha_key]!r}")
    return problems


def check_manifest(tag: str, tree: Path, assets: Path) -> list[str]:
    """Verify the release .needs manifest (and any compat-series .needs manifests) against refs/tags/<tag>^{commit}."""
    plain_version(tag)
    stem = f"crucible-engine-{tag}-{ENGINE_ARCH}-rocm{ENGINE_ROCM}-linux-x86_64"
    expected_needs_name = f"{stem}.needs"
    needs = assets / expected_needs_name if assets.is_dir() else assets
    if needs.is_symlink():
        return [f"manifest: must not be a symlink: {needs}"]
    if needs.name != expected_needs_name:
        return [f"manifest: file name {needs.name!r} does not match expected {expected_needs_name!r}"]
    raw, fields, read_err = _parse_needs(needs)
    if read_err is not None or raw is None:
        return [read_err or f"manifest: cannot read {needs}"]
    problems: list[str] = []
    tag_commit: str | None = None
    if SHA40_RE.fullmatch(fields.get("commit", "")):
        proc = subprocess.run(
            ["git", "-C", str(tree), "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0 or not SHA40_RE.fullmatch(proc.stdout.strip()):
            problems.append(f"public tree {tree} has no tag {tag} (tag the public release commit before uploading)")
        else:
            tag_commit = proc.stdout.strip()
    problems += _check_needs_fields(needs.name, fields, tag, ENGINE_ROCM, tag_commit)

    # All manifests validated for this release directory: series -> (needs_name, fields, manifest_assets)
    manifests: dict[str, tuple[str, dict[str, str], dict[str, str]]] = {
        ENGINE_ROCM: (needs.name, fields, _manifest_assets_for(tag, ENGINE_ROCM)),
    }
    sums = needs.parent / "SHA256SUMS"
    if sums.is_symlink():
        problems.append(f"SHA256SUMS must not be a symlink: {sums}")
    elif not sums.is_file():
        problems.append(f"SHA256SUMS is missing in {needs.parent}")
    else:
        want_sha = hashlib.sha256(raw).hexdigest()
        seen_names: dict[str, str] = {}
        verified_paths: dict[str, Path] = {}
        parent_real = needs.parent.resolve()
        for lineno, raw_line in enumerate(sums.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not raw_line.strip():
                continue
            m = re.fullmatch(r"([0-9a-f]{64}) [ *]([A-Za-z0-9._+-]+)", raw_line)
            if not m:
                problems.append(f"SHA256SUMS line {lineno} is malformed or has an unsafe asset name: {raw_line!r}")
                continue
            digest, raw_name = m.group(1), m.group(2)
            if raw_name in (".", "..") or raw_name.startswith("-"):
                problems.append(f"SHA256SUMS line {lineno} has unsafe asset name {raw_name!r}")
                continue
            if raw_name in seen_names:
                problems.append(f"SHA256SUMS lists duplicate entry for {raw_name}")
                continue
            seen_names[raw_name] = digest
            asset_path = needs.parent / raw_name
            if asset_path.is_symlink() or not asset_path.is_file():
                problems.append(f"SHA256SUMS lists missing or non-regular asset {raw_name}")
                continue
            if asset_path.resolve().parent != parent_real:
                problems.append(f"SHA256SUMS asset {raw_name} resolves outside {needs.parent}")
                continue
            with asset_path.open("rb") as fh:
                actual = hashlib.file_digest(fh, "sha256").hexdigest()
            if actual != digest:
                problems.append(f"SHA256SUMS does not match {raw_name} ({digest!r} != {actual})")
                continue
            verified_paths[raw_name] = asset_path

        # Discover and validate any compat-series .needs manifests (e.g. rocm7.2 alongside primary rocm10.2).
        compat_re = re.compile(
            rf"^crucible-engine-{re.escape(tag)}-{ENGINE_ARCH}-rocm(\d+\.\d+(?:\.\d+)?)-linux-x86_64\.needs$"
        )
        primary_shas = {k: fields[k] for k in SHA_KEYS if k in fields}
        for raw_name, asset_path in sorted(verified_paths.items()):
            if raw_name == needs.name:
                continue
            cm = compat_re.fullmatch(raw_name)
            if not cm:
                continue
            c_series = cm.group(1)
            _, c_fields, c_err = _parse_needs(asset_path)
            if c_err is not None:
                problems.append(c_err)
                continue
            if not c_fields.get("rocm"):
                problems.append(f"{raw_name} omits rocm series")
            problems += _check_needs_fields(raw_name, c_fields, tag, c_series, tag_commit)
            c_shas = {k: c_fields[k] for k in SHA_KEYS if k in c_fields}
            if c_shas != primary_shas:
                problems.append(f"{raw_name} binary SHA-256 declarations differ from primary {needs.name}")
            manifests[c_series] = (raw_name, c_fields, _manifest_assets_for(tag, c_series))

        # Map every manifested .gz asset to the manifest(s) that declare it.
        manifest_names = {m_name for m_name, _, _ in manifests.values()}
        asset_to_owner: dict[str, tuple[str, dict[str, str], str]] = {}
        for _, (m_name, m_fields, m_assets) in manifests.items():
            for man_key, asset_name in m_assets.items():
                asset_to_owner.setdefault(asset_name, (m_name, m_fields, man_key))

        for raw_name, asset_path in verified_paths.items():
            if raw_name in manifest_names:
                continue
            owner = asset_to_owner.get(raw_name)
            if owner is None:
                problems.append(f"SHA256SUMS lists unmanifested asset {raw_name}")
                continue
            m_name, m_fields, man_key = owner
            if man_key not in m_fields:
                problems.append(f"SHA256SUMS lists {raw_name} but {m_name} omits {man_key}")
            elif re.fullmatch(r"[0-9a-f]{64}", m_fields[man_key]):
                unpacked_sha, unpack_err = _unpacked_gzip_sha256(asset_path)
                if unpack_err is not None:
                    problems.append(unpack_err)
                elif unpacked_sha != m_fields[man_key]:
                    problems.append(
                        f"{raw_name}: unpacked SHA-256 mismatch against {man_key} "
                        f"({m_fields[man_key]!r} != {unpacked_sha!r})"
                    )

        recorded = seen_names.get(needs.name)
        if recorded != want_sha:
            problems.append(f"SHA256SUMS does not match {needs.name} ({recorded!r} != {want_sha})")
        for _, (m_name, m_fields, m_assets) in manifests.items():
            for man_key, expected_asset in m_assets.items():
                if man_key in m_fields and expected_asset not in seen_names:
                    problems.append(f"{m_name} declares {man_key} but SHA256SUMS omits {expected_asset}")
    return problems


class _NoProxyNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


def check_served(tag: str, url: str, *, key_file: Path | None = None, timeout: float = 15) -> list[str]:
    want = plain_version(tag)
    request = urllib.request.Request(url.rstrip("/") + "/v1/models")
    if key_file is not None:
        request.add_header("Authorization", "Bearer " + key_file.read_text().strip())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoProxyNoRedirect)
    host = re.sub(r"^https?://", "", url).rstrip("/")
    try:
        with opener.open(request, timeout=timeout) as reply:
            body = json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return [f"{host}/v1/models answered HTTP {error.code}"]
    except (OSError, ValueError) as error:
        return [f"{host}/v1/models gave no answer ({type(error).__name__})"]
    problems: list[str] = []
    top = body.get("crucible_version") if isinstance(body, dict) else None
    if top != want:
        problems.append(f"/v1/models crucible_version is {top!r}, the tag {tag} needs {want!r}")
    data = body.get("data") if isinstance(body, dict) else None
    first = data[0].get("crucible_version") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    if first != want:
        problems.append(f"/v1/models data[0].crucible_version is {first!r}, the tag {tag} needs {want!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", help="the release tag, for example v0.34.0")
    parser.add_argument("--tree", type=Path, help="an exported tree or a public checkout")
    parser.add_argument("--assets", type=Path, help="release assets folder or .needs manifest to check against the tag")
    parser.add_argument("--url", help="base URL of a running server of the release build")
    parser.add_argument("--api-key-file", type=Path, help="key file for a server that needs a key")
    args = parser.parse_args(argv)
    if args.tree is None and args.url is None:
        parser.error("give --tree, --url, or both")
    if args.assets is not None and args.tree is None:
        parser.error("--assets requires --tree")
    problems: list[str] = []
    try:
        if args.tree is not None:
            problems += check_tree(args.tag, args.tree)
        if args.assets is not None:
            problems += check_manifest(args.tag, args.tree, args.assets)
        if args.url is not None:
            problems += check_served(args.tag, args.url, key_file=args.api_key_file)
    except (GateError, OSError) as error:
        print(f"version_gate.py: {error}", file=sys.stderr)
        return 2
    if problems:
        print(f"VERSION GATE FAIL {args.tag}")
        for line in problems:
            print("  " + line)
        return 1
    print(f"VERSION GATE PASS {args.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
