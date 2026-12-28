#!/usr/bin/env python3
"""Release gate: the version of the exported tree and of a running server must equal the release tag.

Usage:
    python3 version_gate.py v0.34.0 --tree PUBLIC_TREE [--assets ASSETS_DIR] [--url http://127.0.0.1:8790 [--api-key-file FILE]]

--tree    an exported tree (or a public checkout): VERSION and the ENGINE_BUILD_VERSION line of engine/cli/version.h.
--assets  the two release files: check the archive, the member hashes and the public tag commit.
--url     a running server of the release build: GET /v1/models must report crucible_version, and data[0].crucible_version,
          equal to the tag. The key file is read only to send it as a Bearer header; its text is never printed.

Prints one line: `VERSION GATE PASS <tag>` (exit 0), or `VERSION GATE FAIL <tag>` and one line for each difference (exit 1).
A usage error exits 2. The tool changes no file and sends one GET request, only to the URL that you give.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import ipaddress
import json
import os
import re
import stat
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crucible_cli import bundle  # noqa: E402

TAG_RE = re.compile(r"v(0\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))")
HEADER_RE = re.compile(r'#define ENGINE_BUILD_VERSION "([^"]*)"')
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
MAX_SUMS_BYTES = 1024
MAX_KEY_BYTES = 16384
MAX_RESPONSE_BYTES = 1 << 20


class GateError(Exception):
    pass


def plain_version(tag: str) -> str:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise GateError(f"'{tag}' is not a release tag. Use v0.<train>.<fix>, for example v0.34.0.")
    return match.group(1)


def _read_regular_bounded(path: Path, max_bytes: int, label: str) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Expected a regular file, not a link: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"{label} is too large.")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"{label} is too large.")
    return data


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_served_url(url: str) -> tuple[str, str]:
    if not isinstance(url, str) or not url or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise GateError(f"Invalid --url: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise GateError("--url must not contain embedded credentials.")
    if "?" in url or "#" in url or parsed.query or parsed.fragment:
        raise GateError("--url must not contain a query string or fragment.")
    if not parsed.netloc or not parsed.hostname:
        raise GateError(f"Invalid --url host: {url!r}")
    if parsed.scheme == "https":
        pass
    elif parsed.scheme == "http" and _is_loopback_host(parsed.hostname):
        pass
    else:
        raise GateError("--url must use https:// (or http:// on loopback only).")
    base = url.rstrip("/")
    return base, parsed.netloc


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


def check_manifest(tag: str, tree: Path, assets: Path) -> list[str]:
    """Check exactly the files to upload, not a subset named by the checksum file."""
    plain_version(tag)
    archive = assets / bundle.asset_name(tag)
    sums = assets / "SHA256SUMS"
    try:
        if assets.is_symlink() or not assets.is_dir() or set(assets.iterdir()) != {archive, sums}:
            return [f"Expected exactly {archive.name} and SHA256SUMS in {assets}."]
        sums_data = _read_regular_bounded(sums, MAX_SUMS_BYTES, "SHA256SUMS")
        digest = bundle.sums_hash(sums_data, archive.name)
        arch_fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            st = os.fstat(arch_fd)
            if not stat.S_ISREG(st.st_mode):
                return [f"Expected a regular file, not a link: {archive}"]
            with os.fdopen(arch_fd, "rb", closefd=False) as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                    return [f"SHA256SUMS does not match {archive.name}."]
        finally:
            os.close(arch_fd)
        proc = subprocess.run(["git", "-C", str(tree), "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
                              capture_output=True, text=True, check=False)
        if proc.returncode or not SHA40_RE.fullmatch(proc.stdout.strip()):
            return [f"Public tree {tree} has no tag {tag}. Tag the release commit before uploading."]
        expected_commit = proc.stdout.strip()
        manifest = bundle.verify(archive, tag, expected_commit, published=True)
        build_info = manifest.get("build_info")
        flashnext_sha = manifest["members"]["libcrucible_flashnext.so"]["sha256"]
        if (not isinstance(build_info, dict) or build_info.get("dirty") != "0"
                or build_info.get("commit") != expected_commit
                or build_info.get("binary_sha256") != flashnext_sha):
            return ["Release manifest build_info must have dirty='0', matching commit, and matching binary_sha256."]
    except (OSError, ValueError) as exc:
        return [str(exc)]
    return []


class _NoProxyNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


def check_served(tag: str, url: str, *, key_file: Path | None = None, timeout: float = 15) -> list[str]:
    want = plain_version(tag)
    base, host = _validate_served_url(url)
    request = urllib.request.Request(base + "/v1/models")
    if key_file is not None:
        try:
            token = _read_regular_bounded(key_file, MAX_KEY_BYTES, "API key file").decode("utf-8").strip()
        except (OSError, ValueError) as exc:
            raise GateError(f"Cannot read --api-key-file: {exc}") from exc
        if not token or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
            raise GateError("--api-key-file contains an empty or invalid token.")
        request.add_header("Authorization", "Bearer " + token)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoProxyNoRedirect)
    try:
        with opener.open(request, timeout=timeout) as reply:
            raw = reply.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                return [f"{host}/v1/models response exceeded {MAX_RESPONSE_BYTES} bytes"]
            body = json.loads(raw.decode("utf-8"))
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
    parser.add_argument("--assets", type=Path, help="release assets folder to check against the tag")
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
