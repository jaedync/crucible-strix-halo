#!/usr/bin/env python3
"""Download one revision of a Hugging Face repo with resume and strict digest checks.

Usage: fetch_hf.py REPO REVISION DEST [JOBS]
Stdlib + curl only, so it runs on a bare host.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import errno
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

_REPO_SEG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
_REV_SEG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._+-]*$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_RATE_RE = re.compile(r"^[1-9][0-9]*[kKmMgG]?$")

MAX_TREE_BYTES = 32 << 20
DEFAULT_LIMIT_RATE = "60M"
MAX_JOBS = 32
_CHUNK_BYTES = 1 << 20


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target):
            raise ValueError(f"Refusing redirect with control characters: {target!r}")
        parsed = urllib.parse.urlsplit(target)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"Refusing redirect to non-HTTPS URL: {target}")
        return super().redirect_request(req, fp, code, msg, headers, target)


def _https_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_HttpsOnlyRedirectHandler())


def _has_control(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def validate_repo(repo: str) -> tuple[str, ...]:
    if not isinstance(repo, str) or not repo or _has_control(repo) or repo.startswith("-") or "\\" in repo:
        raise ValueError(f"Invalid Hugging Face repo: {repo!r}")
    if any(ch in repo for ch in ("?", "#", "%", " ", "\t")):
        raise ValueError(f"Invalid Hugging Face repo: {repo!r}")
    parts = repo.split("/")
    if len(parts) not in (1, 2) or any(not _REPO_SEG_RE.fullmatch(p) or p in (".", "..") for p in parts):
        raise ValueError(f"Invalid Hugging Face repo: {repo!r}")
    return tuple(parts)


def validate_rev(rev: str) -> tuple[str, ...]:
    if not isinstance(rev, str) or not rev or _has_control(rev) or rev.startswith("-") or "\\" in rev:
        raise ValueError(f"Invalid Hugging Face revision: {rev!r}")
    if any(ch in rev for ch in ("?", "#", "%", " ", "\t")):
        raise ValueError(f"Invalid Hugging Face revision: {rev!r}")
    parts = rev.split("/")
    if any(not _REV_SEG_RE.fullmatch(p) or p in (".", "..") for p in parts):
        raise ValueError(f"Invalid Hugging Face revision: {rev!r}")
    return tuple(parts)


def validate_rel_path(name: str) -> tuple[str, ...]:
    if not isinstance(name, str) or not name or _has_control(name) or "\\" in name:
        raise ValueError(f"Invalid remote file path: {name!r}")
    if name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Invalid remote file path: {name!r}")
    parts = name.split("/")
    if any(not seg or seg in (".", "..") for seg in parts):
        raise ValueError(f"Invalid remote file path: {name!r}")
    return tuple(parts)


def _expected_digest(entry: dict) -> tuple[str, str]:
    if not isinstance(entry, dict):
        raise ValueError("Invalid tree entry")
    size = entry.get("size")
    if type(size) is not int or size < 0:
        raise ValueError(f"Invalid file size for {entry.get('path')!r}")
    lfs = entry.get("lfs")
    if lfs is not None:
        if not isinstance(lfs, dict):
            raise ValueError(f"Malformed LFS metadata for {entry.get('path')!r}")
        oid = lfs.get("oid")
        if not isinstance(oid, str) or not _HEX64_RE.fullmatch(oid):
            raise ValueError(f"Missing or invalid 64-hex LFS sha256 for {entry.get('path')!r}")
        if "size" in lfs and (type(lfs["size"]) is not int or lfs["size"] != size):
            raise ValueError(f"Mismatched LFS size for {entry.get('path')!r}")
        return "sha256", oid
    git_oid = entry.get("oid")
    if not isinstance(git_oid, str) or not _HEX40_RE.fullmatch(git_oid):
        raise ValueError(f"Missing or invalid 40-hex Git blob SHA-1 for {entry.get('path')!r}")
    return "git_sha1", git_oid


def _open_regular_ro(path: str | os.PathLike, *, dir_fd: int | None = None) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _verify_fd_digest(fd: int, expected_size: int, kind: str, expected_hex: str) -> bool:
    if kind == "sha256":
        h = hashlib.sha256()
    elif kind == "git_sha1":
        h = hashlib.sha1()
        h.update(f"blob {expected_size}\0".encode("ascii"))
    else:
        raise ValueError(f"Unknown digest kind: {kind!r}")
    total = 0
    with os.fdopen(fd, "rb", closefd=False) as src:
        while True:
            chunk = src.read(_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > expected_size:
                return False
            h.update(chunk)
    return total == expected_size and h.hexdigest() == expected_hex


def sha256(path: str | os.PathLike) -> str:
    fd, _ = _open_regular_ro(path)
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            for chunk in iter(lambda: f.read(_CHUNK_BYTES), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _open_or_create_dir_fd(dest: str | os.PathLike, parent_parts: tuple[str, ...]) -> tuple[Path, int]:
    dest_path = Path(dest)
    if os.path.lexists(dest_path) and os.path.islink(dest_path):
        raise ValueError(f"Destination must not be a symlink: {dest_path}")
    if not os.path.lexists(dest_path):
        dest_path.mkdir(parents=True, exist_ok=True)
    cur_fd = os.open(dest_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    cur_path = dest_path
    try:
        for seg in parent_parts:
            with contextlib.suppress(FileExistsError):
                # Another worker or prior run may have created this segment; verify it below.
                os.mkdir(seg, 0o755, dir_fd=cur_fd)
            next_fd = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
            cur_path = cur_path / seg
        return cur_path, cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _create_private_temp(parent_path: Path, parent_fd: int) -> tuple[str, Path]:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    for _ in range(32):
        tmp_name = f".fetch_hf.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp_name, flags, 0o600, dir_fd=parent_fd)
        except FileExistsError:
            continue
        os.close(fd)
        return tmp_name, parent_path / tmp_name
    raise OSError("Could not create a private temporary file")


def _limit_rate() -> str:
    raw = os.environ.get("FETCH_HF_LIMIT_RATE", DEFAULT_LIMIT_RATE).strip()
    if not _RATE_RE.fullmatch(raw):
        raise ValueError(f"Invalid FETCH_HF_LIMIT_RATE: {raw!r}")
    return raw


def tree(repo: str, rev: str) -> list[dict]:
    repo_parts = validate_repo(repo)
    rev_parts = validate_rev(rev)
    repo_url = "/".join(urllib.parse.quote(seg, safe="") for seg in repo_parts)
    rev_url = "/".join(urllib.parse.quote(seg, safe="") for seg in rev_parts)
    url = f"https://huggingface.co/api/models/{repo_url}/tree/{rev_url}?recursive=1"
    with _https_opener().open(url, timeout=60) as r:
        raw = r.read(MAX_TREE_BYTES + 1)
    if len(raw) > MAX_TREE_BYTES:
        raise ValueError("Hugging Face tree response exceeded size limit")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Hugging Face tree response must be a JSON list")
    files: list[dict] = []
    seen: set[str] = set()
    for entry in payload:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        parts = validate_rel_path(entry.get("path", ""))
        norm = "/".join(parts)
        if norm in seen:
            raise ValueError(f"Duplicate file path in Hugging Face tree: {norm!r}")
        seen.add(norm)
        _expected_digest(entry)
        files.append(entry)
    return files


def fetch(repo: str, rev: str, dest: str | os.PathLike, f: dict, *, limit_rate: str | None = None) -> tuple[str, int]:
    repo_parts = validate_repo(repo)
    rev_parts = validate_rev(rev)
    if not isinstance(f, dict):
        raise ValueError("Invalid tree entry")
    parts = validate_rel_path(f.get("path", ""))
    name = "/".join(parts)
    kind, expected_hex = _expected_digest(f)
    size = f["size"]
    rate = _limit_rate() if limit_rate is None else limit_rate
    if not _RATE_RE.fullmatch(rate):
        raise ValueError(f"Invalid rate limit: {rate!r}")

    parent_path, parent_fd = _open_or_create_dir_fd(dest, parts[:-1])
    filename = parts[-1]
    try:
        try:
            existing_fd, existing_st = _open_regular_ro(filename, dir_fd=parent_fd)
        except FileNotFoundError:
            existing_fd = None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Refusing symlink target: {parent_path / filename}") from exc
            raise
        if existing_fd is not None:
            try:
                if existing_st.st_size == size and _verify_fd_digest(existing_fd, size, kind, expected_hex):
                    return name, size
            finally:
                os.close(existing_fd)

        repo_url = "/".join(urllib.parse.quote(seg, safe="") for seg in repo_parts)
        rev_url = "/".join(urllib.parse.quote(seg, safe="") for seg in rev_parts)
        file_url = "/".join(urllib.parse.quote(seg, safe="") for seg in parts)
        url = f"https://huggingface.co/{repo_url}/resolve/{rev_url}/{file_url}"

        tmp_name, tmp_path = _create_private_temp(parent_path, parent_fd)
        try:
            subprocess.run(
                [
                    "curl", "-fsSL",
                    "--proto", "=https",
                    "--proto-redir", "=https",
                    "--tlsv1.2",
                    "--globoff",
                    "--limit-rate", rate,
                    "--retry", "20",
                    "--retry-all-errors",
                    "-o", str(tmp_path),
                    "--", url,
                ],
                check=True,
            )
            dl_fd, dl_st = _open_regular_ro(tmp_name, dir_fd=parent_fd)
            try:
                if dl_st.st_size != size:
                    raise RuntimeError(f"{name}: size {dl_st.st_size} != {size}")
                if not _verify_fd_digest(dl_fd, size, kind, expected_hex):
                    raise RuntimeError(f"{name}: {kind} mismatch")
                os.fchmod(dl_fd, 0o644)
            finally:
                os.close(dl_fd)
            os.replace(tmp_name, filename, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            tmp_name = ""
        finally:
            if tmp_name:
                with contextlib.suppress(FileNotFoundError):
                    # The temp file was already moved or removed.
                    os.unlink(tmp_name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)
    return name, size


def main() -> None:
    if len(sys.argv) < 4 or len(sys.argv) > 5:
        raise SystemExit("Usage: fetch_hf.py REPO REVISION DEST [JOBS]")
    repo, rev, dest = sys.argv[1:4]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    if jobs < 1 or jobs > MAX_JOBS:
        raise ValueError(f"JOBS must be between 1 and {MAX_JOBS}")
    files = tree(repo, rev)
    total = sum(f["size"] for f in files)
    print(f"{repo}@{rev}: {len(files)} files, {total / 1e9:.1f} GB -> {dest}", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(jobs) as ex:
        for name, size in ex.map(lambda item: fetch(repo, rev, dest, item), files):
            done += size
            print(f"ok {name} ({done / 1e9:.1f}/{total / 1e9:.1f} GB)", flush=True)
    print("ALL OK", flush=True)


if __name__ == "__main__":
    main()
