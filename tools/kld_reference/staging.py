# SPDX-License-Identifier: Apache-2.0
"""Local Hugging Face staging, dataset card generation, and throttled weight fetch planning.

Dry-run by default: never uploads to Hugging Face automatically and strictly caps
any source-weight download plan at 60 MB/s (60,000,000 bytes/s).
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
import subprocess
from typing import Any, Callable
from urllib.parse import quote

from .schema import MIB, canonical, digest, parse, require, sha

UNVERIFIED = "UNVERIFIED_CALIBRATION"
_OPEN_RO_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)
MAX_DOWNLOAD_RATE_BYTES_PER_SEC = 60_000_000  # Strict <= 60 MB/s cap.
DEFAULT_MIN_FREE_BYTES = 200_000_000_000  # 200 GB free disk floor on GPU host.
DATASET_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_-]{0,94}[A-Za-z0-9])?/crucible-reference$")
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
PUBLIC_COMPACT_FILES = (
    "manifest.json",
    "cases.jsonl",
    "ids.u32",
    "positions.jsonl",
    "behavior.jsonl",
    "behavior.u32",
    "controls/producer.json",
    "controls/exclusion.json",
    "controls/faults.json",
    "controls/noise.jsonl",
    "compact/native.top256",
    "compact/fp32.top256",
    "compact/anchors.f32",
)


def validate_dataset_id(dataset_id: str) -> str:
    require(
        isinstance(dataset_id, str)
        and bool(DATASET_ID_RE.fullmatch(dataset_id))
        and "--" not in dataset_id,
        "invalid dataset_id: expected <account>/crucible-reference",
    )
    return dataset_id


def validate_download_rate(rate_bytes_per_sec: int) -> int:
    require(
        type(rate_bytes_per_sec) is int
        and 1 <= rate_bytes_per_sec <= MAX_DOWNLOAD_RATE_BYTES_PER_SEC,
        f"download rate must be between 1 and {MAX_DOWNLOAD_RATE_BYTES_PER_SEC} bytes/s (<= 60 MB/s)",
    )
    return rate_bytes_per_sec


@dataclass(frozen=True)
class FetchItem:
    rel_path: str
    size: int
    lfs_sha256: str | None
    url: str
    command: tuple[str, ...]
    git_blob_sha1: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(
            path=self.rel_path,
            size=self.size,
            lfs_sha256=self.lfs_sha256,
            git_blob_sha1=self.git_blob_sha1,
            url=self.url,
            command=list(self.command),
        )


@dataclass(frozen=True)
class FetchPlan:
    repo: str
    revision: str
    dest_dir: Path
    rate_bytes_per_sec: int
    min_free_bytes: int
    total_bytes: int
    items: tuple[FetchItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return dict(
            schema=1,
            repo=self.repo,
            revision=self.revision,
            rate_bytes_per_sec=self.rate_bytes_per_sec,
            min_free_bytes=self.min_free_bytes,
            total_bytes=self.total_bytes,
            files=[item.to_dict() for item in self.items],
        )


def _safe_rel_path(raw: str) -> str:
    require(
        isinstance(raw, str)
        and bool(raw)
        and "\\" not in raw
        and all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in raw),
        "invalid tree file path",
    )
    segments = raw.split("/")
    posix = PurePosixPath(raw)
    require(
        not posix.is_absolute()
        and all(part not in ("", ".", "..") for part in segments)
        and all(part not in ("", ".", "..") for part in posix.parts),
        f"unsafe relative file path: {raw!r}",
    )
    return posix.as_posix()


def _build_curl_command(rate: int, part_path: Path, url: str) -> tuple[str, ...]:
    return (
        "curl",
        "-fL",
        "--globoff",
        "--retry",
        "5",
        "--retry-delay",
        "10",
        "--limit-rate",
        str(rate),
        "-C",
        "-",
        "-o",
        str(part_path),
        "--",
        url,
    )


def plan_weight_fetch(
    tree_entries: list[dict[str, Any]],
    dest_dir: Path,
    *,
    repo: str,
    revision: str,
    max_rate_bytes_per_sec: int = MAX_DOWNLOAD_RATE_BYTES_PER_SEC,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> FetchPlan:
    """Build a verified, <= 60 MB/s throttled download plan from a pinned HF tree list."""
    require(isinstance(repo, str) and bool(_REPO_RE.fullmatch(repo)), "invalid Hugging Face repo ID")
    digest(revision, 40)
    rate = validate_download_rate(max_rate_bytes_per_sec)
    require(type(min_free_bytes) is int and min_free_bytes >= 0, "invalid minimum free space floor")
    dest = Path(dest_dir)
    require(not dest.is_symlink(), "destination directory must not be a symlink")
    require(isinstance(tree_entries, (list, tuple)), "invalid source tree inventory")

    file_entries: list[dict[str, Any]] = []
    for entry in tree_entries:
        require(isinstance(entry, dict), "invalid tree entry")
        if entry.get("type") == "file":
            file_entries.append(entry)
    require(bool(file_entries), "empty source tree inventory")

    seen: set[str] = set()
    items: list[FetchItem] = []
    for entry in file_entries:
        rel = _safe_rel_path(entry.get("path"))
        require(rel not in seen, f"duplicate file in source tree: {rel}")
        seen.add(rel)
        size = entry.get("size")
        require(type(size) is int and size > 0, f"invalid file size for {rel}")
        lfs = entry.get("lfs")
        oid = None
        if lfs is not None:
            require(isinstance(lfs, dict) and "oid" in lfs, f"invalid LFS metadata for {rel}")
            oid = digest(lfs["oid"])
            if "size" in lfs:
                require(type(lfs["size"]) is int and lfs["size"] == size, f"invalid LFS size for {rel}")
        git_oid = None
        if entry.get("oid") is not None:
            git_oid = digest(entry["oid"], 40)
        require(
            oid is not None or git_oid is not None,
            f"missing verified digest (lfs.oid or oid) for {rel}",
        )
        encoded_rel = "/".join(quote(segment, safe="") for segment in PurePosixPath(rel).parts)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{encoded_rel}"
        part = dest / f"{rel}.part"
        cmd = _build_curl_command(rate, part, url)
        items.append(FetchItem(rel, size, oid, url, cmd, git_blob_sha1=git_oid))

    items.sort(key=lambda item: (item.size, item.rel_path))
    total = sum(item.size for item in items)
    return FetchPlan(repo, revision, dest, rate, min_free_bytes, total, tuple(items))


def _assert_throttled_command(cmd: tuple[str, ...]) -> None:
    require(bool(cmd) and cmd[0] == "curl", "fetch command must invoke curl")
    require("--globoff" in cmd, "fetch command missing --globoff")
    require("--" in cmd, "fetch command missing -- end-of-options separator")
    sep_idx = cmd.index("--")
    require(sep_idx == len(cmd) - 2 and cmd[-1].startswith("https://"), "fetch command URL must follow --")
    require("--limit-rate" in cmd, "fetch command missing --limit-rate throttle")
    idx = cmd.index("--limit-rate")
    require(idx + 1 < sep_idx, "fetch command missing --limit-rate argument")
    value = cmd[idx + 1]
    require(value.isdigit(), "throttle value must be explicit integer bytes/s")
    validate_download_rate(int(value))


def _unlink_if_regular(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISREG(st.st_mode):
        try:
            path.unlink()
        except FileNotFoundError:
            return


def _unlink_if_regular_in_dir(dir_fd: int, name: str) -> None:
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    if stat.S_ISREG(st.st_mode):
        try:
            os.unlink(name, dir_fd=dir_fd)
        except FileNotFoundError:
            return


def _read_regular_file_bytes_with_stat(
    path: Path,
    *,
    limit: int = MIB,
    label: str,
) -> tuple[bytes, tuple[int, int, int, int, int]]:
    try:
        fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink") from exc
        raise ValueError(f"missing or unreadable {label}") from exc
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_size <= limit, f"invalid or oversized {label}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, limit - total + 1))
            if not chunk:
                break
            total += len(chunk)
            require(total <= limit, f"oversized {label}")
            chunks.append(chunk)
        file_stat = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
        return b"".join(chunks), file_stat
    finally:
        os.close(fd)


def _stat_regular_nofollow(path: Path, label: str) -> tuple[int, int, int, int, int]:
    try:
        fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink") from exc
        raise ValueError(f"missing or unreadable {label}") from exc
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode), f"expected regular file for {label}")
        return (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
    finally:
        os.close(fd)


def _verify_file_digest(
    path: Path,
    item: FetchItem,
    *,
    unlink_on_error: bool,
    dir_fd: int | None = None,
    name: str | None = None,
) -> str:
    def _cleanup() -> None:
        if not unlink_on_error:
            return
        if dir_fd is not None and name is not None:
            _unlink_if_regular_in_dir(dir_fd, name)
        else:
            _unlink_if_regular(path)

    if item.lfs_sha256 is None and item.git_blob_sha1 is None:
        _cleanup()
        raise ValueError(f"missing expected digest for {item.rel_path}")
    expected_sha256 = digest(item.lfs_sha256) if item.lfs_sha256 is not None else None
    expected_blob = digest(item.git_blob_sha1, 40) if expected_sha256 is None else None
    try:
        if dir_fd is not None and name is not None:
            fd = os.open(name, _OPEN_RO_FLAGS, dir_fd=dir_fd)
        else:
            fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"file must not be a symlink: {item.rel_path}") from exc
        raise ValueError(f"missing or unreadable file for {item.rel_path}") from exc
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode), f"expected regular file for {item.rel_path}")
        if st.st_size != item.size:
            raise ValueError(f"downloaded size differs for {item.rel_path}")
        h256 = hashlib.sha256()
        h1 = hashlib.sha1() if expected_blob is not None else None
        if h1 is not None:
            h1.update(f"blob {item.size}\0".encode("ascii"))
        read_bytes = 0
        while True:
            chunk = os.read(fd, min(1 << 20, item.size - read_bytes + 1))
            if not chunk:
                break
            read_bytes += len(chunk)
            if read_bytes > item.size:
                raise ValueError(f"downloaded size differs for {item.rel_path}")
            h256.update(chunk)
            if h1 is not None:
                h1.update(chunk)
        if read_bytes != item.size:
            raise ValueError(f"downloaded size differs for {item.rel_path}")
    except ValueError:
        _cleanup()
        raise
    finally:
        os.close(fd)

    actual_sha256 = h256.hexdigest()
    if expected_sha256 is not None:
        if actual_sha256 != expected_sha256:
            _cleanup()
            raise ValueError(f"downloaded SHA-256 differs from LFS OID for {item.rel_path}")
    else:
        assert h1 is not None and expected_blob is not None
        if h1.hexdigest() != expected_blob:
            _cleanup()
            raise ValueError(f"downloaded Git blob SHA-1 differs for {item.rel_path}")
    return actual_sha256


def fetch_source_weights(
    plan: FetchPlan,
    *,
    dry_run: bool = True,
    runner: Callable[[tuple[str, ...]], Any] | None = None,
    free_bytes_fn: Callable[[Path], int] | None = None,
) -> dict[str, Any]:
    """Execute or dry-run a throttled fetch plan with exact size and SHA-256/SHA-1 verification."""
    validate_download_rate(plan.rate_bytes_per_sec)
    if dry_run:
        return dict(
            dry_run=True,
            executed=False,
            repo=plan.repo,
            revision=plan.revision,
            rate_bytes_per_sec=plan.rate_bytes_per_sec,
            total_bytes=plan.total_bytes,
            file_count=len(plan.items),
            files=[item.to_dict() for item in plan.items],
        )

    dest = plan.dest_dir
    require(not dest.is_symlink(), "destination directory must not be a symlink")
    dest.mkdir(parents=True, exist_ok=True)
    dest_fd = _open_dir_nofollow(dest, "destination directory")
    try:
        resolved_dest = dest.resolve(strict=True)
        dest_fd_st = os.fstat(dest_fd)
        resolved_st = resolved_dest.stat()
        require(
            (dest_fd_st.st_dev, dest_fd_st.st_ino) == (resolved_st.st_dev, resolved_st.st_ino),
            "destination directory changed during open",
        )
        disk_free = free_bytes_fn if free_bytes_fn is not None else (lambda p: shutil.disk_usage(p).free)
        exec_fn = runner if runner is not None else (lambda cmd: subprocess.run(cmd, check=True))

        verified: dict[str, str] = {}
        downloaded = 0
        reused = 0
        for item in plan.items:
            rel = _safe_rel_path(item.rel_path)
            parts = PurePosixPath(rel).parts
            parent_parts, leaf = parts[:-1], parts[-1]
            part_name = leaf + ".part"
            parent_fd = _open_dir_chain(
                dest_fd, parent_parts, create=True, label=f"destination directory for {rel}"
            )
            try:
                target = resolved_dest / rel
                part = target.with_name(part_name)
                try:
                    t_st = os.lstat(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    t_st = None
                if t_st is not None:
                    require(not stat.S_ISLNK(t_st.st_mode), "target must not be a symlink")
                    require(stat.S_ISREG(t_st.st_mode), f"target must be a regular file: {rel}")
                    if t_st.st_size == item.size:
                        verified[rel] = _verify_file_digest(
                            target, item, unlink_on_error=False, dir_fd=parent_fd, name=leaf
                        )
                        reused += 1
                        continue

                try:
                    p_st = os.lstat(part_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    p_st = None
                if p_st is not None:
                    require(not stat.S_ISLNK(p_st.st_mode), "partial download file must not be a symlink")
                    require(stat.S_ISREG(p_st.st_mode), f"partial download must be a regular file: {rel}")
                    have = p_st.st_size
                else:
                    have = 0

                if have > item.size:
                    _unlink_if_regular_in_dir(parent_fd, part_name)
                    raise ValueError(f"oversized partial download for {rel}")
                if have < item.size:
                    need = item.size - have
                    avail = int(disk_free(resolved_dest))
                    require(
                        avail - need >= plan.min_free_bytes,
                        f"insufficient disk space before {rel}: {avail} bytes free",
                    )
                    _assert_throttled_command(item.command)
                    exec_cmd = _build_curl_command(plan.rate_bytes_per_sec, part, item.url)
                    _assert_throttled_command(exec_cmd)
                    exec_fn(exec_cmd)
                    try:
                        p_st_after = os.lstat(part_name, dir_fd=parent_fd)
                    except FileNotFoundError as exc:
                        raise ValueError(f"missing downloaded part for {rel}") from exc
                    require(not stat.S_ISLNK(p_st_after.st_mode), "partial download file must not be a symlink")
                    require(stat.S_ISREG(p_st_after.st_mode), f"partial download must be a regular file: {rel}")
                    if p_st_after.st_size != item.size:
                        _unlink_if_regular_in_dir(parent_fd, part_name)
                        raise ValueError(f"downloaded size differs for {rel}")
                actual = _verify_file_digest(
                    part, item, unlink_on_error=True, dir_fd=parent_fd, name=part_name
                )
                try:
                    t_st_after = os.lstat(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    t_st_after = None
                if t_st_after is not None:
                    require(not stat.S_ISLNK(t_st_after.st_mode), "target must not be a symlink")
                    require(stat.S_ISREG(t_st_after.st_mode), f"target must be a regular file: {rel}")
                os.replace(part_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                verified[rel] = actual
                downloaded += 1
            finally:
                os.close(parent_fd)

        return dict(
            dry_run=False,
            executed=True,
            repo=plan.repo,
            revision=plan.revision,
            rate_bytes_per_sec=plan.rate_bytes_per_sec,
            downloaded=downloaded,
            reused=reused,
            verified_sha256=verified,
        )
    finally:
        os.close(dest_fd)


def render_dataset_card(
    *,
    dataset_id: str,
    family: str,
    manifest: dict[str, Any],
    manifest_sha256: str,
    calibration_status: str,
    calibration_sha256: str | None,
    regime_summary: dict[str, Any],
    anchor_count: int,
    compact_total_bytes: int,
) -> str:
    """Render an ASD-STE100 Hugging Face dataset card with explicit provenance and D3 labels."""
    validate_dataset_id(dataset_id)
    source = manifest["source"]
    licenses = source["licenses"]
    yaml_license = licenses[0].lower() if len(licenses) == 1 else "other"
    status_line = (
        f"Verified holdout (`calibration_sha256`: `{calibration_sha256}`)."
        if calibration_status == "verified" and calibration_sha256
        else f"`{UNVERIFIED}`: calibration records are missing or unsigned. Release lock verification rejects this pack."
    )
    lines = [
        "---",
        f"pretty_name: Crucible Reference ({family})",
        f"license: {yaml_license}",
        "task_categories:",
        "  - text-generation",
        "tags:",
        "  - crucible-reference",
        f"  - {family}",
        "  - kld-evaluation",
        f"  - {'calibration-verified' if calibration_status == 'verified' else 'unverified-calibration'}",
        "---",
        "",
        f"# Crucible Reference: {family}",
        "",
        "This dataset stores the compact public reference pack for `crucible-reference`.",
        "The full 1,024-row FP32 reference matrix stays on local archive storage.",
        "",
        "## Provenance",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Dataset ID | `{dataset_id}` |",
        f"| Family | `{family}` |",
        f"| Upstream model | `{source['upstream']}` |",
        f"| Upstream commit | `{source['upstream_commit']}` |",
        f"| Corpus ID | `{manifest['corpus_id']}` |",
        f"| Manifest SHA-256 | `{manifest_sha256}` |",
        f"| Rows | `{manifest['N']}` |",
        f"| Vocabulary | `{manifest['V']}` |",
        f"| Native full-vocab anchors | `{anchor_count}` |",
        f"| Compact public size (bytes) | `{compact_total_bytes}` |",
        f"| Calibration status | {status_line} |",
        "",
        "## Categorical Coverage (6 Categories x 3 Regimes)",
        "",
        "| Category | Rows | Syntax | Fork | Router |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for category, stats in sorted(regime_summary.items()):
        router_rows = stats["router"]["rows"] if stats["router"] is not None else 0
        lines.append(
            f"| `{category}` | {stats['rows']} | {stats['syntax']['rows']} | "
            f"{stats['fork']['rows']} | {router_rows} |"
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            "Verify this compact pack offline against a reviewed external `reference.lock.json` file:",
            "",
            "```sh",
            f"python3 tools/crucible_ref.py verify --family {family} --root <bundle_dir> --lock <lock_file> --compact",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _open_dir_nofollow(path: str | Path, label: str, *, dir_fd: int | None = None) -> int:
    try:
        if dir_fd is None:
            return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink") from exc
        if exc.errno == errno.ENOTDIR:
            raise ValueError(f"{label} must be a directory") from exc
        raise ValueError(f"cannot open {label}") from exc


def _open_dir_chain(root_fd: int, parts: tuple[str, ...], *, create: bool, label: str) -> int:
    cur_fd = os.dup(root_fd)
    try:
        for segment in parts:
            try:
                next_fd = os.open(
                    segment, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd
                )
            except FileNotFoundError:
                if not create:
                    raise ValueError(f"missing {label}: {segment}") from None
                try:
                    os.mkdir(segment, 0o700, dir_fd=cur_fd)
                except FileExistsError:
                    # A concurrent entry appeared; re-opening with O_DIRECTORY|O_NOFOLLOW rejects symlinks.
                    next_fd = _open_dir_nofollow(segment, label, dir_fd=cur_fd)
                else:
                    next_fd = _open_dir_nofollow(segment, label, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"{label} must not be a symlink") from exc
                raise ValueError(f"{label} must be a directory") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _write_all_fd(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError("short file write")
        written += count


def _copy_verified_regular_file(
    src_dir_fd: int,
    dst_dir_fd: int,
    leaf: str,
    *,
    expected_size: int,
    expected_sha256: str,
    rel: str,
) -> tuple[int, str]:
    try:
        src_fd = os.open(leaf, _OPEN_RO_FLAGS, dir_fd=src_dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"public bundle file must not be a symlink: {rel}") from exc
        raise ValueError(f"missing public bundle file {rel}") from exc

    dst_fd = -1
    created = False
    try:
        src_st = os.fstat(src_fd)
        require(stat.S_ISREG(src_st.st_mode), f"public bundle entry must be a regular file: {rel}")
        require(src_st.st_size == expected_size, f"public bundle file size mismatch for {rel}")
        try:
            dst_fd = os.open(
                leaf,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=dst_dir_fd,
            )
            created = True
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"staging destination must not be a symlink: {rel}") from exc
            raise ValueError(f"staging destination already exists or cannot be created: {rel}") from exc

        h = hashlib.sha256()
        copied = 0
        while True:
            to_read = min(1 << 20, expected_size - copied + 1)
            chunk = os.read(src_fd, to_read)
            if not chunk:
                break
            require(
                copied + len(chunk) <= expected_size,
                f"staged file size differs from verified manifest for {rel}",
            )
            _write_all_fd(dst_fd, chunk)
            h.update(chunk)
            copied += len(chunk)
        os.fsync(dst_fd)
        dst_st = os.fstat(dst_fd)
        digest_hex = h.hexdigest()
        require(
            copied == expected_size and dst_st.st_size == expected_size,
            f"staged file size differs from verified manifest for {rel}",
        )
        require(
            digest_hex == expected_sha256,
            f"staged file digest differs from verified manifest for {rel}",
        )
        return copied, digest_hex
    except BaseException:
        if dst_fd >= 0:
            os.close(dst_fd)
            dst_fd = -1
        if created:
            try:
                os.unlink(leaf, dir_fd=dst_dir_fd)
            except FileNotFoundError:
                created = False
        raise
    finally:
        os.close(src_fd)
        if dst_fd >= 0:
            os.close(dst_fd)


def _write_new_regular_file(dir_fd: int, leaf: str, data: bytes) -> None:
    try:
        fd = os.open(
            leaf,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"staging file must not be a symlink: {leaf}") from exc
        raise ValueError(f"cannot create staging file: {leaf}") from exc
    try:
        _write_all_fd(fd, data)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            os.unlink(leaf, dir_fd=dir_fd)
        except FileNotFoundError:
            fd = -1
        raise
    else:
        os.close(fd)


def _write_stage_manifest(stage_fd: int, data: bytes) -> None:
    try:
        existing = os.lstat("upload_manifest.json", dir_fd=stage_fd)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        require(not stat.S_ISLNK(existing.st_mode), "upload_manifest.json must not be a symlink")
        require(stat.S_ISREG(existing.st_mode), "upload_manifest.json must be a regular file")
    temp_name = ""
    fd = -1
    for _ in range(16):
        cand = f".upload_manifest.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(
                cand,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=stage_fd,
            )
            temp_name = cand
            break
        except FileExistsError:
            continue
    require(fd >= 0, "could not allocate staging manifest temp file")
    try:
        _write_all_fd(fd, data)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temp_name, "upload_manifest.json", src_dir_fd=stage_fd, dst_dir_fd=stage_fd)
        os.fsync(stage_fd)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(temp_name, dir_fd=stage_fd)
        except FileNotFoundError:
            temp_name = ""
        raise


def stage_hf_release(
    bundle_root: Path,
    lock_path: Path,
    staging_dir: Path,
    *,
    dataset_id: str,
    manifest: dict[str, Any] | None = None,
    manifest_sha256: str | None = None,
    calibration_status: str | None = None,
    calibration_sha256: str | None = None,
    regime_summary: dict[str, Any],
    anchor_count: int = 96,
    family: str | None = None,
) -> dict[str, Any]:
    """Verify bundle against external lock, derive calibration status, and stage locally.

    Never uploads to Hugging Face. Keeps staging completely separate from bundle_root.
    """
    from tools.qualification import kld_manifest

    validate_dataset_id(dataset_id)
    bundle_input = Path(bundle_root)
    require(not bundle_input.is_symlink(), "bundle directory must not be a symlink")
    bundle = bundle_input.resolve(strict=True)
    lock_input = Path(lock_path)
    require(not lock_input.is_symlink(), "external lock must not be a symlink")
    lock = lock_input.resolve(strict=True)
    require(not lock.is_relative_to(bundle), "external lock must stay outside bundle root")

    lock_bytes, lock_stat = _read_regular_file_bytes_with_stat(lock, limit=MIB, label="external lock")
    lock_sha256 = sha(lock_bytes)
    manifest_raw, _ = _read_regular_file_bytes_with_stat(bundle / "manifest.json", limit=MIB, label="manifest.json")
    parsed_manifest = parse(manifest_raw, strict=True)
    bundle_family = family or parsed_manifest.get("family")
    require(isinstance(bundle_family, str) and bool(bundle_family), "missing family in manifest")
    loaded = kld_manifest.load(bundle, lock, bundle_family, "compact_audit")
    verified_manifest = loaded.manifest
    verified_sha = loaded.entry["manifest_sha256"]
    require(loaded.entry["dataset_id"] == dataset_id, "dataset_id differs from external lock")
    if manifest_sha256 is not None:
        require(manifest_sha256 == verified_sha, "manifest_sha256 differs from verified bundle")
    if manifest is not None:
        require(canonical(manifest) == canonical(verified_manifest), "manifest differs from verified bundle")

    excl_doc = loaded.document("controls/exclusion.json")
    raw_status = excl_doc.get("status")
    if raw_status == "verified":
        from tools.qualification import kld_replay

        replay_result = kld_replay.verify(loaded, "compact_audit")
        require(replay_result.get("passed") is True, "compact audit verification failed")
        derived_status = "verified"
        derived_cal_sha = excl_doc["calibration_sha256"]
    else:
        require(raw_status == UNVERIFIED, "unknown calibration status in controls/exclusion.json")
        derived_status = UNVERIFIED
        derived_cal_sha = None

    if calibration_status is not None:
        require(
            calibration_status == derived_status,
            "calibration_status contradicts verified controls/exclusion.json",
        )
    if calibration_sha256 is not None:
        require(
            calibration_sha256 == derived_cal_sha,
            "calibration_sha256 contradicts verified controls/exclusion.json",
        )

    stage = Path(staging_dir)
    require(not stage.is_symlink(), "staging directory must not be a symlink")
    pre_resolved_stage = stage.resolve(strict=False)
    require(
        not pre_resolved_stage.is_relative_to(bundle) and not bundle.is_relative_to(pre_resolved_stage),
        "staging directory must stay separate from the reference bundle",
    )
    if not os.path.lexists(stage):
        stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage_fd = _open_dir_nofollow(stage, "staging directory")
    dataset_fd = -1
    bundle_fd = -1
    try:
        resolved_stage = stage.resolve(strict=True)
        stage_fd_st = os.fstat(stage_fd)
        resolved_st = resolved_stage.stat()
        require(
            (stage_fd_st.st_dev, stage_fd_st.st_ino) == (resolved_st.st_dev, resolved_st.st_ino),
            "staging directory changed during open",
        )
        require(
            not resolved_stage.is_relative_to(bundle) and not bundle.is_relative_to(resolved_stage),
            "staging directory must stay separate from the reference bundle",
        )

        dataset_dir = resolved_stage / "dataset"
        try:
            ds_stat = os.lstat("dataset", dir_fd=stage_fd)
        except FileNotFoundError:
            os.mkdir("dataset", 0o700, dir_fd=stage_fd)
            dataset_fd = _open_dir_nofollow("dataset", "staging dataset directory", dir_fd=stage_fd)
        else:
            require(not stat.S_ISLNK(ds_stat.st_mode), "staging dataset directory must not be a symlink")
            dataset_fd = _open_dir_nofollow("dataset", "staging dataset directory", dir_fd=stage_fd)
        require(not os.listdir(dataset_fd), "staging dataset directory must be empty")

        bundle_fd = _open_dir_nofollow(bundle, "bundle directory")
        manifest_bytes = canonical(verified_manifest)
        require(sha(manifest_bytes) == verified_sha, "verified manifest digest mismatch")
        expected_files: dict[str, tuple[int, str]] = {
            "manifest.json": (len(manifest_bytes), verified_sha),
        }
        for rel in PUBLIC_COMPACT_FILES:
            if rel == "manifest.json":
                continue
            item = verified_manifest["files"][rel]
            expected_files[rel] = (item["size"], item["sha256"])

        staged_files: list[dict[str, Any]] = []
        compact_total = 0
        for rel in PUBLIC_COMPACT_FILES:
            parts = PurePosixPath(rel).parts
            parent_parts, leaf = parts[:-1], parts[-1]
            expected_size, expected_sha = expected_files[rel]
            src_parent_fd = _open_dir_chain(bundle_fd, parent_parts, create=False, label=f"bundle directory for {rel}")
            try:
                dst_parent_fd = _open_dir_chain(
                    dataset_fd, parent_parts, create=True, label=f"staging directory for {rel}"
                )
                try:
                    size, digest_hex = _copy_verified_regular_file(
                        src_parent_fd,
                        dst_parent_fd,
                        leaf,
                        expected_size=expected_size,
                        expected_sha256=expected_sha,
                        rel=rel,
                    )
                finally:
                    os.close(dst_parent_fd)
            finally:
                os.close(src_parent_fd)
            compact_total += size
            staged_files.append(dict(path=rel, size=size, sha256=digest_hex))

        card_text = render_dataset_card(
            dataset_id=dataset_id,
            family=verified_manifest["family"],
            manifest=verified_manifest,
            manifest_sha256=verified_sha,
            calibration_status=derived_status,
            calibration_sha256=derived_cal_sha,
            regime_summary=regime_summary,
            anchor_count=anchor_count,
            compact_total_bytes=compact_total,
        )
        card_bytes = card_text.encode("utf-8")
        _write_new_regular_file(dataset_fd, "README.md", card_bytes)
        staged_files.append(dict(path="README.md", size=len(card_bytes), sha256=sha(card_bytes)))

        # Re-verify bundle snapshot and external lock integrity before stamping upload_manifest.json.
        loaded.check_snapshot()
        require(_stat_regular_nofollow(lock, "external lock") == lock_stat, "external lock changed after verification")

        upload_manifest = dict(
            schema=1,
            dry_run=True,
            upload_executed=False,
            dataset_id=dataset_id,
            family=verified_manifest["family"],
            corpus_id=verified_manifest["corpus_id"],
            manifest_sha256=verified_sha,
            lock_sha256=lock_sha256,
            calibration_status=derived_status,
            calibration_sha256=derived_cal_sha,
            release_eligible=derived_status == "verified",
            anchor_count=anchor_count,
            compact_total_bytes=compact_total,
            total_staged_bytes=sum(item["size"] for item in staged_files),
            excluded_from_public=["full/reference.kld", "results/ship.kld", "results/exact.kld"],
            files=staged_files,
            manual_upload_commands=[
                f"hf upload {dataset_id} {dataset_dir} --repo-type dataset",
            ],
        )
        _write_stage_manifest(stage_fd, canonical(upload_manifest) + b"\n")
        return upload_manifest
    finally:
        if bundle_fd >= 0:
            os.close(bundle_fd)
        if dataset_fd >= 0:
            os.close(dataset_fd)
        os.close(stage_fd)
