# SPDX-License-Identifier: Apache-2.0
"""Local Hugging Face staging, dataset card generation, and throttled weight fetch planning.

Dry-run by default: never uploads to Hugging Face automatically and strictly caps
any source-weight download plan at 60 MB/s (60,000,000 bytes/s).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from typing import Any, Callable

from .schema import bounded, canonical, digest, file_sha, parse, require, sha

UNVERIFIED = "UNVERIFIED_CALIBRATION"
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
    require(isinstance(raw, str) and bool(raw) and "\\" not in raw, "invalid tree file path")
    posix = PurePosixPath(raw)
    require(
        not posix.is_absolute() and all(part not in ("", ".", "..") for part in posix.parts),
        f"unsafe relative file path: {raw!r}",
    )
    return posix.as_posix()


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

    seen: set[str] = set()
    items: list[FetchItem] = []
    file_entries = [entry for entry in tree_entries if entry.get("type") == "file"]
    require(bool(file_entries), "empty source tree inventory")
    for entry in sorted(file_entries, key=lambda item: (int(item.get("size", 0)), str(item.get("path", "")))):
        rel = _safe_rel_path(entry["path"])
        require(rel not in seen, f"duplicate file in source tree: {rel}")
        seen.add(rel)
        size = entry.get("size")
        require(type(size) is int and size > 0, f"invalid file size for {rel}")
        lfs = entry.get("lfs")
        oid = None
        if lfs is not None:
            require(isinstance(lfs, dict) and "oid" in lfs, f"invalid LFS metadata for {rel}")
            oid = digest(lfs["oid"])
        git_oid = None
        if entry.get("oid") is not None:
            git_oid = digest(entry["oid"], 40)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{rel}"
        part = dest / f"{rel}.part"
        cmd = (
            "curl",
            "-fL",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "--limit-rate",
            str(rate),
            "-C",
            "-",
            "-o",
            str(part),
            url,
        )
        items.append(FetchItem(rel, size, oid, url, cmd, git_blob_sha1=git_oid))

    total = sum(item.size for item in items)
    return FetchPlan(repo, revision, dest, rate, min_free_bytes, total, tuple(items))


def _assert_throttled_command(cmd: tuple[str, ...]) -> None:
    require("--limit-rate" in cmd, "fetch command missing --limit-rate throttle")
    idx = cmd.index("--limit-rate")
    require(idx + 1 < len(cmd), "fetch command missing --limit-rate argument")
    value = cmd[idx + 1]
    require(value.isdigit(), "throttle value must be explicit integer bytes/s")
    validate_download_rate(int(value))


def _git_blob_sha1(path: Path, size: int) -> str:
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as source:
        while True:
            chunk = source.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_file_digest(path: Path, item: FetchItem, *, unlink_on_error: bool) -> str:
    actual_sha256 = file_sha(path)
    if item.lfs_sha256 is not None:
        if actual_sha256 != item.lfs_sha256:
            if unlink_on_error:
                path.unlink()
            raise ValueError(f"downloaded SHA-256 differs from LFS OID for {item.rel_path}")
    elif item.git_blob_sha1 is not None:
        actual_blob = _git_blob_sha1(path, item.size)
        if actual_blob != item.git_blob_sha1:
            if unlink_on_error:
                path.unlink()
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
    resolved_dest = dest.resolve(strict=True)
    disk_free = free_bytes_fn if free_bytes_fn is not None else (lambda p: shutil.disk_usage(p).free)
    exec_fn = runner if runner is not None else (lambda cmd: subprocess.run(cmd, check=True))

    verified: dict[str, str] = {}
    downloaded = 0
    reused = 0
    for item in plan.items:
        target = resolved_dest / item.rel_path
        require(target.resolve(strict=False).is_relative_to(resolved_dest), "target escapes destination")
        require(not target.is_symlink(), "target must not be a symlink")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == item.size:
            verified[item.rel_path] = _verify_file_digest(target, item, unlink_on_error=False)
            reused += 1
            continue

        part = target.with_name(target.name + ".part")
        require(not part.is_symlink(), "partial download file must not be a symlink")
        have = part.stat().st_size if part.is_file() else 0
        if have > item.size:
            part.unlink()
            raise ValueError(f"oversized partial download for {item.rel_path}")
        if have < item.size:
            need = item.size - have
            avail = int(disk_free(resolved_dest))
            require(
                avail - need >= plan.min_free_bytes,
                f"insufficient disk space before {item.rel_path}: {avail} bytes free",
            )
            _assert_throttled_command(item.command)
            exec_fn(item.command)
            require(part.is_file() and not part.is_symlink(), f"missing downloaded part for {item.rel_path}")
            if part.stat().st_size != item.size:
                part.unlink()
                raise ValueError(f"downloaded size differs for {item.rel_path}")
        actual = _verify_file_digest(part, item, unlink_on_error=True)
        os.replace(part, target)
        verified[item.rel_path] = actual
        downloaded += 1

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
    bundle = Path(bundle_root).resolve(strict=True)
    lock = Path(lock_path).resolve(strict=True)
    require(not lock.is_relative_to(bundle), "external lock must stay outside bundle root")

    manifest_raw = bounded(bundle / "manifest.json")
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
    stage.mkdir(parents=True, exist_ok=True)
    resolved_stage = stage.resolve(strict=True)
    require(
        not resolved_stage.is_relative_to(bundle) and not bundle.is_relative_to(resolved_stage),
        "staging directory must stay separate from the reference bundle",
    )

    dataset_dir = resolved_stage / "dataset"
    if dataset_dir.exists():
        require(not any(dataset_dir.iterdir()), "staging dataset directory must be empty")
    else:
        dataset_dir.mkdir(parents=True)

    staged_files: list[dict[str, Any]] = []
    compact_total = 0
    for rel in PUBLIC_COMPACT_FILES:
        src = bundle / rel
        require(src.is_file() and not src.is_symlink(), f"missing public bundle file {rel}")
        dst = dataset_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        size = dst.stat().st_size
        digest_hex = file_sha(dst)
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
    card_path = dataset_dir / "README.md"
    card_bytes = card_text.encode("utf-8")
    card_path.write_bytes(card_bytes)
    staged_files.append(dict(path="README.md", size=len(card_bytes), sha256=sha(card_bytes)))

    upload_manifest = dict(
        schema=1,
        dry_run=True,
        upload_executed=False,
        dataset_id=dataset_id,
        family=verified_manifest["family"],
        corpus_id=verified_manifest["corpus_id"],
        manifest_sha256=verified_sha,
        lock_sha256=file_sha(lock),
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
    manifest_out = resolved_stage / "upload_manifest.json"
    manifest_out.write_bytes(canonical(upload_manifest) + b"\n")
    return upload_manifest
