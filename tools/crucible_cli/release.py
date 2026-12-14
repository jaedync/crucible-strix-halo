"""The release engine record that install.sh writes, and the check that the engine on the disk is still that file."""
import ast
import hashlib
import json
import re
from pathlib import Path

from . import bundle

RECORD = "build/engine/release.json"
ENGINE = "build/engine/crucible"
KEYS = ("format", "tag", "commit", "engine_sha256", "arch", "rocm", "asset")
TAG = re.compile(r"^v\d+\.\d+\.\d+$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _prior_bundle_files(repo):
    """Read prior format-2 bundle members statically from REPO's bundle.py without importing it."""
    cur = repo
    for part in ("tools", "crucible_cli", "bundle.py"):
        cur = cur / part
        if cur.is_symlink():
            return None
    if not cur.is_file():
        return None
    try:
        if cur.stat().st_size > bundle.MAX_MANIFEST:
            return None
        tree = ast.parse(cur.read_text())
    except (OSError, UnicodeDecodeError, SyntaxError, RecursionError):
        return None
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("ARCH", "ROCM_SERIES", "FAMILIES"):
                try:
                    values[name] = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    return None
    families = values.get("FAMILIES")
    if (
        values.get("ARCH") != bundle.ARCH
        or values.get("ROCM_SERIES") != bundle.ROCM_SERIES
        or not isinstance(families, (tuple, list))
        or not families
        or not all(isinstance(f, str) and FAMILY_RE.fullmatch(f) for f in families)
        or len(set(families)) != len(families)
    ):
        return None
    return ("crucible", *(f"libcrucible_{family}.so" for family in families))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_release(repo, *, allow_prior_bundle=False):
    """The record of the release engine in REPO, or None.

    None when there is no record, the record is not valid, or the engine file is not the file that the record names
    (for example a build from source replaced it). A symbolic link is never accepted. When ALLOW_PRIOR_BUNDLE is True,
    a format-2 record whose member set matches REPO's own statically parsed bundle.py is also accepted after full size
    and SHA-256 verification."""
    repo = Path(repo)
    rec_path = repo / RECORD
    engine = repo / ENGINE
    try:
        if rec_path.is_symlink() or not rec_path.is_file():
            return None
        record = json.loads(rec_path.read_text())
        if isinstance(record, dict) and record.get("format") == 2:
            tag = record.get("tag")
            if not isinstance(tag, str) or not TAG.fullmatch(tag):
                return None
            try:
                bundle.check_install(repo / "build", record, tag)
                return record
            except ValueError:
                if not allow_prior_bundle:
                    return None
                prior_files = _prior_bundle_files(repo)
                if not prior_files or prior_files == bundle.FILES:
                    return None
                bundle.check_install(repo / "build", record, tag, files=prior_files)
                return record
        if engine.is_symlink() or not engine.is_file():
            return None
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("format") != 1 or any(k not in record for k in KEYS):
        return None
    if not (isinstance(record["tag"], str) and TAG.fullmatch(record["tag"])):
        return None
    if not (isinstance(record["engine_sha256"], str) and HEX64.fullmatch(record["engine_sha256"])):
        return None
    try:
        if _sha256(engine) != record["engine_sha256"]:
            return None
        for sha_key, rel_path in (
            ("qwen4_sha256", "build/engine/crucible-qwen4"),
            ("server_sha256", "build/crucible"),
            ("flashnext_plugin_sha256", "build/lib/libcrucible_flashnext.so"),
            ("qwen4_plugin_sha256", "build/lib/libcrucible_qwen4.so"),
            ("glm5next_plugin_sha256", "build/lib/libcrucible_glm5next.so"),
            ("inkling2_plugin_sha256", "build/lib/libcrucible_inkling2.so"),
        ):
            want = record.get(sha_key)
            if want is not None:
                if not (isinstance(want, str) and HEX64.fullmatch(want)):
                    return None
                target = repo / rel_path
                if target.is_symlink() or not target.is_file() or _sha256(target) != want:
                    return None
    except OSError:
        return None
    return record
