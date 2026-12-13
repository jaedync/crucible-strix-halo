"""The release engine record that install.sh writes, and the check that the engine on the disk is still that file."""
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


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_release(repo):
    """The record of the release engine in REPO, or None.

    None when there is no record, the record is not valid, or the engine file is not the file that the record names
    (for example a build from source replaced it). A symbolic link is never accepted."""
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
            bundle.check_install(repo / "build", record, tag)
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
