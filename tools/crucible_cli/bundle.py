"""The release format. Keep the standalone copy in install.sh identical (see test_unified_release_assets)."""
import contextlib
import gzip
import hashlib
import json
import re
import tarfile
import zlib

ARCH = "gfx1151"
ROCM_SERIES = "10.2"
FAMILIES = ("deepseekv41", "flashnext", "glm5next", "hy4flash", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
FILES = ("crucible", *(f"libcrucible_{family}.so" for family in FAMILIES))
MAX_UNPACKED = 4 << 30
MAX_MANIFEST = 1 << 20
FIVE_PLUGIN_TAGS = (
    "v0.44.27", "v0.44.28", "v0.44.29", "v0.44.30", "v0.44.31", "v0.44.32", "v0.44.33", "v0.45.0", "v0.45.1",
)
SIX_PLUGIN_TAGS = (
    "v0.46.0", "v0.46.1", "v0.46.2", "v0.46.3", "v0.46.4", "v0.46.5", "v0.46.6", "v0.46.7", "v0.46.8",
    "v0.47.0", "v0.48.0", "v0.48.1", "v0.49.0", "v0.50.0", "v0.51.0", "v0.51.1", "v0.51.2", "v0.51.3",
    "v0.51.4", "v0.51.5", "v0.51.6", "v0.52.0", "v0.53.0", "v0.54.0", "v0.55.0",
)
SEVEN_PLUGIN_TAGS = ("v0.56.0", "v0.57.0", "v0.58.0", "v0.58.1", "v0.58.2")


def published_families(tag):
    # Only these published tags shipped fewer plugins. Never infer the list from the download.
    if tag in FIVE_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4")
    if tag in SIX_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "nemochonk", "qwen4")
    if tag in SEVEN_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
    return FAMILIES


def published_files(tag):
    return ("crucible", *(f"libcrucible_{family}.so" for family in published_families(tag)))


def asset_name(tag):
    return f"crucible-{tag}-linux-x86_64-{ARCH}.tar.gz"


def sums_hash(data, name):
    match = re.fullmatch(rb"([0-9a-f]{64}) [ *]" + re.escape(name.encode()) + rb"\n?", data)
    if not match:
        raise ValueError(f"SHA256SUMS must list only {name} with one SHA-256 hash.")
    return match[1].decode()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in the release manifest.")
    return result


def check_manifest(m, tag, commit=None, files=None):
    expected_files = FILES if files is None else tuple(files)
    if not isinstance(m, dict) or type(m.get("schema_version")) is not int or m["schema_version"] != 2:
        raise ValueError("Unknown release manifest format.")
    for key, expected in (("tag", tag), ("arch", ARCH), ("rocm_series", ROCM_SERIES)):
        if m.get(key) != expected:
            raise ValueError(f"Release manifest {key} is {m.get(key)!r}, expected {expected!r}.")
    if not isinstance(m.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", m["commit"]):
        raise ValueError("Invalid release manifest commit.")
    if commit is not None and m["commit"] != commit:
        raise ValueError(f"Release manifest commit {m['commit']} differs from the commit of tag {tag} ({commit}).")
    for key in ("glibc_floor", "glibcxx_floor"):
        if not isinstance(m.get(key), str) or not re.fullmatch(r"(?:[0-9]{1,6}(?:\.[0-9]{1,6}){0,3})?", m[key]):
            raise ValueError(f"Invalid {key} in the release manifest.")
    for key in ("needs_extra", "rocm_needs"):
        if not isinstance(m.get(key), list) or not all(
            isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", n) for n in m[key]
        ):
            raise ValueError(f"Invalid library list: {key}.")
    build_info = m.get("build_info")
    members = m.get("members")
    if not isinstance(build_info, dict) or not isinstance(members, dict) or set(members) != set(expected_files):
        plugin_count = sum(1 for n in expected_files if n != "crucible")
        raise ValueError(f"The release manifest must include build_info, the server and all {plugin_count} plugins.")
    for name, entry in members.items():
        if (not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] <= 0
                or not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise ValueError(f"Invalid size or SHA-256 for {name}.")
    if build_info.get("dirty") != "0":
        raise ValueError("Release manifest build_info.dirty must be '0'.")
    if build_info.get("commit") != m["commit"]:
        raise ValueError("Release manifest build_info.commit differs from the release manifest commit.")
    flashnext = members.get("libcrucible_flashnext.so")
    if flashnext is not None and build_info.get("binary_sha256") != flashnext["sha256"]:
        raise ValueError("Release manifest build_info.binary_sha256 differs from libcrucible_flashnext.so.")


def _copy(src, size, dst):
    digest = hashlib.sha256()
    while size:
        chunk = src.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError("Truncated release archive.")
        digest.update(chunk)
        if dst is not None:
            dst.write(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def verify(path, tag, commit=None, output=None, *, published=False):
    """Check the current build by default. Standalone consumers can request a published tag's file list."""
    files = published_files(tag) if published else FILES
    remaining = {*files, "manifest.json"}
    actual = {}
    total = 0
    try:
        with gzip.open(path, "rb") as src:
            while remaining:
                # Read fixed headers, so extended names and sparse maps cannot allocate unbounded memory.
                item = tarfile.TarInfo.frombuf(src.read(512), "utf-8", "strict")
                name = item.name
                if name not in remaining or item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or item.linkname:
                    raise ValueError(f"Unexpected, duplicate or non-regular archive member: {name!r}.")
                remaining.remove(name)
                total += item.size
                if item.size <= 0 or total > MAX_UNPACKED or (name == "manifest.json" and item.size > MAX_MANIFEST):
                    raise ValueError(f"Archive member {name} is empty or too large.")
                if name == "manifest.json":
                    manifest = json.loads(src.read(item.size).decode(), object_pairs_hook=_unique)
                    check_manifest(manifest, tag, commit, files=files)
                else:
                    with output(name) if output else contextlib.nullcontext() as dst:
                        actual[name] = {"size": item.size, "sha256": _copy(src, item.size, dst)}
                if any(src.read(-item.size % 512)):
                    raise ValueError(f"Invalid archive padding after {name}.")
            # Consume the end markers and gzip trailer. Do not ignore a second archive or a bad CRC.
            tail = src.read(tarfile.RECORDSIZE + 1025)
            if len(tail) < 1024 or len(tail) % 512 or len(tail) > tarfile.RECORDSIZE + 512 or any(tail):
                raise ValueError("Unexpected member or invalid end of release archive.")
    except (tarfile.TarError, OSError, EOFError, zlib.error, RecursionError) as exc:
        raise ValueError(f"Cannot unpack the release archive: {exc}") from exc
    for name in files:
        if actual[name] != manifest["members"][name]:
            raise ValueError(f"The size or SHA-256 of {name} does not match the release manifest.")
    return manifest


def installed_path(build, name):
    return build / name if name == "crucible" else build / "lib" / name


def check_install(build, record, tag, files=None):
    expected_files = FILES if files is None else tuple(files)
    check_manifest(record, tag, files=expected_files)
    if record.get("asset") != asset_name(tag) or record.get("format") != 2:
        raise ValueError("Invalid release record.")
    if any(d.is_symlink() for d in (build, build / "lib", build / "engine")):
        raise ValueError("Linked build folder.")
    for name in expected_files:
        path = installed_path(build, name)
        entry = record["members"][name]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or changed file: {path}")
        with path.open("rb") as src:
            if _copy(src, entry["size"], None) != entry["sha256"]:
                raise ValueError(f"Invalid SHA-256: {path}")
