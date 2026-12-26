"""Small, independent USTAR fixtures for the installer, updater and version gate."""
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

STEM = "crucible-{tag}-linux-x86_64-gfx1151.tar"
FOUR_FAMILIES = ("flashnext", "glm5next", "inkling2", "qwen4")
FIVE_FAMILIES = ("deepseekv41", *FOUR_FAMILIES)
SIX_FAMILIES = ("deepseekv41", "flashnext", "glm5next", "inkling2", "nemochonk", "qwen4")
SEVEN_FAMILIES = ("deepseekv41", "flashnext", "glm5next", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
FAMILIES = ("deepseekv41", "flashnext", "glm5next", "hy4flash", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
FOUR_PLUGINS = tuple(f"libcrucible_{family}.so" for family in FOUR_FAMILIES)
FIVE_PLUGINS = tuple(f"libcrucible_{family}.so" for family in FIVE_FAMILIES)
SIX_PLUGINS = tuple(f"libcrucible_{family}.so" for family in SIX_FAMILIES)
SEVEN_PLUGINS = tuple(f"libcrucible_{family}.so" for family in SEVEN_FAMILIES)
PLUGINS = tuple(f"libcrucible_{family}.so" for family in FAMILIES)


def bundle_source(families):
    """Simulate a tagged verifier with its own fixed list of plugin families."""
    src = (Path(__file__).resolve().parents[1] / "tools/crucible_cli/bundle.py").read_text()
    src, count = re.subn(r"^FAMILIES = .+$", f"FAMILIES = {families!r}", src, flags=re.M)
    assert count == 1
    return src


def write_bundle(folder, tag, commit, server=b"server", *, change=None, plugins=PLUGINS, **fields):
    payload = {"crucible": server, **{name: name.encode() for name in plugins}}
    members = {k: {"sha256": hashlib.sha256(v).hexdigest(), "size": len(v)} for k, v in payload.items()}
    build_info = {
        "commit": commit,
        "dirty": "0",
        "binary_sha256": members["libcrucible_flashnext.so"]["sha256"],
    }
    manifest = {
        "schema_version": 2, "tag": tag, "commit": commit, "arch": "gfx1151", "rocm_series": "10.2",
        "glibc_floor": "2.1", "glibcxx_floor": "3.4", "needs_extra": [], "rocm_needs": [], "build_info": build_info,
        "members": members,
        **fields,
    }
    entries = [(tarfile.TarInfo(k), v) for k, v in sorted(payload.items())]
    if change:
        change(entries, manifest)
    entries.append((tarfile.TarInfo("manifest.json"), json.dumps(manifest).encode()))
    path = folder / (STEM.format(tag=tag) + ".gz")
    with tarfile.open(path, "w:gz", format=tarfile.USTAR_FORMAT) as archive:
        for member, data in entries:
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "SHA256SUMS").write_text(f"{digest}  {path.name}\n")
    return path
