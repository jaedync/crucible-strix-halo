"""Small, independent USTAR fixtures for the installer, updater and version gate."""
import hashlib
import io
import json
import tarfile

STEM = "crucible-{tag}-linux-x86_64-gfx1151.tar"
PLUGINS = tuple(f"libcrucible_{family}.so" for family in ("flashnext", "qwen4", "glm5next", "inkling2"))


def write_bundle(folder, tag, commit, server=b"server", *, change=None, **fields):
    payload = {"crucible": server, **{name: name.encode() for name in PLUGINS}}
    manifest = {
        "schema_version": 2, "tag": tag, "commit": commit, "arch": "gfx1151", "rocm_series": "10.2",
        "glibc_floor": "2.1", "glibcxx_floor": "3.4", "needs_extra": [], "rocm_needs": [], "build_info": {},
        "members": {k: {"sha256": hashlib.sha256(v).hexdigest(), "size": len(v)} for k, v in payload.items()},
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
