#!/usr/bin/env python3
"""Inspect ELF dependencies, record build provenance and package the unified Linux release.

Run stamp begin and end around the server and plugin builds. Release checks the server
and all eight plugin stamps, enforces ROCm 10.2 metadata and portable ELF ceilings with
readelf, and writes a reproducible USTAR archive and SHA256SUMS to a new folder. See
release --help for the required files.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = "gfx1151"
ROCM_SERIES = "10.2"
MAX_GLIBC = (2, 36)
MAX_GLIBCXX = (3, 4, 30)
MAX_CXXABI = (1, 3, 13)
FAMILIES = ("deepseekv41", "flashnext", "glm5next", "hy4flash", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
BASE = frozenset({"libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1", "libdl.so.2", "libpthread.so.0", "librt.so.1",
                  "libutil.so.1", "ld-linux-x86-64.so.2", "linux-vdso.so.1"})
ROCM_NAME = re.compile(r"^lib(amdhip|amd_comgr|hsa-runtime|hsakmt|hip|roc|rccl|miopen|migraphx)")
SYSTEM_DIRS = ("/usr/lib", "/usr/lib64", "/lib64", "/lib", "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu")
TAG_RE = re.compile(r"^v\d+\.\d+\.\d+$")
# The compile settings of the standalone engine come from the Makefile. `make HIPFLAGS=... build/engine/crucible` writes
# the settings to the build-info file. Check these only for builds that use the Make recipe. LDLIBS is the
# value of the engine target: the Makefile adds ADDON_LDLIBS and CONSTRAINT_LDLIBS (the static addon and structured-output
# libraries) to it.
# tests/test_release_engine_defaults.py runs the stamp line of the real engine recipe (make -n) against these values.
# CXX, XGR_DEFINES and XGR_INCLUDES build the static constraint library that links into the engine (Makefile XGR_DEFINES).
ENGINE_LDLIBS = "-pthread -Wl,-Lbuild/engine/runtime/,-lcrucible_addon -Wl,-Lbuild/third_party/,-lcrucible_constraint"
XGR_DEFINES = "-DXGRAMMAR_ENABLE_CPPTRACE=0 -DXGRAMMAR_LOG_CUSTOMIZE=1"
XGR_INCLUDES = ("-Ithird_party/xgrammar/include -isystem third_party/xgrammar/3rdparty/picojson "
                "-isystem third_party/xgrammar/3rdparty/dlpack/include")
DEFAULT_FLAGS = {"gpu_arch": "gfx1151", "hipflags": "-O3", "cppflags": "", "ldflags": "", "ldlibs": ENGINE_LDLIBS, "rocm_path": "/opt/rocm",
                 "hipcc_compile_flags_append": "", "hipcc_link_flags_append": "",
                 "hip_clang_path": "", "hip_device_lib_path": "",
                 "cxx": "g++", "xgr_defines": XGR_DEFINES, "xgr_includes": XGR_INCLUDES}
FLAG_NAMES = {"gpu_arch": "GPU_ARCH", "hipflags": "HIPFLAGS", "cppflags": "CPPFLAGS", "ldflags": "LDFLAGS", "ldlibs": "LDLIBS", "rocm_path": "ROCM_PATH",
              "hipcc_compile_flags_append": "HIPCC_COMPILE_FLAGS_APPEND", "hipcc_link_flags_append": "HIPCC_LINK_FLAGS_APPEND",
              "hip_clang_path": "HIP_CLANG_PATH", "hip_device_lib_path": "HIP_DEVICE_LIB_PATH",
              "cxx": "CXX", "xgr_defines": "XGR_DEFINES", "xgr_includes": "XGR_INCLUDES"}
# The settings that the Makefile passes to `stamp end`. The other ones are environment variables that hipcc reads (they change
# the code or the compiler without a word on the make line), so `stamp end` reads them from its own environment, which is the one
# of the compile step.
MAKE_FLAGS = ("gpu_arch", "hipflags", "cppflags", "ldflags", "ldlibs", "rocm_path", "cxx", "xgr_defines", "xgr_includes")
LIB_FLAGS = ("cxx", "xgr_defines", "xgr_includes")


class Refusal(Exception):
    pass


def _readelf(*args):
    exe = shutil.which("readelf")
    if exe is None:
        raise Refusal("readelf is not installed (package binutils).")
    return subprocess.run([exe, *args], capture_output=True, text=True)


def _vkey(text):
    return tuple(int(x) for x in text.split("."))


def elf_info(path):
    """(needed names, rpath folders) of one ELF file. Refuses a file that is not a 64-bit x86-64 ELF."""
    head = _readelf("-h", str(path))
    if head.returncode != 0 or "ELF64" not in head.stdout or "X86-64" not in head.stdout:
        raise Refusal(f"{path} is not a 64-bit x86-64 ELF file.")
    dyn = _readelf("-d", "-W", str(path)).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dyn)
    rpath = []
    for m in re.finditer(r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]", dyn):
        rpath += [p.replace("$ORIGIN", str(Path(path).resolve().parent)) for p in m.group(1).split(":") if p]
    return needed, rpath


def version_floors(path):
    text = _readelf("-V", "-W", str(path)).stdout
    out = {}
    for key, pat in (
        ("glibc_min", r"\bGLIBC_(\d+(?:\.\d+)+)"),
        ("glibcxx_min", r"\bGLIBCXX_(\d+(?:\.\d+)+)"),
        ("cxxabi_min", r"\bCXXABI_(\d+(?:\.\d+)+)"),
    ):
        found = re.findall(pat, text)
        out[key] = ".".join(str(x) for x in max(_vkey(v) for v in found)) if found else ""
    out["forbidden_glibc"] = sorted(set(re.findall(r"\bGLIBC_(?:PRIVATE|[3-9]\.\d+)\b", text)))
    return out


def check_elf_ceilings(label, floors):
    """Enforce Debian 12 portable ceilings matching tools/m3c_link_gate.sh."""
    bad_priv = floors.get("forbidden_glibc") or []
    if bad_priv:
        raise Refusal(f"{label} references forbidden GLIBC version(s): {', '.join(bad_priv)}.")
    for key, limit, title in (
        ("glibc_min", MAX_GLIBC, "GLIBC"),
        ("glibcxx_min", MAX_GLIBCXX, "GLIBCXX"),
        ("cxxabi_min", MAX_CXXABI, "CXXABI"),
    ):
        val = floors.get(key) or ""
        if val and _vkey(val) > limit:
            lim_s = ".".join(str(x) for x in limit)
            raise Refusal(f"{label} requires {title} {val}, above the release ceiling {lim_s}.")


def _find_rocm_version_file(rocm_path):
    root = Path(rocm_path)
    direct = root / ".info/version"
    if direct.is_file():
        return direct
    series = root / f"core-{ROCM_SERIES}/.info/version"
    if series.is_file():
        return series
    candidates = sorted(p for p in root.glob("core-*/.info/version") if p.is_file())
    return candidates[-1] if candidates else None


def check_rocm_version(rocm_path):
    rocm_info = _find_rocm_version_file(rocm_path)
    if rocm_info is None:
        raise Refusal(
            f"ROCm version metadata is missing under {rocm_path} "
            f"(expected .info/version or core-{ROCM_SERIES}/.info/version). "
            f"The release engine is built for ROCm {ROCM_SERIES}."
        )
    rocm_ver = rocm_info.read_text().strip()
    if not re.match(re.escape(ROCM_SERIES) + r"(?:[.-]|$)", rocm_ver):
        raise Refusal(f"ROCm in {rocm_path} is {rocm_ver}. The release engine is built for ROCm {ROCM_SERIES}.")


def _ldconfig_paths():
    exe = shutil.which("ldconfig") or next((p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig") if os.access(p, os.X_OK)), None)
    found = {}
    if exe:
        res = subprocess.run([exe, "-p"], capture_output=True, text=True)
        for m in re.finditer(r"^\s*(\S+) \(.*\) => (\S+)$", res.stdout, re.M):
            found.setdefault(m.group(1), m.group(2))
    return found


def _rocm_lib_dirs(rocm):
    dirs = [rocm / "lib", rocm / "lib64"]
    preferred = rocm / f"core-{ROCM_SERIES}/lib"
    if preferred.is_dir():
        dirs.append(preferred)
    for cand in sorted(rocm.glob("core-*/lib")):
        if cand.is_dir() and cand != preferred:
            dirs.append(cand)
    return dirs


def needs(binary, rocm_path, libdirs=(), allow_incomplete=False):
    """Walk the libraries. Returns a dict with external (name -> "the engine": the engine names it itself), rocm_external
    (name -> the ROCm libraries of the build host that need it), rocm, unresolved, floors."""
    binary = Path(binary)
    rocm = Path(rocm_path).resolve() if rocm_path else None
    rocm_dirs = _rocm_lib_dirs(rocm) if rocm else []
    first = [Path(p) for p in libdirs] + rocm_dirs
    system = _ldconfig_paths()

    def find(name, rpath):
        for d in [*rpath, *first, *(Path(x) for x in SYSTEM_DIRS)]:
            cand = Path(d) / name
            if cand.is_file():
                return cand
        hit = system.get(name)
        return Path(hit) if hit and Path(hit).is_file() else None

    names, rpath = elf_info(binary)
    external, rocm_libs, unresolved = {}, [], []
    seen = set()
    queue = [(n, rpath, "the engine") for n in names]
    while queue:
        name, rp, parent = queue.pop(0)
        if name in seen:
            if name in external and parent not in external[name]:
                external[name].append(parent)
            continue
        seen.add(name)
        if name in BASE:
            continue
        path = find(name, rp)
        in_rocm = bool(ROCM_NAME.match(name)) or (path is not None and rocm is not None and rocm in path.resolve().parents)
        if in_rocm:
            rocm_libs.append(name)
            if path is None:
                unresolved.append(name)
                continue
            sub_names, sub_rpath = elf_info(path)
            queue += [(n, sub_rpath + rp, name) for n in sub_names]
        else:
            external[name] = [parent]
    if unresolved and not allow_incomplete:
        raise Refusal("The list is incomplete: these ROCm libraries were not found: " + ", ".join(sorted(unresolved))
                      + ". Their own libraries (for example fmt) cannot be listed. Point --rocm-path at a complete ROCm, "
                      "or add the folder that holds them with --libdir DIR, or use --allow-incomplete for a check only.")
    # A library that the engine names itself is required on the target. A library that only a ROCm library of the build host
    # needs is not: the ROCm of the target has its own list (AMD packages for Ubuntu need no fmt and no glog).
    direct = {k: sorted(set(v)) for k, v in sorted(external.items()) if "the engine" in v}
    via_rocm = {k: sorted(set(v)) for k, v in sorted(external.items()) if "the engine" not in v}
    return {"external": direct, "rocm_external": via_rocm, "rocm": sorted(rocm_libs),
            "unresolved": sorted(unresolved), **version_floors(binary)}


def cmd_needs(args):
    data = needs(args.binary, args.rocm_path, args.libdir, args.allow_incomplete)
    if data["unresolved"]:
        print("warning: the list is incomplete: not found: " + ", ".join(data["unresolved"]), file=sys.stderr)
    if args.json:
        print(json.dumps({**data, "external": list(data["external"]), "rocm_external": list(data["rocm_external"])}, indent=2))
        return 0
    print(f"Libraries that the engine itself needs, outside ROCm and the base system ({len(data['external'])}); install.sh requires them:")
    for name, parents in data["external"].items():
        print(f"  {name:<24} needed by {', '.join(parents)}")
    print(f"Libraries that ROCm of this build host needs ({len(data['rocm_external'])}); information only, install.sh does not require them:")
    for name, parents in data["rocm_external"].items():
        print(f"  {name:<24} needed by {', '.join(parents)}")
    print(f"ROCm libraries seen: {', '.join(data['rocm']) or 'none'}")
    print(f"Lowest glibc: {data['glibc_min'] or 'none'}    Lowest libstdc++ (GLIBCXX): {data['glibcxx_min'] or 'none'}")
    return 0


def _pin_tag(install_sh):
    m = re.search(r'^PIN_TAG="([^"]*)"', Path(install_sh).read_text(), re.M)
    return m.group(1) if m else ""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_state(repo):
    """(HEAD commit or 'none', True when tracked files have local changes or git cannot tell)."""
    git = shutil.which("git")
    if git is None:
        return "none", True
    head = subprocess.run([git, "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run([git, "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    commit = head.stdout.strip()
    if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", commit) or status.returncode != 0:
        return "none", True
    return commit, bool(status.stdout.strip())


def _info_path(binary, suffix=""):
    return Path(str(binary) + ".build-info" + suffix)


def _words(text):
    return " ".join((text or "").split())


def compiler_version(command):
    """The first line of `COMMAND --version`, or "unknown" when it cannot run. COMMAND is the HIPCC (or CXX) word of the Makefile."""
    try:
        run = subprocess.run([*shlex.split(command), "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "unknown"
    lines = [line.strip() for line in (run.stdout + run.stderr).splitlines() if line.strip()]
    return _words(lines[0]) if run.returncode == 0 and lines else "unknown"


def host_compiler(cxx):
    """Information lines (not checked) on the host compiler of the constraint library: the file that CXX runs, and its version."""
    try:
        path = shutil.which(shlex.split(cxx)[0]) if cxx.strip() else None
    except ValueError:
        path = None
    return {"cxx_path": path or "unknown", "cxx_version": compiler_version(cxx) if cxx.strip() else "unknown"}


def lib_settings_text(cxx, xgr_defines, xgr_includes):
    """The settings of the static constraint library as build-info lines (the Makefile CONSTRAINT_SETTINGS file)."""
    values = {"cxx": cxx, "xgr_defines": xgr_defines, "xgr_includes": xgr_includes, **host_compiler(cxx)}
    return "".join(f"{name} {_words(value)}\n" for name, value in values.items())


def cmd_lib_settings(args):
    text = lib_settings_text(args.cxx, args.xgr_defines, args.xgr_includes)
    if args.out.is_file() and args.out.read_text() == text:
        return 0  # the same settings: the old mtime stays, so make compiles nothing
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(args.out)
    return 0


def cmd_stamp(args):
    binary = args.plugin or args.server or args.binary
    pending = _info_path(binary, ".pending")
    _info_path(binary).unlink(missing_ok=True)
    if args.phase == "begin":
        commit, dirty = _git_state(args.repo)
        pending.write_text(f"commit {commit}\ndirty {int(dirty)}\n")
        return 0
    if not pending.is_file():
        raise Refusal(f"no {pending.name} next to the binary: `stamp begin` did not run before the build.")
    if not binary.is_file() or binary.stat().st_size == 0:
        raise Refusal(f"no binary at {binary}: the compiler wrote none.")
    before = dict(line.split(" ", 1) for line in pending.read_text().splitlines())
    commit, dirty = _git_state(args.repo)
    changed = commit != before.get("commit") or dirty or before.get("dirty") != "0"
    text = f"commit {before.get('commit', 'none')}\ndirty {int(changed)}\nbinary_sha256 {_sha256(binary)}\n"
    if args.plugin:
        text += "kind plugin\n"
    elif args.server:
        text += "kind server\n"
    if args.hipcc is not None:  # the Makefile passes the compile settings and the compiler
        value = lambda name: getattr(args, name) if name in MAKE_FLAGS else os.environ.get(FLAG_NAMES[name], "")  # noqa: E731
        text += "".join(f"{name} {_words(value(name))}\n" for name in DEFAULT_FLAGS)
        text += f"hipcc_version {compiler_version(args.hipcc)}\n"
        text += "".join(f"{name} {value}\n" for name, value in host_compiler(args.cxx).items())
    _info_path(binary).write_text(text)
    pending.unlink()
    return 0


def check_flags(info, name_of_file):
    """Refuse a build-info (as a dict) that lacks a compile setting, shows a non-default one or an unknown compiler."""
    for name, default in DEFAULT_FLAGS.items():
        if name not in info:
            raise Refusal(f"The build-info {name_of_file} has no value for {FLAG_NAMES[name]}, so it is not proven that the engine was built "
                          "with the default settings. Delete the engine and run `make release-engine` again.")
        if _words(info[name]) != default:
            raise Refusal(f"The engine was built with {FLAG_NAMES[name]}={info[name]!r}, and the release engine uses {default!r}. "
                          "Delete the engine and build it again without that setting.")
    version = info.get("hipcc_version", "").strip()
    if not version or version == "unknown":
        raise Refusal(f"The build-info {name_of_file} does not name the compiler version (the compiler could not run `--version`). "
                      "Fix the compiler, delete the engine and build it again.")


def check_build_info(binary, info_file, commit):
    """Refuse a binary that is not the clean build of `commit` (the file that `stamp end` wrote)."""
    info_file = Path(info_file)
    if not info_file.is_file():
        raise Refusal(f"There is no build-info file {info_file.name} next to the engine, so it is not proven that this engine was built "
                      "from this commit. Delete the engine and run `make release-engine` again to build it.")
    info = {line.partition(" ")[0]: line.partition(" ")[2] for line in info_file.read_text().splitlines()}
    if info.get("binary_sha256") != _sha256(binary):
        raise Refusal(f"The build-info {info_file.name} does not match the binary (the binary changed after the build, "
                      "or an old binary stayed in place). Delete the engine and run `make release-engine` again.")
    if info.get("dirty") != "0":
        raise Refusal("The engine was built from a tree with local changes. Commit them, delete the engine and build it again.")
    # The CMake plugin and containerized Rust server builds do not use the standalone Make engine recipe.
    if info.get("kind") not in ("plugin", "server") or "hipcc_version" in info or DEFAULT_FLAGS.keys() & info.keys():
        check_flags(info, info_file.name)
    if info.get("commit") != commit:
        raise Refusal(f"The engine was built from another commit ({info.get('commit', 'none')[:12]}), not {commit[:12]}. "
                      "Delete the engine and run `make release-engine` again.")
    # Exclude host paths and arbitrary environment values from the public manifest.
    return {k: info[k] for k in ("commit", "dirty", "binary_sha256", "hipcc_version", "gpu_arch") if k in info}


def check_server_commit(binary, commit):
    """Refuse a server that cannot name its commit: GET /v1/identity gives null on a machine without the checkout."""
    if commit.encode() not in Path(binary).read_bytes():
        raise Refusal(f"The server {binary} does not hold the commit {commit[:12]}. Build it with CRUCIBLE_GIT_SHA set to this "
                      "commit (tools/build_release_server.sh or `make release-engine`).")


def release_manifest(args, paths):
    info = None
    for name, path in paths.items():
        info_file = args.build_info if (name == "libcrucible_flashnext.so" and args.build_info) else _info_path(path)
        checked = check_build_info(path, info_file, args.commit)
        if name == "libcrucible_flashnext.so":
            info = checked
    check_rocm_version(args.rocm_path)
    deps = []
    for name, path in paths.items():
        _, rpath = elf_info(path)
        if rpath:
            raise Refusal(f"{name} embeds RPATH/RUNPATH ({':'.join(rpath)}); strip it before release.")
        data = needs(path, args.rocm_path, args.libdir)
        check_elf_ceilings(name, data)
        deps.append(data)
    direct = {name for data in deps for name in data["external"]}
    if direct:
        raise Refusal(
            "Release binaries have forbidden extra shared library dependencies: " + ", ".join(sorted(direct)) + "."
        )
    indirect = {name for data in deps for name in data["rocm_external"]}

    def floor(key):
        return max((d[key] for d in deps if d[key]), key=_vkey, default="")

    members = {name: {"sha256": _sha256(path), "size": path.stat().st_size} for name, path in paths.items()}
    if members["libcrucible_flashnext.so"]["sha256"] != info["binary_sha256"]:
        raise Refusal("The FlashNext plugin changed during packaging.")
    return {"schema_version": 2, "tag": args.tag, "commit": args.commit, "arch": ARCH, "rocm_series": ROCM_SERIES,
            "glibc_floor": floor("glibc_min"), "glibcxx_floor": floor("glibcxx_min"), "needs_extra": sorted(direct),
            "rocm_needs": sorted(indirect - direct), "build_info": info, "members": members}


def write_archive(path, paths, manifest):
    data = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name in sorted(paths):
                item = tarfile.TarInfo(name)  # fixed uid, gid, names and time, independent of the build machine
                item.size = manifest["members"][name]["size"]
                item.mode = 0o755
                with paths[name].open("rb") as src:
                    archive.addfile(item, src)
            item = tarfile.TarInfo("manifest.json")
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))


def cmd_release(args):
    if not TAG_RE.fullmatch(args.tag):
        raise Refusal(f"The tag must look like v0.34.0, not {args.tag!r}.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise Refusal("The commit must be 40 lowercase hex characters (git rev-parse HEAD).")
    version = Path(args.version_file).read_text().strip()
    if version != args.tag[1:]:
        raise Refusal(f"The file VERSION says {version}, and the tag is {args.tag}. Change VERSION first.")
    pin = _pin_tag(args.install_sh)
    if pin != args.tag:
        raise Refusal(f"PIN_TAG in install.sh is {pin!r}, and the tag is {args.tag}. Change PIN_TAG first, so the installer points at this release.")
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        raise Refusal(f"{out} exists. Give a new folder.")
    paths = {"crucible": args.server_binary}
    paths.update({f"libcrucible_{f}.so": getattr(args, f"{f}_plugin") for f in FAMILIES})
    check_server_commit(args.server_binary, args.commit)
    manifest = release_manifest(args, paths)
    # Standalone stamp and needs also run in minimal source trees without the launcher.
    sys.path.insert(0, str(ROOT / "tools"))
    from crucible_cli import bundle

    out.parent.mkdir(parents=True, exist_ok=True)
    name = bundle.asset_name(args.tag)
    with tempfile.TemporaryDirectory(prefix=".release-", dir=out.parent) as tmp:
        work = Path(tmp) / "assets"
        work.mkdir()
        archive = work / name
        write_archive(archive, paths, manifest)
        bundle.verify(archive, args.tag, args.commit)
        (work / "SHA256SUMS").write_text(f"{_sha256(archive)}  {name}\n")
        for path in work.iterdir():
            path.chmod(0o644)
        work.chmod(0o755)
        work.rename(out)
    print(f"Wrote {out}: {name}, SHA256SUMS")
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--rocm-path", default=os.environ.get("ROCM_PATH", "/opt/rocm"))
        p.add_argument("--libdir", action="append", default=[], help="a folder with more libraries (searched before ROCm)")

    n = sub.add_parser("needs", help="list the libraries of the engine")
    common(n)
    n.add_argument("--binary", required=True, type=Path)
    n.add_argument("--allow-incomplete", action="store_true", help="report missing ROCm libraries without failing")
    n.add_argument("--json", action="store_true")
    r = sub.add_parser("release", help="write the release files")
    common(r)
    r.add_argument("--tag", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--version-file", type=Path, default=ROOT / "VERSION")
    r.add_argument("--install-sh", type=Path, default=ROOT / "install.sh")
    r.add_argument("--build-info", type=Path, help="default: FLASHNEXT_PLUGIN.build-info")
    r.add_argument("--server-binary", required=True, type=Path)
    for family in FAMILIES:
        r.add_argument(f"--{family}-plugin", required=True, type=Path)
    st = sub.add_parser("stamp", help="write the build-info of an engine build (the Makefile calls this)")
    st.add_argument("phase", choices=("begin", "end"))
    target = st.add_mutually_exclusive_group(required=True)
    target.add_argument("--binary", type=Path)
    target.add_argument("--plugin", type=Path)
    target.add_argument("--server", type=Path)
    st.add_argument("--repo", type=Path, default=ROOT)
    st.add_argument("--hipcc", help="phase end: the compiler command; with it the build-info also names the settings below")
    for name in MAKE_FLAGS:
        st.add_argument("--" + name.replace("_", "-"), default="", help=f"phase end: the value of {FLAG_NAMES[name]} (write --{name.replace('_', '-')}=VALUE)")
    sub.add_parser("defaults", help="print the default compile settings as build-info lines")
    ls = sub.add_parser("lib-settings", help="write the settings file of the static constraint library (the Makefile calls this)")
    ls.add_argument("--out", required=True, type=Path)
    for name in LIB_FLAGS:
        ls.add_argument("--" + name.replace("_", "-"), default="", help=f"the value of {FLAG_NAMES[name]} (write --{name.replace('_', '-')}=VALUE)")
    return ap


def cmd_defaults(args):
    sys.stdout.write("".join(f"{name} {value}\n" for name, value in DEFAULT_FLAGS.items()))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return {"needs": cmd_needs, "release": cmd_release, "stamp": cmd_stamp, "defaults": cmd_defaults,
                "lib-settings": cmd_lib_settings}[args.cmd](args)
    except (Refusal, ValueError) as exc:
        print(f"release_engine: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"release_engine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
