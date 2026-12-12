#!/usr/bin/env python3
"""The release engine: list the libraries it needs, and make the three files of a release.

  release_engine.py needs   --binary ENGINE [--rocm-path DIR] [--libdir DIR]... [--allow-incomplete] [--json]
  release_engine.py release --binary ENGINE --tag vX.Y.Z --commit SHA --out NEWDIR [--rocm-path DIR] [--libdir DIR]...
  release_engine.py stamp begin|end --binary ENGINE [--repo DIR]
  release_engine.py defaults
  release_engine.py lib-settings --out FILE --cxx=CXX --xgr-defines=DEFINES --xgr-includes=INCLUDES

`needs` walks the library list of the engine (readelf, no program is run). It prints two lists of libraries that are
not part of ROCm and not part of the base system (libc, libm, libstdc++, libgcc_s):
  external       the libraries that the engine itself names (its own NEEDED list). Install.sh requires them on the target.
  rocm_external  the libraries that ROCm libraries of the BUILD host need, for example fmt 12 and glog 2 from the
                 packaging of one distribution. Information only: the ROCm of the target brings its own, and the real
                 ldd of the engine on the target decides. Install.sh never requires them.
It also prints the lowest glibc and libstdc++ version that the engine needs.

`release` writes three files to a new folder; upload them with the tag:
  crucible-engine-TAG-gfx1151-rocm10.2-linux-x86_64.gz      the engine, gzip, no name or time inside (reproducible)
  crucible-engine-TAG-gfx1151-rocm10.2-linux-x86_64.needs   the manifest: tag, commit, sha256 of the engine, version floors,
                                                          `need` lines (required) and `rocm_external` lines (information)
  SHA256SUMS                                              sha256 of the two files above
`stamp` is the build-info of an engine build (the Makefile runs it before and after the compile). `begin` removes the
old ENGINE.build-info and notes the commit and whether the tree has local changes. `end` writes ENGINE.build-info: the
commit, dirty 0 or 1 (1 also when the commit or the tree changed during the compile), and the sha256 of ENGINE.
`defaults` prints the default compile settings as build-info lines (`NAME VALUE`), for a tool that writes a build-info itself.
`lib-settings` writes the settings of the static constraint library (the compiler, its path and version, XGR_DEFINES, XGR_INCLUDES)
to FILE, and leaves FILE as it is when the text is the same. The library objects depend on FILE (Makefile CONSTRAINT_SETTINGS), so
a build with another compiler or other settings compiles them again, and the engine build-info names the settings of its library.
`release` refuses an engine with no build-info, with another hash, with another commit than --commit, or built from a
dirty tree. So an old binary that a killed compiler left in place cannot be shipped.
It refuses to run when TAG is not the version in VERSION and the PIN_TAG in install.sh, so a release cannot ship
an installer that points at another tag.

Exit codes: 0 done, 2 a refusal (the text says why). Standard library only; needs readelf from binutils.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = "gfx1151"
ROCM_SERIES = "10.2"
FORMAT = 1
BASE = frozenset({"libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1", "libdl.so.2", "libpthread.so.0", "librt.so.1",
                  "libutil.so.1", "ld-linux-x86-64.so.2", "linux-vdso.so.1"})
ROCM_NAME = re.compile(r"^lib(amdhip|amd_comgr|hsa-runtime|hsakmt|hip|roc|rccl|miopen|migraphx)")
SYSTEM_DIRS = ("/usr/lib", "/usr/lib64", "/lib64", "/lib", "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu")
TAG_RE = re.compile(r"^v\d+\.\d+\.\d+$")
SERIES_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
# The compile settings of the release engine: the defaults of the Makefile. `make HIPFLAGS=... build/engine/crucible` writes
# the settings that it used to the build-info, and `release` refuses an engine that was built with other ones. LDLIBS is the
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
    for key, pat in (("glibc_min", r"\bGLIBC_(\d+(?:\.\d+)+)"), ("glibcxx_min", r"\bGLIBCXX_(\d+(?:\.\d+)+)")):
        found = re.findall(pat, text)
        out[key] = ".".join(str(x) for x in max(_vkey(v) for v in found)) if found else ""
    return out


def _ldconfig_paths():
    exe = shutil.which("ldconfig") or next((p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig") if os.access(p, os.X_OK)), None)
    found = {}
    if exe:
        res = subprocess.run([exe, "-p"], capture_output=True, text=True)
        for m in re.finditer(r"^\s*(\S+) \(.*\) => (\S+)$", res.stdout, re.M):
            found.setdefault(m.group(1), m.group(2))
    return found


def needs(binary, rocm_path, libdirs=(), allow_incomplete=False):
    """Walk the libraries. Returns a dict with external (name -> "the engine": the engine names it itself), rocm_external
    (name -> the ROCm libraries of the build host that need it), rocm, unresolved, floors."""
    binary = Path(binary)
    rocm = Path(rocm_path).resolve() if rocm_path else None
    first = [Path(p) for p in libdirs] + ([rocm / "lib", rocm / "lib64"] if rocm else [])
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
    pending = _info_path(args.binary, ".pending")
    _info_path(args.binary).unlink(missing_ok=True)
    if args.phase == "begin":
        commit, dirty = _git_state(args.repo)
        pending.write_text(f"commit {commit}\ndirty {int(dirty)}\n")
        return 0
    if not pending.is_file():
        raise Refusal(f"no {pending.name} next to the binary: `stamp begin` did not run before the build.")
    if not Path(args.binary).is_file() or Path(args.binary).stat().st_size == 0:
        raise Refusal(f"no binary at {args.binary}: the compiler wrote none.")
    before = dict(line.split(" ", 1) for line in pending.read_text().splitlines())
    commit, dirty = _git_state(args.repo)
    changed = commit != before.get("commit") or dirty or before.get("dirty") != "0"
    text = f"commit {before.get('commit', 'none')}\ndirty {int(changed)}\nbinary_sha256 {_sha256(args.binary)}\n"
    if args.hipcc is not None:  # the Makefile passes the compile settings and the compiler
        value = lambda name: getattr(args, name) if name in MAKE_FLAGS else os.environ.get(FLAG_NAMES[name], "")  # noqa: E731
        text += "".join(f"{name} {_words(value(name))}\n" for name in DEFAULT_FLAGS)
        text += f"hipcc_version {compiler_version(args.hipcc)}\n"
        text += "".join(f"{name} {value}\n" for name, value in host_compiler(args.cxx).items())
    _info_path(args.binary).write_text(text)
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
    check_flags(info, info_file.name)
    if info.get("commit") != commit:
        raise Refusal(f"The engine was built from another commit ({info.get('commit', 'none')[:12]}), not {commit[:12]}. "
                      "Delete the engine and run `make release-engine` again.")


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
    rocm_info = Path(args.rocm_path) / ".info/version"
    if rocm_info.is_file() and not rocm_info.read_text().strip().startswith(ROCM_SERIES):
        raise Refusal(f"ROCm in {args.rocm_path} is {rocm_info.read_text().strip()}. The release engine is built for ROCm {ROCM_SERIES}.")
    compat_raw = getattr(args, "compat_series", None) or []
    compat_series = []
    for raw_s in compat_raw:
        if not SERIES_RE.fullmatch(raw_s):
            raise Refusal(f"--compat-series must look like 7.2 or 10.1, not {raw_s!r}.")
        if raw_s == ROCM_SERIES:
            raise Refusal(f"--compat-series {raw_s!r} equals the primary ROCm series {ROCM_SERIES!r}.")
        if raw_s not in compat_series:
            compat_series.append(raw_s)
    out = Path(args.out)
    if out.exists():
        raise Refusal(f"{out} exists. Give a new folder.")
    check_build_info(args.binary, args.build_info or _info_path(args.binary), args.commit)
    data = needs(args.binary, args.rocm_path, args.libdir, args.allow_incomplete)
    qwen4_bin = getattr(args, "qwen4_binary", None)
    server_bin = getattr(args, "server_binary", None)
    fn_plugin = getattr(args, "flashnext_plugin", None)
    q4_plugin = getattr(args, "qwen4_plugin", None)
    g5_plugin = getattr(args, "glm5next_plugin", None)
    i2_plugin = getattr(args, "inkling2_plugin", None)
    # (path, name template with {series}, manifest sha key, series_scoped)
    extra_specs = [
        (qwen4_bin, f"crucible-qwen4-{args.tag}-{ARCH}-rocm{{series}}-linux-x86_64.gz", "qwen4_binary_sha256", True),
        (server_bin, f"crucible-{args.tag}-linux-x86_64.gz", "server_binary_sha256", False),
        (fn_plugin, f"libcrucible_flashnext-{args.tag}-{ARCH}-rocm{{series}}-linux-x86_64.so.gz", "flashnext_plugin_sha256", True),
        (q4_plugin, f"libcrucible_qwen4-{args.tag}-{ARCH}-rocm{{series}}-linux-x86_64.so.gz", "qwen4_plugin_sha256", True),
        (g5_plugin, f"libcrucible_glm5next-{args.tag}-{ARCH}-rocm{{series}}-linux-x86_64.so.gz", "glm5next_plugin_sha256", True),
        (i2_plugin, f"libcrucible_inkling2-{args.tag}-{ARCH}-rocm{{series}}-linux-x86_64.so.gz", "inkling2_plugin_sha256", True),
    ]
    for extra_path, _, _, _ in extra_specs:
        if extra_path is None:
            continue
        extra_data = needs(extra_path, args.rocm_path, args.libdir, args.allow_incomplete)
        for key in ("external", "rocm_external"):
            for lib, parents in extra_data[key].items():
                data[key][lib] = sorted(set(data[key].get(lib, [])) | set(parents))
        for key in ("glibc_min", "glibcxx_min"):
            vals = [v for v in (data[key], extra_data[key]) if v]
            data[key] = max(vals, key=_vkey) if vals else ""
    for lib in data["external"]:
        data["rocm_external"].pop(lib, None)
    stem = f"crucible-engine-{args.tag}-{ARCH}-rocm{ROCM_SERIES}-linux-x86_64"
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".release-", dir=out.parent))
    try:
        engine_sha = _sha256(args.binary)
        gz = work / f"{stem}.gz"
        with open(args.binary, "rb") as src, open(gz, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        extra_shas = {}
        extra_primary_gz = {}
        asset_names = [gz.name, f"{stem}.needs"]
        for extra_path, name_tpl, man_key, _ in extra_specs:
            if extra_path is None:
                continue
            gz_name = name_tpl.format(series=ROCM_SERIES)
            extra_gz = work / gz_name
            with open(extra_path, "rb") as src, open(extra_gz, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            extra_shas[man_key] = _sha256(extra_path)
            extra_primary_gz[man_key] = extra_gz
            asset_names.append(extra_gz.name)

        def write_needs(series_name):
            s_stem = f"crucible-engine-{args.tag}-{ARCH}-rocm{series_name}-linux-x86_64"
            lines = ["format %d" % FORMAT, f"tag {args.tag}", f"commit {args.commit}", f"arch {ARCH}", f"rocm {series_name}",
                     f"binary_sha256 {engine_sha}", f"glibc_min {data['glibc_min']}", f"glibcxx_min {data['glibcxx_min']}"]
            for extra_path, _, man_key, _ in extra_specs:
                if extra_path is not None:
                    lines.append(f"{man_key} {extra_shas[man_key]}")
            lines += [f"need {n}" for n in sorted(data["external"])]
            lines += [f"rocm_external {n}" for n in sorted(data["rocm_external"])]
            (work / f"{s_stem}.needs").write_text("\n".join(lines) + "\n")
            return f"{s_stem}.needs"

        write_needs(ROCM_SERIES)
        for compat in compat_series:
            c_stem = f"crucible-engine-{args.tag}-{ARCH}-rocm{compat}-linux-x86_64"
            c_gz = work / f"{c_stem}.gz"
            shutil.copyfile(gz, c_gz)
            asset_names.append(c_gz.name)
            for extra_path, name_tpl, man_key, series_scoped in extra_specs:
                if extra_path is None or not series_scoped:
                    continue
                c_extra = work / name_tpl.format(series=compat)
                shutil.copyfile(extra_primary_gz[man_key], c_extra)
                asset_names.append(c_extra.name)
            asset_names.append(write_needs(compat))
        sums = [f"{_sha256(work / n)}  {n}" for n in sorted(asset_names)]
        (work / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        for p in work.iterdir():
            p.chmod(0o644)
        work.chmod(0o755)
        work.rename(out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    print(f"Wrote {out}: {', '.join(sorted(asset_names))}, SHA256SUMS")
    print(f"Libraries the engine needs besides ROCm and the base system: {', '.join(data['external']) or 'none'}")
    print(f"Libraries that ROCm of this build host needs (information only): {', '.join(data['rocm_external']) or 'none'}")
    print(f"Lowest glibc {data['glibc_min']}, lowest GLIBCXX {data['glibcxx_min']}")
    print(f"Next: upload the {len(asset_names) + 1} files to the release of the tag. Users can pin this hash with CRUCIBLE_SUMS_SHA256:")
    print(f"  sha256sum {out}/SHA256SUMS")
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--binary", required=True, type=Path)
        p.add_argument("--rocm-path", default=os.environ.get("ROCM_PATH", "/opt/rocm"))
        p.add_argument("--libdir", action="append", default=[], help="a folder with more libraries (searched before ROCm)")
        p.add_argument("--allow-incomplete", action="store_true", help="go on when a ROCm library is not found (a check only)")

    n = sub.add_parser("needs", help="list the libraries of the engine")
    common(n)
    n.add_argument("--json", action="store_true")
    r = sub.add_parser("release", help="write the release files")
    common(r)
    r.add_argument("--tag", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--version-file", type=Path, default=ROOT / "VERSION")
    r.add_argument("--install-sh", type=Path, default=ROOT / "install.sh")
    r.add_argument("--build-info", type=Path, help="default: ENGINE.build-info")
    r.add_argument("--qwen4-binary", type=Path, help="optional Qwen4 engine binary to ship alongside crucible")
    r.add_argument("--server-binary", type=Path, help="optional unified zero-Python Rust crucible binary (build/crucible)")
    r.add_argument("--flashnext-plugin", type=Path, help="optional libcrucible_flashnext.so plugin")
    r.add_argument("--qwen4-plugin", type=Path, help="optional libcrucible_qwen4.so plugin")
    r.add_argument("--glm5next-plugin", type=Path, help="optional libcrucible_glm5next.so plugin")
    r.add_argument("--inkling2-plugin", type=Path, help="optional libcrucible_inkling2.so plugin")
    r.add_argument("--compat-series", action="append", default=[],
                   help="optional extra ROCm series alias (e.g. 7.2) emitted alongside primary rocm10.2 for older updaters")
    st = sub.add_parser("stamp", help="write the build-info of an engine build (the Makefile calls this)")
    st.add_argument("phase", choices=("begin", "end"))
    st.add_argument("--binary", required=True, type=Path)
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
    except Refusal as exc:
        print(f"release_engine: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"release_engine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
