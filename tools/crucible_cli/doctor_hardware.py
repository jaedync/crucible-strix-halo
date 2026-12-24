"""The doctor checks of the system: Linux, Python, the temp folders, ROCm, the GPU device and the build tools."""
import json
import os
import re
import stat
from pathlib import Path

from . import rocm
from .doctor_fixes import ROCM_FIX, build_tools_fix, gpu_access_fix, python_fix, rocm_runtime_fix

ROCM_VERSION = "10.2"   # minimum tested ROCm series; rocm.RECOMMENDED is the one to install
PY_MIN = (3, 12)
STEPS_ALL = ("venv", "download", "build", "start")
NOT_NEEDED = "not needed: the release engine is installed"
TEMP_ENV_VARS = ("TMPDIR", "TEMP", "TMP")


def _system_check(host, add, distro):
    """Linux and the Python version."""
    if host.platform.startswith("linux"):
        if distro.id != "linux":
            tag = f"{distro.name}, immutable OSTree" if distro.immutable else distro.name
            os_detail = f"{host.platform} ({tag})"
        else:
            os_detail = host.platform
        add("os", "Linux", "pass", os_detail)
    else:
        add("os", "Linux", "fail", f"this system is {host.platform}", "Use a Linux system on a Strix Halo machine.", STEPS_ALL)
    ver = ".".join(str(x) for x in host.py_version)
    if tuple(host.py_version[:2]) >= PY_MIN:
        add("python", "Python 3.12 or newer", "pass", ver)
    else:
        add("python", "Python 3.12 or newer", "fail", f"this Python is {ver}", python_fix(distro), STEPS_ALL)


def _safe_temp_value(val):
    """Return val directly when printable UTF-8, else an ASCII JSON string (guards surrogates and ANSI escapes)."""
    if any(0xD800 <= ord(ch) <= 0xDFFF or not ch.isprintable() for ch in val):
        return json.dumps(val, ensure_ascii=True)
    return val


def _temp_env_check(host, add):
    """Verify TMPDIR, TEMP, and TMP point to existing readable/writable directories when set."""
    title = "Temp directory environment (TMPDIR/TEMP/TMP)"
    problems = []
    bad_vars = []
    valid = []
    rwx = os.R_OK | os.W_OK | os.X_OK
    for var in TEMP_ENV_VARS:
        val = host.env.get(var)
        if not val:
            continue
        qval = json.dumps(val, ensure_ascii=True)
        path = Path(val)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            problems.append(f"{var}={qval} does not exist")
            bad_vars.append(var)
            continue
        except NotADirectoryError:
            problems.append(f"{var}={qval} is not a directory")
            bad_vars.append(var)
            continue
        except PermissionError:
            problems.append(f"{var}={qval} is not readable and writable")
            bad_vars.append(var)
            continue
        except (OSError, ValueError):
            problems.append(f"{var}={qval} is not an existing directory")
            bad_vars.append(var)
            continue
        if not stat.S_ISDIR(st.st_mode):
            problems.append(f"{var}={qval} is not a directory")
            bad_vars.append(var)
            continue
        if not host.can_access(path, rwx):
            problems.append(f"{var}={qval} is not readable and writable")
            bad_vars.append(var)
            continue
        valid.append(f"{var}={_safe_temp_value(val)}")
    if problems:
        unset_cmd = "unset " + " ".join(bad_vars)
        target = "it" if len(bad_vars) == 1 else "each variable"
        add(
            "temp-env",
            title,
            "fail",
            "; ".join(problems),
            f"ROCm/HIP fails with a misleading out-of-memory error at hipStreamCreateWithFlags when TEMP, TMP, "
            f"or TMPDIR is invalid (for example TEMP=1.0). Run '{unset_cmd}' or set {target} to an existing writable directory.",
            ("start",),
        )
    elif valid:
        add("temp-env", title, "pass", ", ".join(valid))
    else:
        add("temp-env", title, "pass", "not set (uses system /tmp)")


def _rocm_check(host, s, add, rel, distro, offer_private_runtime):
    """The HIP runtime (ROCm 10.2+ passes) and the HIP compiler."""
    hipcc = Path(host.rocm) / "bin/hipcc"
    rt = rocm.detect(host, work=s.work)
    tested = f"{rocm.RECOMMENDED}+"
    if rt.state == "none":
        add("rocm-version", "HIP runtime (ROCm)", "fail", f"no ROCm found under {host.rocm}",
            rocm_runtime_fix(rt, rel, distro, offer_private=offer_private_runtime), ("start",) if rel else ("build", "start"))
    elif rt.state in ("current", "tested"):
        where = " (private runtime in the install folder)" if rt.source == "private" else ""
        add("rocm-version", "HIP runtime (ROCm)", "pass", f"{rt.version}{where}")
    elif rt.state == "unknown":
        add("rocm-version", "HIP runtime (ROCm)", "warn", f"no version file and an unknown HIP library; tested: {tested}",
            rocm_runtime_fix(rt, rel, distro, offer_private=offer_private_runtime))
    else:
        add("rocm-version", "HIP runtime (ROCm)", "warn", f"found {rt.version}; tested: {tested}",
            rocm_runtime_fix(rt, rel, distro, offer_private=offer_private_runtime))
    if hipcc.exists():
        add("hipcc", "HIP compiler (hipcc)", "pass", str(hipcc))
    elif rel:
        add("hipcc", "HIP compiler (hipcc)", "skip", NOT_NEEDED)
    else:
        add("hipcc", "HIP compiler (hipcc)", "fail", f"{hipcc} not found", ROCM_FIX, ("build", "start"))


def _gpu_arch_check(host, add):
    """The GPU name, from rocminfo or from the kernel."""
    rocminfo = Path(host.rocm) / "bin/rocminfo"
    if not rocminfo.exists():
        names = rocm.kfd_gfx(host)  # no rocminfo: the kernel reports the GPU name too
        if "gfx1151" in names:
            add("gpu-arch", "GPU is gfx1151", "pass", "gfx1151 (from the kernel, rocminfo is not installed)")
        elif names:
            add("gpu-arch", "GPU is gfx1151", "fail", f"found {', '.join(names)}; the engine runs on gfx1151 only",
                "Use a Ryzen AI Max+ 395 machine (Radeon 8060S). Other machines are not supported.", ("start",))
        else:
            add("gpu-arch", "GPU is gfx1151", "warn", f"{rocminfo} not found and the kernel names no GPU; setup goes on")
    else:
        res = host.runner.run([str(rocminfo)])
        names = sorted(set(re.findall(r"\bgfx[0-9a-f]+\b", res.out)))
        if "gfx1151" in names:
            add("gpu-arch", "GPU is gfx1151", "pass", "gfx1151")
        elif res.rc != 0:
            add("gpu-arch", "GPU is gfx1151", "fail", f"rocminfo failed: {res.out.strip()[:200]}",
                "Check that your user can open the GPU (see gpu-access) and that ROCm is complete.", ("start",))
        else:
            add("gpu-arch", "GPU is gfx1151", "fail", f"found {', '.join(names) or 'no GPU'}; the engine runs on gfx1151 only",
                "Use a Ryzen AI Max+ 395 machine (Radeon 8060S). Other machines are not supported.", ("start",))


def _gpu_access_check(host, add, distro):
    """The GPU device files, and the rights of this user on them."""
    kfd = Path(host.dev) / "kfd"
    renders = sorted((Path(host.dev) / "dri").glob("renderD*")) if (Path(host.dev) / "dri").is_dir() else []
    rw = os.R_OK | os.W_OK
    if not kfd.exists():
        add("gpu-kfd", "GPU device /dev/kfd exists", "fail", "/dev/kfd is missing",
            "The amdgpu driver or ROCm is not complete, or the machine has just started. Check: lsmod | grep amdgpu", ("start",))
    elif host.can_access(kfd, rw) and any(host.can_access(r, rw) for r in renders):
        add("gpu-kfd", "GPU device /dev/kfd exists", "pass", "/dev/kfd")
        add("gpu-access", "User can open the GPU", "pass", "/dev/kfd and a render node")
    else:
        add("gpu-kfd", "GPU device /dev/kfd exists", "pass", "/dev/kfd")
        groups = host.groups()
        add("gpu-access", "User can open the GPU", "fail",
            f"cannot open /dev/kfd or a render node; your groups: {', '.join(dict.fromkeys(groups)) or 'none'}",
            gpu_access_fix(groups, distro),
            ("start",))


def _build_tools_check(host, add, rel, distro):
    """The tools of a source build. A release engine needs none of them but git."""
    for id_, names, level in (("tool-make", ("make",), "fail"), ("tool-cmake", ("cmake",), "fail"),
                              ("tool-cxx", ("g++", "c++", "clang++"), "warn"), ("tool-git", ("git",), "warn")):
        found = next((n for n in names if host.which(n)), None)
        title = f"{'/'.join(names)} installed"
        if found:
            add(id_, title, "pass", str(host.which(found)))
        elif rel and id_ != "tool-git":
            add(id_, title, "skip", NOT_NEEDED)
        else:
            add(id_, title, level, f"{names[0]} not found", build_tools_fix(distro),
                ("build", "start") if id_ in ("tool-make", "tool-cmake") else ())
