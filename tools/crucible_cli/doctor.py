"""./crucible doctor: every check with one PASS/FAIL/WARN/SKIP line and, for a failure, the fix as text.

The doctor only reads. It never changes the machine. A fix is a text for the user to apply.
"""
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from . import hostcheck, keyfile, machine, options, packs, rocm, service, state_root, settings as settings_mod
from .files import Sandbox
from .memfit import memory_advice
from .measured import SERVER_FLAGS

GTT_PARAMS = machine.FULL.gtt_params          # the 128 GB class: "amdgpu.gttsize=126976 ttm.pages_limit=32505856"
GTT_MIN_BYTES = machine.FULL.gtt_min_bytes    # 130 GB: the tested machine shows about 133 GB
GPU_BUSY_BYTES = 8 * 1024 ** 3        # more than this in use: another program holds the GPU memory
MEM_MIN_KB = machine.FULL_MIN_KB      # 120 GiB: the guide expects "total 120 or more" in free -g
ROCM_VERSION = "7.2.4"   # the older tested version; rocm.RECOMMENDED is the one to install
PY_MIN = (3, 12)
STEPS_ALL = ("venv", "download", "build", "start")
GB = 1_000_000_000

# Verdicts about what the state folder holds: a warning (the engine stops at start). Every other refusal fails the check,
# also "unreadable" (a parent folder or the path cannot be read: a path fault, review L4).
CONTENT_CODES = ("foreign", "contents-unreadable")



def release_engine(repo):
    """The record of a verified release engine in REPO, or None (also when release.py is not there)."""
    try:
        from .release import engine_release
    except ImportError:
        return None
    return engine_release(repo)


NOT_NEEDED = "not needed: the release engine is installed"

ROCM_FIX = (
    f"Install the current ROCm ({rocm.RECOMMENDED} tested): the HIP runtime, the HIP compiler (hipcc) and rocminfo. "
    f"ROCm {rocm.TESTED[1]} and {rocm.TESTED[2]} work too. To build the engine from source, use ROCm {rocm.RECOMMENDED} or {rocm.TESTED[2]} "
    "(see docs/QUICKSTART.md).\n"
    "Arch Linux: sudo pacman -Syu --needed base-devel git python hip-runtime-amd rocm-llvm rocminfo\n"
    "Ubuntu or Debian: follow AMD's install page for your release (https://rocm.docs.amd.com), then: sudo apt install build-essential git\n"
    "Fedora: follow AMD's install page (https://rocm.docs.amd.com), then: sudo dnf install make gcc-c++ git\n"
    "This tool does not install system packages. You run these lines yourself."
)


def boot_loader_lines(grub_update="sudo grub-mkconfig -o /boot/grub/grub.cfg"):
    """Where the kernel command line is, for each boot loader. GRUB_UPDATE is the command that writes the GRUB menu again."""
    return (
        "  - systemd-boot with entry files: the options line of your entry in /boot/loader/entries/\n"
        f"  - GRUB: GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then: {grub_update}\n"
        "  - a unified kernel image: usually /etc/kernel/cmdline, then build the image again (for example: sudo mkinitcpio -P)\n"
        "  - another boot loader: see its documentation\n"
    )


def kernel_fix(params, distro=None):
    """The fix text of the GTT check for the two kernel parameters PARAMS of this machine."""
    if distro is None or distro.id == "linux":
        return (
            f"Add these two parameters to the kernel command line, then restart: {params}\n"
            "Keep every parameter that is already there (see: cat /proc/cmdline) and do not add one twice. "
            "Where the line is depends on how your system starts:\n"
            + boot_loader_lines() +
            "Keep a working boot entry until the new one starts. A wrong command line can stop the machine from starting.\n"
            "./crucible setup shows the exact change for this machine. It applies the change with sudo only after you type yes, "
            "makes a backup first, and never restarts the machine."
        )
    parts = params.split()
    dkms_note = ("On AMD DKMS kernels, use amdttm.pages_limit instead of ttm.pages_limit if ttm.pages_limit has no effect.\n")
    if distro.immutable:
        args = " ".join(f"--append-if-missing={t}" for t in parts)
        return (
            f"Add these two parameters to the kernel command line, then restart: {params}\n"
            f"On {distro.name} (immutable OSTree), use rpm-ostree kargs instead of editing /etc/default/grub:\n"
            f"  sudo rpm-ostree kargs {args}\n"
            "  systemctl reboot\n"
            + dkms_note +
            "This tool never restarts the machine."
        )
    if distro.id == "fedora":
        how = (
            f'On Fedora, run:\n  sudo grubby --update-kernel=ALL --args="{params}"\n'
            "Or add them to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n"
            "  sudo grub2-mkconfig -o /boot/grub2/grub.cfg\n"
        )
    elif distro.id in ("ubuntu", "debian"):
        how = (
            f"On {distro.name}, add them to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n"
            "  sudo update-grub\n"
        )
    else:  # arch
        how = (
            "On Arch Linux, add them to your boot loader:\n"
            + boot_loader_lines("sudo grub-mkconfig -o /boot/grub/grub.cfg")
        )
    return (
        f"Add these two parameters to the kernel command line, then restart: {params}\n"
        + how + dkms_note +
        "Keep every parameter that is already there (see: cat /proc/cmdline) and do not add one twice.\n"
        "./crucible setup shows the exact change for this machine. It applies the change with sudo only after you type yes, "
        "makes a backup first, and never restarts the machine."
    )


KERNEL_FIX = kernel_fix(GTT_PARAMS)
# Issue 18: Ubuntu 26.04 (kernel 7.0) starts with Kexec HandOver (KHO) on, which keeps 7 to 13 GiB of memory as CMA.
CMA_WARN_KB = 1024 * 1024    # 1 GiB
# The warnings that setup and start print with their fix text.
MEMORY_WARNINGS = ("memory", "memory-available", "memory-cma", "gpu-free")
CMA_FIX = (
    "Only movable memory can use CMA memory. GPU memory and the conversation cache cannot use it. With the server "
    "option --fit auto (the default), Crucible starts a smaller layout. With --fit off, the start stops. On Ubuntu 26.04 the kernel keeps "
    "this memory for Kexec HandOver (KHO), which a normal system does not need. To make the memory usable, add kho=off "
    "to the kernel command line, then restart. Where the line is depends on how your system starts:\n"
    + boot_loader_lines("sudo update-grub") +
    "Keep every parameter that is already there. After the restart, grep CmaFree /proc/meminfo shows 0 kB. "
    "If it does not, look for a cma= parameter in /proc/cmdline: it also keeps CMA memory.")


def cma_fix(distro=None):
    """Distro-specific fix text for high CmaFree memory (kho=off)."""
    if distro is None or distro.id == "linux":
        return CMA_FIX
    head = (
        "Only movable memory can use CMA memory. GPU memory and the conversation cache cannot use it. With --fit auto "
        "(the default), Crucible starts a smaller layout. With --fit off, the start stops. Add kho=off to the kernel "
        "command line, then restart.\n"
    )
    if distro.immutable:
        how = "  sudo rpm-ostree kargs --append-if-missing=kho=off\n  systemctl reboot\n"
    elif distro.id == "fedora":
        how = '  sudo grubby --update-kernel=ALL --args="kho=off"\n'
    elif distro.id in ("ubuntu", "debian"):
        how = "Add kho=off to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then run:\n  sudo update-grub\n"
    else:
        how = boot_loader_lines("sudo grub-mkconfig -o /boot/grub/grub.cfg")
    tail = (
        "Keep every parameter that is already there. After the restart, grep CmaFree /proc/meminfo shows 0 kB. "
        "If it does not, look for a cma= parameter in /proc/cmdline: it also keeps CMA memory."
    )
    return head + how + tail


def python_fix(distro=None):
    """Distro-specific fix text when Python is older than 3.12."""
    uv_line = (
        "Or let uv install Python 3.12 without root:\n"
        "  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
        "  uv python install 3.12 && uv run --python 3.12 ./crucible setup"
    )
    base = "Install Python 3.12 or newer, then run the command with it: python3.12 ./crucible setup"
    if distro is None or distro.id == "linux":
        return base + "\n" + uv_line
    if distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), let uv manage Python 3.12 without layering host packages:\n"
            "  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "  uv python install 3.12 && uv run --python 3.12 ./crucible setup\n"
            "Or run with an installed Python 3.12 binary: python3.12 ./crucible setup"
        )
    if distro.id == "arch":
        cmd = "On Arch Linux: sudo pacman -Syu python"
    elif distro.id == "fedora":
        cmd = "On Fedora: sudo dnf install python3.12"
    else:
        cmd = f"On {distro.name}: install Python 3.12 (with python3-venv) or use uv below."
    return f"{base}\n{cmd}\n{uv_line}"


def rocm_runtime_fix(rt, rel, distro=None, offer_private=True):
    """Clear steering to the pinned private ROCm runtime in .crucible/rocm-runtime."""
    private_cmd = (
        f"Recommended: use Crucible's pinned private ROCm {rocm.RECOMMENDED} runtime "
        "(isolated in .crucible/rocm-runtime, no root, no distro ROCm package changes):\n"
        "  ./crucible setup --private-runtime yes"
    )
    if rt.state == "none":
        if not offer_private:
            return ROCM_FIX
        return private_cmd + "\nOr use a system ROCm runtime:\n" + ROCM_FIX
    why = (
        f"System ROCm {rt.version} is not a tested version (tested: {', '.join(rocm.TESTED)}). "
        "Do not replace your distro ROCm packages."
        if rt.state == "other"
        else f"System HIP libraries have an unknown ROCm version (tested: {', '.join(rocm.TESTED)}). "
             "Do not replace your distro ROCm packages."
    )
    return f"{why}\n{private_cmd}" if offer_private else why


def gpu_access_fix(groups, distro=None):
    """Distro-specific fix text when the user cannot open /dev/kfd or /dev/dri/renderD*."""
    missing = [g for g in ("render", "video") if g not in groups]
    need = " and ".join(missing) if missing else "render and video"
    base = (
        f'Add your user to the groups {need}, then log out and log in again: sudo usermod -aG render,video "$USER" '
        "(run it yourself; this tool does not use sudo). If /dev/kfd is missing, the amdgpu driver or ROCm is not complete."
    )
    if distro is not None and distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), make sure render and video exist in /etc/group first, then add your user:\n"
            "  grep -E '^(render|video):' /usr/lib/group | sudo tee -a /etc/group\n"
            '  sudo usermod -aG render,video "$USER"\n'
            "Then log out and log in again (or reboot). This tool does not use sudo."
        )
    return base


def max_map_count_fix(distro=None):
    """Copy-pasteable sysctl drop-in fix for low vm.max_map_count."""
    note = (
        f"On {distro.name} (immutable OSTree), /etc/sysctl.d persists across rpm-ostree updates.\n"
        if distro is not None and distro.immutable else ""
    )
    return (
        "Sharded checkpoints and GPU buffers create many memory maps (mmap). Raise vm.max_map_count:\n"
        f'  echo "vm.max_map_count={hostcheck.RECOMMENDED_MAX_MAP_COUNT}" | sudo tee /etc/sysctl.d/99-crucible.conf\n'
        "  sudo sysctl --system\n"
        + note +
        "Run these commands yourself; this tool does not use sudo."
    )


def build_tools_fix(distro=None):
    """Distro-specific build tool install guidance."""
    if distro is None or distro.id == "linux":
        return (
            "Install the build tools: Arch: sudo pacman -S --needed base-devel git. "
            "Ubuntu or Debian: sudo apt install build-essential git. Fedora: sudo dnf install make gcc-c++ git."
        )
    if distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), install a prebuilt release binary with install.sh instead of "
            "layering host compilers, or build inside a distrobox container."
        )
    if distro.id == "arch":
        return "On Arch Linux: sudo pacman -S --needed base-devel git"
    if distro.id in ("ubuntu", "debian"):
        return f"On {distro.name}: sudo apt install build-essential git"
    return "On Fedora: sudo dnf install make gcc-c++ git"


def engine_missing_fix(s):
    """Clear step-by-step guidance when the engine binary is missing."""
    return (
        f"The engine binary {s.engine} is missing. Choose one path:\n"
        "  1. Prebuilt release binary (recommended): install a release with install.sh, then run "
        "./crucible setup --private-runtime yes for the isolated ROCm runtime.\n"
        "  2. Local source build: run ./crucible setup (or run make with a system ROCm compiler hipcc)."
    )


def engine_results(s, rel=None):
    """Accept a verified plugin release or a standalone source build."""
    rel = release_engine(s.repo) if rel is None else rel
    if rel or s.engine.exists():
        return [CheckResult("engine", "Engine is built", "pass", f"release engine {rel['tag']}" if rel else str(s.engine))]
    if (s.work / "config.json").exists() and not rel:
        return [CheckResult("engine", "Engine is built", "fail", f"the engine binary {s.engine} is missing",
                            engine_missing_fix(s), ("start",))]
    return [CheckResult("engine", "Engine is built", "skip",
                        f"no engine binary at {s.engine} yet: install a release binary with install.sh, or run ./crucible setup to build",
                        engine_missing_fix(s))]


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str = ""
    fix: str = ""
    blocks: tuple = ()

    def as_dict(self):
        return {"id": self.id, "title": self.title, "status": self.status, "detail": self.detail,
                "fix": self.fix, "blocks": list(self.blocks)}


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _int(path):
    value = _read(path)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _meminfo(host, key):
    for line in (_read(host.proc / "meminfo") or "").splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1])
    return None


def _layout_text(s):
    """"2 sessions of 262,144 tokens" (and the short sessions of a layout)."""
    long_count = s.streams - getattr(s, "short_streams", 0)
    text = f"{long_count} session{'s' if long_count != 1 else ''} of {s.ctx:,} tokens"
    if getattr(s, "short_streams", 0):
        text += f" and {s.short_streams} of {s.short_ctx:,}"
    return text


def _cards(host):
    base = Path(host.sysfs) / "class/drm"
    return sorted(base.glob("card*/device")) if base.is_dir() else []


def _vram_total(host):
    """The largest mem_info_vram_total of the amdgpu cards (the UMA frame buffer on Strix Halo), or None."""
    values = [v for v in (_int(c / "mem_info_vram_total") for c in _cards(host)) if v is not None]
    return max(values) if values else None


def _gb(n):
    return f"{n / GB:.1f} GB"


def _state_usage(state_dir):
    """The state bytes of the identity folders, as "; states ..." ("" when there are none). The newest folder is the live
    one in most cases; the older ones are from old builds or settings. The disk limit covers them when no running engine
    uses them (docs/CONVERSATION_CACHE.md "The disk limit covers the whole state folder")."""
    usage = state_root.identity_usage(state_dir)
    if not usage:
        return ""
    total = sum(size for _, size in usage)
    if len(usage) == 1:
        return f"; states {_gb(total)} in 1 identity folder."
    return (f"; states {_gb(total)} in {len(usage)} identity folders: the newest {_gb(usage[0][1])}, older ones "
            f"{_gb(total - usage[0][1])} (old builds or settings). The limit covers the folders of stopped engines.")


MEASURE_FILE = "disk-measure.json"
SLOW_WRITE_MBPS = 500
SLOW_READ_MBPS = 1000
STATE_100K_GB = 2.8   # a state of 100K tokens (docs/CONVERSATION_CACHE.md: about 26.5 KB a token and 150 MB a state)


def _disk_speed(host, s, add, measure):
    """Item 8: the state folder's disk, measured one time (the result is saved in .crucible/disk-measure.json)."""
    title = "Disk speed of the state folder"
    record = s.work / MEASURE_FILE
    key = os.path.realpath(s.state_dir)
    saved = None
    try:
        data = json.loads(record.read_text())
        saved = data if data.get("state_dir") == key else None
    except (OSError, ValueError, AttributeError):
        pass
    if saved is None:
        from .diskmeasure import SIZE
        why = ("not asked in this run (--no-disk-check, or doctor --for start)" if not measure else "the server runs" if _server_alive(host, s)
               else "less than 4 GB free" if host.disk_free(s.state_dir) < 2 * SIZE
               else "no measure tool" if host.disk_measure is None else "")
        if why:
            add("disk-speed", title, "skip", f"not measured ({why})")
            return
        res = host.disk_measure(Path(s.state_dir), SIZE)
        if not res:
            add("disk-speed", title, "skip", "not measured: the file system does not take direct I/O")
            return
        saved = {"state_dir": key, "write_mbps": res["write_mbps"], "read_mbps": res["read_mbps"],
                 "at": time.strftime("%Y-%m-%d", time.localtime(host.clock()))}
        try:
            Sandbox([s.work]).write_json(record, saved)
        except (OSError, ValueError):
            pass
    w, r = saved["write_mbps"], saved["read_mbps"]
    detail = (f"write {w} MB/s, read {r} MB/s (measured {saved.get('at', '')}); at this read rate a 100K-token state "
              f"({STATE_100K_GB} GB) in about {STATE_100K_GB * 1000 / max(r, 1):.1f} s")
    if w < SLOW_WRITE_MBPS or r < SLOW_READ_MBPS:
        add("disk-speed", title, "warn", detail + f"; slower than {SLOW_WRITE_MBPS} MB/s write or {SLOW_READ_MBPS} MB/s "
            "read: turns that come back start slowly, and full write queues refuse states",
            "Use a folder on a faster SSD (--state-dir DIR) or keep the cache in memory (--no-state-dir).")
    else:
        add("disk-speed", title, "pass", detail)


def run_checks(host, s, measure=False, offer_private_runtime=True):
    out = []
    rel = release_engine(s.repo)  # a verified release engine needs no compiler and no make

    def add(id_, title, status, detail="", fix="", blocks=()):
        out.append(CheckResult(id_, title, status, detail, fix, tuple(blocks)))

    # System and Python
    distro = hostcheck.detect_distro(host)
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

    # HIP runtime (the latest ROCm and 7.2.4 both pass)
    hipcc = Path(host.rocm) / "bin/hipcc"
    rt = rocm.detect(host, work=s.work)
    tested = ", ".join(rocm.TESTED[:-1]) + " and " + rocm.TESTED[-1]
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

    # GPU access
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

    # Build tools
    for id_, names, level in (("tool-make", ("make",), "fail"), ("tool-cxx", ("g++", "c++", "clang++"), "warn"),
                              ("tool-git", ("git",), "warn")):
        found = next((n for n in names if host.which(n)), None)
        title = f"{'/'.join(names)} installed"
        if found:
            add(id_, title, "pass", str(host.which(found)))
        elif rel and id_ != "tool-git":
            add(id_, title, "skip", NOT_NEEDED)
        else:
            add(id_, title, level, f"{names[0]} not found", build_tools_fix(distro),
                ("build", "start") if id_ == "tool-make" else ())

    # Memory
    total = _meminfo(host, "MemTotal")
    fit = machine.fit(total)
    if total is None:
        # machine.fit(None) is the 128 GB class, so this test comes first (review M1). Stage 1 keeps the fail level
        # (stage 2, the start-time fit, decides it later); the fix adds the advice of memfit.
        add("memory", "System memory 120 GiB or more", "fail", "this machine has unknown",
            "The 4.05 pack with 4 long sessions needs a 128 GB machine. " + memory_advice(host), ("start",))
    elif total >= MEM_MIN_KB:
        add("memory", "System memory 120 GiB or more", "pass", f"{total / 1024 / 1024:.0f} GiB")
    elif fit.supported and s.pack in fit.packs:
        add("memory", "System memory 88 GiB or more", "pass",
            f"{total / 1024 / 1024:.0f} GiB, a {fit.name} machine: the {s.pack} pack with {_layout_text(s)}. "
            + machine.START_FIT_NOTE + machine.uma_advice(_vram_total(host)))
    elif fit.supported:
        add("memory", "System memory 88 GiB or more", "fail", f"this machine has {total / 1024 / 1024:.0f} GiB",
            f"The {s.pack} pack needs a 128 GB machine. On a {fit.name} machine, use the 3.05 pack: "
            "./crucible setup --pack 3.05", ("start",))
    else:
        add("memory", "System memory 88 GiB or more", "fail", f"this machine has {total / 1024 / 1024:.0f} GiB",
            machine.refusal(total), ("start",))
    available = _meminfo(host, "MemAvailable")
    # Free CMA pages are in MemAvailable, but GPU memory (GTT) cannot use them; the engine's guards subtract them too
    # (engine/runtime/batch_admission.h HostMemoryFromMeminfo, issue 18).
    cma_free = _meminfo(host, "CmaFree") or 0
    if available is not None:
        available = max(available - cma_free, 0)
    if cma_free > CMA_WARN_KB:
        add("memory-cma", "Host memory that GPU memory cannot use (CMA)", "warn",
            f"{cma_free / 1024 / 1024:.1f} GiB of free memory is CMA (CmaFree in /proc/meminfo)", cma_fix(distro))
    maps = _int(Path(host.proc) / "sys/vm/max_map_count")
    if maps is None:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "skip", "not available on this host")
    elif maps >= hostcheck.MIN_MAX_MAP_COUNT:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "pass", f"{maps:,}")
    else:
        add("max-map-count", "Kernel memory map limit (vm.max_map_count)", "fail",
            f"{maps:,}; shard memory maps and GPU buffers need at least {hostcheck.MIN_MAX_MAP_COUNT:,}",
            max_map_count_fix(distro), ("start",))
    reserve_kb = int(SERVER_FLAGS["--host-reserve-mib"]) * 1024
    if available is not None and available < reserve_kb and _server_alive(host, s):
        # The Crucible server itself holds that memory: no warning about it.
        add("memory-available", "Available host memory", "pass",
            f"{available / 1024 / 1024:.1f} GiB; most of the rest is in use by the Crucible server")
    elif available is None or available < reserve_kb:
        got = "unknown" if available is None else f"{available / 1024 / 1024:.1f} GiB"
        add("memory-available", "Available host memory", "warn", f"{got}; the host reserve is {reserve_kb / 1024 / 1024:.0f} GiB",
            memory_advice(host))
    else:
        add("memory-available", "Available host memory", "pass", f"{available / 1024 / 1024:.1f} GiB")

    # GPU memory limit (GTT): the rule of hostcheck.gtt_verdict, with no pack (the memory line checks the pack)
    cmdline = _read(Path(host.proc) / "cmdline") or ""
    has_pages_limit = "ttm.pages_limit" in cmdline or "amdttm.pages_limit" in cmdline
    gtt = hostcheck.gtt_verdict([_int(c / "mem_info_gtt_total") for c in _cards(host)], total,
                                params_on_cmdline="amdgpu.gttsize" in cmdline and has_pages_limit)
    if gtt.code == "no-gtt":
        add("gtt", "GPU memory limit (GTT)", gtt.status, gtt.reason,
            "Check that the amdgpu driver is loaded (lsmod | grep amdgpu) and that this is a Strix Halo machine.\n"
            + kernel_fix(GTT_PARAMS, distro), ("start",))
    elif gtt.status == "pass":
        add("gtt", "GPU memory limit (GTT)", "pass", gtt.reason)
    else:
        add("gtt", "GPU memory limit (GTT)", gtt.status, gtt.reason, kernel_fix(gtt.params, distro), ("start",))

    # GPU memory in use
    live = _server_alive(host, s)
    used = [(_int(c / "mem_info_gtt_used") or 0) for c in _cards(host)]
    if live:
        add("gpu-free", "GPU memory is free", "pass", "in use by the Crucible server (started by this tool, or the service)")
    elif used and max(used) > GPU_BUSY_BYTES:
        add("gpu-free", "GPU memory is free", "fail", f"{_gb(max(used))} of GPU memory is in use",
            "The GPU memory is held by another program (for example another inference server). Stop it first. "
            "Crucible does not start while it runs. " + memory_advice(host), ("start",))
    else:
        add("gpu-free", "GPU memory is free", "pass", f"{_gb(max(used or [0]))} in use")

    # Disk
    state, detail = packs.verify(s.ckpt)
    need = s.spec.disk_gb * GB
    free = host.disk_free(s.models_dir)
    if state == "ok":
        add("disk-models", "Disk space for the pack", "pass", "the pack is on the disk already")
    elif free >= need:
        add("disk-models", "Disk space for the pack", "pass", f"{_gb(free)} free; the {s.pack} pack needs about {s.spec.disk_gb} GB")
    else:
        add("disk-models", "Disk space for the pack", "fail", f"{_gb(free)} free; the {s.pack} pack needs about {s.spec.disk_gb} GB",
            f"Free about {s.spec.disk_gb} GB, or choose another folder: ./crucible setup --models-dir DIR", ("download",))
    if getattr(s, "ngram16", False) and not settings_mod.ngram16_ready(s):
        need_ng = options.NGRAM16_PEAK_GB * GB
        same = Path(os.path.abspath(s.models_dir)) in Path(os.path.abspath(s.ngram16_dir)).parents
        if same and state != "ok":
            need_ng += need   # the pack is not on the disk yet and goes to the same folder
        free_ng = host.disk_free(s.ngram16_dir)
        what = f"the 16-bit n-gram table needs about {options.NGRAM16_PEAK_GB} GB at the peak" + \
            (f", and the pack {s.spec.disk_gb} GB" if same and state != "ok" else "")
        if free_ng >= need_ng:
            add("disk-ngram16", "Disk space for the 16-bit n-gram table", "pass", f"{_gb(free_ng)} free; {what}")
        else:
            add("disk-ngram16", "Disk space for the 16-bit n-gram table", "fail", f"{_gb(free_ng)} free; {what}",
                f"Free {_gb(need_ng - free_ng)}, choose another folder (--models-dir DIR), or use --ngram16 no.", ("ngram16",))
    if s.state_dir is not None:
        free_state = host.disk_free(s.state_dir)
        want = s.state_disk_gib * 1024 ** 3
        usage = _state_usage(s.state_dir)
        if free_state >= want:
            add("disk-state", "Disk space for the conversation cache", "pass",
                f"{_gb(free_state)} free; limit {s.state_disk_gib} GiB{usage}")
        else:
            add("disk-state", "Disk space for the conversation cache", "warn",
                f"{_gb(free_state)} free; the limit is {s.state_disk_gib} GiB{usage}",
                "Lower the limit: ./crucible setup --state-disk-gib N, or use --no-state-dir.")
        home = Path(os.path.abspath(host.home))
        sd = Path(os.path.abspath(s.state_dir))
        problem = settings_mod.state_dir_problem(home, s.repo, sd)
        verdict = settings_mod.state_dir_verdict(home, s.repo, sd)
        if problem and verdict.code not in CONTENT_CODES:
            add("state-dir", "State folder", "fail", problem,
                "Use a folder that only you can change, for example ./crucible setup --state-dir ~/.cache/crucible/states "
                "or a folder of its own on another disk", ("start",))
        elif problem and not (s.work / "server.pid").exists():
            add("state-dir", "State folder", "warn", f"{problem} The server stops at start if "
                "the folder holds a file that is not a Crucible state file", "Use a new, empty folder: ./crucible setup --state-dir DIR")
        else:
            add("state-dir", "State folder", "pass", str(sd))
        _disk_speed(host, s, add, measure)
    else:
        why = settings_mod.YARN_STATE_REASON if getattr(s, "state_off_yarn", False) else "--no-state-dir"
        add("state-dir", "State folder", "skip", f"the conversation cache stays in memory ({why})")

    # Port
    if live:
        add("port", f"Port {s.port} is free", "pass", "used by the Crucible server (started by this tool, or the service)")
    elif host.port_free(s.bind, s.port):
        add("port", f"Port {s.port} is free", "pass", f"{s.bind}:{s.port}")
    else:
        add("port", f"Port {s.port} is free", "fail", f"{s.bind}:{s.port} is in use",
            "Stop the program that uses the port, or choose another one: ./crucible setup --port 8791", ("start",))

    # What setup made
    if s.venv_python.exists():
        add("venv", "Python environment", "pass", str(s.venv))
    else:
        add("venv", "Python environment", "skip", "not made yet: ./crucible setup makes it")
    out.extend(engine_results(s, rel=rel))
    if state == "ok":
        add("pack", f"Pack {s.pack} is complete", "pass", str(s.ckpt))
    elif state == "missing":
        add("pack", f"Pack {s.pack} is complete", "skip", "not downloaded yet: ./crucible setup downloads it")
    else:
        add("pack", f"Pack {s.pack} is complete", "fail", detail, "Run ./crucible setup again: a stopped download continues.")
    _key_file_check(s, add)
    out.extend(ngram16_results(s))
    out.extend(ablation_results(s))
    return out


def ablation_results(s):
    """The check of the sidecar of the abliterated mode (--abliterated). Missing after setup: the start fails."""
    if not getattr(s, "abliterated", False):
        return []
    title = "Sidecar of the abliterated mode"
    if settings_mod.ablation_ready(s):
        return [CheckResult("abliterated", title, "pass", str(s.ablation_file))]
    if not (s.work / "config.json").exists():
        return [CheckResult("abliterated", title, "skip", "not downloaded yet: ./crucible setup downloads it")]
    return [CheckResult("abliterated", title, "fail", f"{s.ablation_file} is missing or has another sha256",
                        "Run ./crucible setup again: it downloads the sidecar again. Or turn it off: "
                        "./crucible setup --abliterated no", ("start",))]


def ngram16_results(s):
    """The check of the 16-bit table (--ngram16). Missing after setup: the start fails (the engine needs the file)."""
    if not getattr(s, "ngram16", False):
        return []
    title = "16-bit n-gram table"
    if settings_mod.ngram16_ready(s):
        return [CheckResult("ngram16", title, "pass", str(s.ngram16_file))]
    if not (s.work / "config.json").exists():
        return [CheckResult("ngram16", title, "skip", "not built yet: ./crucible setup builds it")]
    return [CheckResult("ngram16", title, "fail", f"{s.ngram16_file} is missing or incomplete",
                        "Run ./crucible setup again: it continues the build. Or turn it off: ./crucible setup --ngram16 no",
                        ("start",))]


def key_file_results(s):
    """The key-file check alone (setup asks it again after the config step has made the key)."""
    out = []
    _key_file_check(s, lambda id_, title, status, detail="", fix="", blocks=(): out.append(CheckResult(id_, title, status, detail, fix, tuple(blocks))))
    return out


def _key_file_check(s, add):
    """The API key file (service design s3). Never shows the key. A bad file stops the server with exit 78."""
    title = "API key file"
    if s.api_key_file is None:
        add("key-file", title, "skip", "no key: private addresses only (./crucible setup --api-key adds one)")
        return
    problem = keyfile.check_key_file(s.api_key_file)
    if problem is None:
        add("key-file", title, "pass", str(s.api_key_file))
    elif not os.path.lexists(s.api_key_file) and not (s.work / "config.json").exists():
        add("key-file", title, "skip", f"{s.api_key_file} is not made yet: ./crucible setup makes it")
    elif not os.path.lexists(s.api_key_file):
        add("key-file", title, "fail", f"{s.api_key_file} does not exist",
            f"Make the key: ./crucible setup --bind {s.bind} --api-key",
            ("start",))
    else:
        fix = f"chmod 600 {s.api_key_file}" if "chmod 600" in problem else \
            f"Remove the file and make a new key: rm {s.api_key_file} && ./crucible setup --bind {s.bind} --api-key"
        add("key-file", title, "fail", problem.split(" Run:")[0], fix, ("start",))


def _server_alive(host, s):
    """True when the server that this tool started runs, or the service is active or loads the model (the service writes no server.pid)."""
    if service.serving(host):
        return True
    try:
        pid = int((s.work / "server.pid").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    return bool(host.runner and host.runner.alive(pid))


def format_text(results):
    lines = []
    seen = {}
    for r in results:
        lines.append(f"{r.status.upper():<4}  {r.id:<13} {r.title}" + (f": {r.detail}" if r.detail else ""))
        if r.status in ("fail", "warn") and r.fix:
            if r.fix in seen:
                lines.append(f"      fix: the same as for {seen[r.fix]}")
                continue
            seen[r.fix] = r.id
            fix = r.fix.split("\n")
            lines.append("      fix: " + fix[0])
            lines.extend("           " + x for x in fix[1:])
    counts = {k: sum(1 for r in results if r.status == k) for k in ("pass", "fail", "warn", "skip")}
    lines.append(f"{counts['pass']} passed, {counts['fail']} failed, {counts['warn']} warnings, {counts['skip']} skipped")
    return "\n".join(lines)


def main(host, s, as_json=False, measure=True):
    results = run_checks(host, s, measure=measure)
    if as_json:
        host.out(json.dumps({"checks": [r.as_dict() for r in results],
                             "ok": not any(r.status == "fail" for r in results)}, indent=2))
    else:
        host.out(format_text(results))
    return 1 if any(r.status == "fail" for r in results) else 0


# ./crucible doctor --for start -------------------------------------------------------------------------------------
EX_TEMPFAIL = 75   # a condition that may pass soon (GPU memory in use, port busy, /dev/kfd not ready at boot)
EX_CONFIG = 78     # a bad setting: waiting does not help
TRANSIENT = frozenset({"gpu-free", "port", "gpu-kfd"})
START_WAIT_SECONDS = 120.0
START_WAIT_INTERVAL = 5.0
CHECK_FILE = "last-start-check.json"


def start_failures(host, s):
    """The failed checks that stop a start. Build-only checks (compiler, make) do not count. The files that a start reads count."""
    checks = run_checks(host, s)
    results = [r for r in checks if r.id not in ("venv", "engine", "pack")]
    fails = [r for r in results if r.status == "fail" and "start" in r.blocks and "build" not in r.blocks]
    fix = "Run ./crucible setup again: it repairs what is missing."
    if not s.venv_python.exists():
        fails.append(CheckResult("venv", "Python environment", "fail", f"the Python environment {s.venv} is missing", fix, ("start",)))
    if not any(r.id == "engine" and r.status == "pass" for r in checks):
        fails.append(CheckResult("engine", "Engine is built", "fail", f"the engine file {s.engine} is missing",
                                 engine_missing_fix(s), ("start",)))
    state, detail = packs.verify(s.ckpt)
    if state != "ok":
        what = "is missing" if state == "missing" else "is incomplete (" + detail + ")"
        fails.append(CheckResult("pack", f"Pack {s.pack}", "fail", f"the pack folder {s.ckpt} {what}", fix, ("start",)))
    return fails


def for_start(host, s, quiet=False, as_json=False, check_file=None):
    """Exit 0: ready to start. 75: try again later. 78: a bad setting. Writes the result in last-start-check.json."""
    t0 = host.clock()
    while True:
        fails = start_failures(host, s)
        hard = [f for f in fails if f.id not in TRANSIENT]
        if not fails or hard or host.clock() - t0 >= START_WAIT_SECONDS:
            break
        host.sleep(START_WAIT_INTERVAL)
    code = 0 if not fails else (EX_CONFIG if hard else EX_TEMPFAIL)
    fails = hard + [f for f in fails if f.id in TRANSIENT]  # a bad setting first: status shows the first one, and a busy port may pass soon
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(host.clock())), "ok": not fails, "code": code,
              "failed": [{"id": f.id, "detail": f.detail, "fix": f.fix} for f in fails]}
    path = Path(check_file) if check_file else s.work / CHECK_FILE
    try:
        Sandbox([path.parent]).write_json(path, record)
    except (OSError, ValueError):
        pass  # a check file that cannot be written must not hide the result
    warnings = [r for r in run_checks(host, s) if r.status == "warn" and r.id in MEMORY_WARNINGS]
    if as_json:
        host.out(json.dumps({"checks": [f.as_dict() for f in fails + warnings], "ok": not fails, "code": code}, indent=2))
    elif quiet:
        for f in fails:
            host.out(f"{f.id}: {f.detail}")
        if warnings:
            host.out(format_text(warnings))
    elif fails or warnings:
        host.out(format_text(fails + warnings))
    else:
        host.out("Ready to start.")
    return code
