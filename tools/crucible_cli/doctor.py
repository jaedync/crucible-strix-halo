"""./crucible doctor: every check with one PASS/FAIL/WARN/SKIP line and, for a failure, the fix as text.

The doctor only reads. It never changes the machine. A fix is a text for the user to apply.
"""
import json
import math
import mmap
import os
import re
import shlex
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from . import hostcheck, keyfile, machine, options, packs, rocm, service, sidecars, state_root, settings as settings_mod
from .files import Sandbox
from .memfit import memory_advice
from .measured import SERVER_FLAGS

GTT_PARAMS = machine.FULL.gtt_params          # the 128 GB class: "amdgpu.gttsize=126976 ttm.pages_limit=32505856"
GTT_MIN_BYTES = machine.FULL.gtt_min_bytes    # 130 GB: the tested machine shows about 133 GB
GPU_BUSY_BYTES = 8 * 1024 ** 3        # more than this in use: another program holds the GPU memory
MEM_MIN_KB = machine.FULL_MIN_KB      # 120 GiB: the guide expects "total 120 or more" in free -g
ROCM_VERSION = "10.2"   # minimum tested ROCm series; rocm.RECOMMENDED is the one to install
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
    f"Install the current ROCm ({rocm.RECOMMENDED}+ tested): the HIP runtime, the HIP compiler (hipcc) and rocminfo. "
    f"To build the engine from source, use ROCm {rocm.RECOMMENDED}+ (see docs/QUICKSTART.md).\n"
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
GIB = 1024 ** 3
MIB = 1024 ** 2
ZFS_ARC_WARN_BYTES = 8 * GIB
TMPFS_TMP_WARN_BYTES = 4 * GIB
UMA_WARN_BYTES = 1024 * MIB
DEV_SHM_MIN_BYTES = 2 * GIB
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
        f"System ROCm {rt.version} is not a tested version (requires ROCm {rocm.RECOMMENDED}+). "
        f"Upgrade to ROCm {rocm.RECOMMENDED}+ or use the private runtime without replacing your distro ROCm packages."
        if rt.state == "other"
        else f"System HIP libraries have an unknown ROCm version (requires ROCm {rocm.RECOMMENDED}+). "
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
            "Install the build tools: Arch: sudo pacman -S --needed base-devel cmake git. "
            "Ubuntu or Debian: sudo apt install build-essential cmake git. Fedora: sudo dnf install make gcc-c++ cmake git."
        )
    if distro.immutable:
        return (
            f"On {distro.name} (immutable OSTree), install a prebuilt release binary with install.sh instead of "
            "layering host compilers, or build inside a distrobox container."
        )
    if distro.id == "arch":
        return "On Arch Linux: sudo pacman -S --needed base-devel cmake git"
    if distro.id in ("ubuntu", "debian"):
        return f"On {distro.name}: sudo apt install build-essential cmake git"
    return "On Fedora: sudo dnf install make gcc-c++ cmake git"


def _release_record_damaged(repo, rel=None):
    """True when build/engine/release.json exists (including a broken symlink) but does not verify."""
    from . import release as release_mod
    rel = release_engine(repo) if rel is None else rel
    return rel is None and os.path.lexists(Path(repo) / release_mod.RECORD)


def _damaged_release_result(s):
    from . import release as release_mod
    rec = s.repo / release_mod.RECORD
    fix = (plugin_fix(s) if s.entry is not None else
           "Reinstall the release with install.sh, or remove build/engine/release.json and run ./crucible setup.")
    return [CheckResult("engine", "Engine is built", "fail",
                        f"{rec} is damaged or does not match the installed files", fix, ("start",))]


def engine_ready(s, rel=None):
    """True when the server can load an engine for the model: a verified release, a local build of the family plugin,
    or (for legacy Flash-Next builds) the standalone engine binary. A damaged release record fails closed."""
    rel = release_engine(s.repo) if rel is None else rel
    if _release_record_damaged(s.repo, rel):
        return False
    if s.entry is None:
        return bool(rel) or s.server.is_file()
    if s.server.is_file() and s.plugin.is_file():
        return True
    if s.flashnext:
        return bool(rel) or (s.server.is_file() and s.engine.is_file())
    return False


def missing_engine(s):
    """The file that the server misses: the server first, because it loads the plugin."""
    if s.server.is_file() and s.plugin is not None:
        return f"the engine plugin {s.plugin}"
    return f"the server binary {s.server}"


def plugin_fix(s):
    if s.family is None or s.plugin is None:
        return (f"The server binary {s.server} is missing. Choose one path:\n"
                "  1. Release files (recommended): install a release with install.sh, then run "
                "./crucible setup --private-runtime yes for the isolated ROCm runtime.\n"
                "  2. Local source build: choose a model and run ./crucible setup (or make crucible with cargo).")
    return (f"The server loads the {s.family} engine from {s.plugin}. Choose one path:\n"
            "  1. Release files (recommended): install a release with install.sh, then run "
            "./crucible setup --private-runtime yes for the isolated ROCm runtime.\n"
            f"  2. Local source build: run ./crucible setup (or make crucible build/lib/libcrucible_{s.family}.so with hipcc and cmake).")


def _plugin_results(s, rel):
    title = "Engine is built"
    if _release_record_damaged(s.repo, rel):
        return _damaged_release_result(s)
    if engine_ready(s, rel):
        found = f"release engine {rel['tag']}" if rel else (str(s.plugin) if s.plugin.is_file() else str(s.engine))
        return [CheckResult("engine", title, "pass", found)]
    missing = s.plugin if s.server.is_file() else s.server
    if (s.work / "config.json").exists():
        return [CheckResult("engine", title, "fail", f"{missing} is missing", plugin_fix(s), ("start",))]
    return [CheckResult("engine", title, "skip", f"{missing} is not there yet", plugin_fix(s))]


def engine_results(s, rel=None):
    """Accept a verified plugin release, a built family plugin, or a legacy standalone Flash-Next build."""
    rel = release_engine(s.repo) if rel is None else rel
    if _release_record_damaged(s.repo, rel):
        return _damaged_release_result(s)
    if s.entry is None:
        if engine_ready(s, rel):
            detail = f"release engine {rel['tag']}" if rel else str(s.server)
            return [CheckResult("engine", "Engine is built", "pass", detail)]
        return [CheckResult("engine", "Engine is built", "skip",
                            f"no engine file at {s.server}: install a release with install.sh, or choose a model and let setup build it")]
    return _plugin_results(s, rel)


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
    if s.streams is None or s.ctx is None:
        return "sessions and a context that the server fits to the free memory"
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
NVME_TEMP_WARN_C = 70.0
NVME_PERCENT_USED_WARN = 90
NVME_READ_FLOOR_MBPS = 1000
NVME_READ_SAMPLE_BYTES = 128 * MIB
NVME_READ_MIN_FILE_BYTES = 64 * MIB
NVME_READ_CHUNK_BYTES = 4 * MIB
_NVME_DEV_RE = re.compile(r"^(nvme\d+)(?:n\d+(?:p\d+)?)?$")


def _disk_speed(host, s, add, measure, target=None, title=None, for_engram=False):
    """Item 8: the state or model folder's disk, measured one time (the result is saved in .crucible/disk-measure.json)."""
    target = Path(target if target is not None else s.state_dir)
    title = title or ("Disk speed of the model folder" if for_engram else "Disk speed of the state folder")
    record = s.work / MEASURE_FILE
    key = os.path.realpath(target)
    saved = None
    try:
        data = json.loads(record.read_text())
        saved = data if data.get("state_dir") == key else None
    except (OSError, ValueError, AttributeError):
        pass
    if saved is None:
        from .diskmeasure import SIZE
        why = ("not asked in this run (--no-disk-check, or doctor --for start)" if not measure else "the server runs" if _server_alive(host, s)
               else "less than 4 GB free" if host.disk_free(target) < 2 * SIZE
               else "no measure tool" if host.disk_measure is None else "")
        if why:
            add("disk-speed", title, "skip", f"not measured ({why})")
            return
        res = host.disk_measure(target, SIZE)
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
    if for_engram:
        detail = (f"write {w} MB/s, read {r} MB/s (measured {saved.get('at', '')}); "
                  "NVMe Engram streams model tables from this disk")
    else:
        detail = (f"write {w} MB/s, read {r} MB/s (measured {saved.get('at', '')}); at this read rate a 100K-token state "
                  f"({STATE_100K_GB} GB) in about {STATE_100K_GB * 1000 / max(r, 1):.1f} s")
    if w < SLOW_WRITE_MBPS or r < SLOW_READ_MBPS:
        fix = ("Move the model files to a faster NVMe SSD (--models-dir DIR)." if for_engram else
               "Use a folder on a faster SSD (--state-dir DIR) or keep the cache in memory (--no-state-dir).")
        add("disk-speed", title, "warn", detail + f"; slower than {SLOW_WRITE_MBPS} MB/s write or {SLOW_READ_MBPS} MB/s "
            "read: turns that come back start slowly, and full write queues refuse states", fix)
    else:
        add("disk-speed", title, "pass", detail)


def _unescape_mount_path(raw):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), raw)


def _proc_mounts(host):
    """List of (mountpoint, fstype, source) tuples from /proc/mounts, or None when unreadable."""
    text = _read(Path(host.proc) / "mounts")
    if text is None:
        return None
    mounts = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            mounts.append((_unescape_mount_path(parts[1]), parts[2], _unescape_mount_path(parts[0])))
    return mounts


def _mount_for_path(mounts, path):
    """Longest-prefix (mountpoint, fstype, source) matching PATH, or None."""
    target = os.path.realpath(str(path))
    best = None
    best_len = -1
    for mp, fstype, src in mounts:
        norm_mp = mp.rstrip("/") or "/"
        matched = (norm_mp == "/") or (target == norm_mp) or target.startswith(norm_mp + "/")
        if matched and len(norm_mp) >= best_len:
            best = (norm_mp, fstype, src)
            best_len = len(norm_mp)
    return best


def _is_container(host):
    if host.env.get("container"):
        return True
    if (Path(host.etc).parent / ".dockerenv").exists():
        return True
    for rel in ("self/cgroup", "1/cgroup"):
        text = _read(Path(host.proc) / rel) or ""
        if any(tok in text for tok in ("docker", "containerd", "kubepods", "podman", "libpod")):
            return True
    return False


def _strix_halo_host_traps(host, s, add, total_mem_kb, fit, distro, gtt):
    """Six read-only Strix Halo host-trap preflight checks (ZFS ARC, PLE on ZFS, /tmp tmpfs, UMA/GTT, /dev/shm, ACPI)."""
    # 1. ZFS ARC c_max > 8 GiB
    arcstats_text = _read(Path(host.proc) / "spl/kstat/zfs/arcstats")
    arc_param = _int(Path(host.sysfs) / "module/zfs/parameters/zfs_arc_max")
    arc_c_max = None
    arc_size = None
    if arcstats_text is not None:
        for line in arcstats_text.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "c_max":
                try:
                    arc_c_max = int(parts[2])
                except ValueError:
                    pass
            elif len(parts) >= 3 and parts[0] == "size":
                try:
                    arc_size = int(parts[2])
                except ValueError:
                    pass
    if arc_c_max is None and arc_param is not None:
        if arc_param > 0:
            arc_c_max = arc_param
        elif total_mem_kb is not None:
            # OpenZFS treats zfs_arc_max=0 as uncapped (50% of system RAM by default).
            arc_c_max = (total_mem_kb * 1024) // 2
    if arc_c_max is None:
        add("zfs-arc", "ZFS ARC memory cap", "skip", "ZFS is not loaded on this host")
    elif arc_c_max > ZFS_ARC_WARN_BYTES:
        extra = f", current {arc_size / GIB:.1f} GiB" if arc_size is not None else ""
        note = " (zfs_arc_max=0 uses default 50% of RAM)" if arc_param == 0 and arcstats_text is None else ""
        add("zfs-arc", "ZFS ARC memory cap", "warn",
            f"c_max is {arc_c_max / GIB:.1f} GiB{extra}{note}; limit is 8.0 GiB on unified-memory hosts",
            f"Cap ZFS ARC at 8 GiB so GPU GTT and prompt caches keep memory:\n"
            f"  echo 'options zfs zfs_arc_max={ZFS_ARC_WARN_BYTES}' | sudo tee /etc/modprobe.d/zfs.conf\n"
            f"  echo {ZFS_ARC_WARN_BYTES} | sudo tee /sys/module/zfs/parameters/zfs_arc_max\n"
            "Then rebuild your initramfs and restart. This tool does not use sudo.")
    else:
        add("zfs-arc", "ZFS ARC memory cap", "pass", f"c_max {arc_c_max / GIB:.1f} GiB")

    # 2. PLE weight files on a ZFS mount
    mounts = _proc_mounts(host)
    if mounts is None:
        add("ple-zfs", "PLE weight files filesystem", "skip", "/proc/mounts is not available on this host")
    else:
        folder = s.ckpt or s.model_folder
        ple_paths = [folder / "ngram_embedding.safetensors", s.model_folder]
        if getattr(s, "ngram16", False):
            ple_paths.append(Path(s.ngram16_file))
        zfs_hit = None
        first_mount = None
        for p in ple_paths:
            m = _mount_for_path(mounts, p)
            if m is not None and first_mount is None:
                first_mount = m
            if m is not None and m[1] == "zfs":
                zfs_hit = (p, m)
                break
        if zfs_hit is not None:
            path_hit, (mp, _, src) = zfs_hit
            has_ple = (folder / "ngram_embedding.safetensors").exists() or getattr(s, "ngram16", False)
            what = "streamed PLE weights" if has_ple else "model weights"
            add("ple-zfs", "PLE weight files filesystem", "warn",
                f"{path_hit} resolves to ZFS mount {mp} ({src}); ZFS double-caches {what} with ARC",
                f"Move model files to a local ext4, xfs, or btrfs NVMe mount (./crucible setup --models-dir DIR), "
                f"or disable ZFS data caching on this dataset:\n  sudo zfs set primarycache=metadata {src}")
        elif first_mount is not None:
            add("ple-zfs", "PLE weight files filesystem", "pass", f"{first_mount[0]} ({first_mount[1]})")
        else:
            add("ple-zfs", "PLE weight files filesystem", "skip", "no mount entry matched the models folder")

    # 3. /tmp tmpfs consuming > 4 GiB RAM
    tmp_mount = _mount_for_path(mounts, Path("/tmp")) if mounts is not None else None
    if mounts is None or tmp_mount is None:
        add("tmpfs-tmp", "/tmp tmpfs memory usage", "skip", "/proc/mounts has no entry for /tmp on this host")
    elif tmp_mount[1] != "tmpfs":
        add("tmpfs-tmp", "/tmp tmpfs memory usage", "pass", f"/tmp is not a tmpfs mount ({tmp_mount[1]})")
    elif host.fs_usage is None:
        add("tmpfs-tmp", "/tmp tmpfs memory usage", "skip", "/tmp usage is not available on this host")
    else:
        tmp_usage = host.fs_usage(Path("/tmp"))
        if tmp_usage is None:
            add("tmpfs-tmp", "/tmp tmpfs memory usage", "skip", "cannot read /tmp usage")
        elif tmp_usage["used"] > TMPFS_TMP_WARN_BYTES:
            add("tmpfs-tmp", "/tmp tmpfs memory usage", "warn",
                f"/tmp tmpfs uses {tmp_usage['used'] / GIB:.1f} GiB of RAM (limit 4.0 GiB)",
                "Delete large temporary files from /tmp and put caches or builds on disk (for example ~/.cache).")
        else:
            add("tmpfs-tmp", "/tmp tmpfs memory usage", "pass",
                f"/tmp tmpfs uses {tmp_usage['used'] / GIB:.1f} GiB of RAM")

    # 4. BIOS UMA > 1024 MiB or unset/undersized amdgpu.gttsize / ttm.pages_limit on Strix Halo unified memory
    vram = _vram_total(host)
    cmdline = _read(Path(host.proc) / "cmdline") or ""
    sys_gttsize = _int(Path(host.sysfs) / "module/amdgpu/parameters/gttsize")
    sys_pages = _int(Path(host.sysfs) / "module/ttm/parameters/pages_limit")
    if sys_pages is None:
        sys_pages = _int(Path(host.sysfs) / "module/amdttm/parameters/pages_limit")
    has_gttsize = ("amdgpu.gttsize=" in cmdline) or (sys_gttsize is not None and sys_gttsize > 0)
    has_pages_limit = (
        "ttm.pages_limit=" in cmdline
        or "amdttm.pages_limit=" in cmdline
        or (sys_pages is not None and sys_pages > 0)
    )
    gtt_ok = (gtt is not None and gtt.status == "pass")
    if vram is None and not cmdline and not gtt_ok and sys_gttsize is None and sys_pages is None:
        add("uma-gtt", "BIOS UMA size and GTT kernel parameters", "skip",
            "GPU VRAM and /proc/cmdline are not available on this host")
    else:
        problems = []
        fixes = []
        if vram is not None and vram > UMA_WARN_BYTES:
            problems.append(f"BIOS UMA is {vram // MIB} MiB (limit 1024 MiB)")
            fixes.append("Lower the BIOS UMA Frame Buffer Size to 512 MiB (maximum 1024 MiB). Linux and GTT then share unified memory.")
        if not gtt_ok:
            missing_params = []
            if not has_gttsize:
                missing_params.append("amdgpu.gttsize")
            if not has_pages_limit:
                missing_params.append("ttm.pages_limit")
            if missing_params:
                problems.append("kernel command line lacks " + " and ".join(missing_params))
                fixes.append(kernel_fix(fit.gtt_params, distro))
            elif gtt is not None and gtt.status in ("fail", "warn"):
                problems.append(f"GTT limit is insufficient ({gtt.reason})")
                fixes.append(kernel_fix(gtt.params, distro))
        if problems:
            add("uma-gtt", "BIOS UMA size and GTT kernel parameters", "warn", "; ".join(problems), "\n".join(fixes))
        else:
            uma_text = f"BIOS UMA {vram // MIB} MiB; " if vram is not None else ""
            gtt_text = f"GTT {gtt.reason}" if gtt_ok else "amdgpu.gttsize and ttm.pages_limit are set"
            add("uma-gtt", "BIOS UMA size and GTT kernel parameters", "pass", f"{uma_text}{gtt_text}")

    # 5. Small container /dev/shm (< 2 GiB)
    if host.fs_usage is None:
        add("dev-shm", "Shared memory /dev/shm size", "skip", "/dev/shm size is not available on this host")
    else:
        shm_usage = host.fs_usage(Path(host.dev) / "shm")
        if shm_usage is None:
            add("dev-shm", "Shared memory /dev/shm size", "skip", "/dev/shm is not mounted")
        elif shm_usage["total"] < DEV_SHM_MIN_BYTES:
            in_ctr = _is_container(host)
            where = " in a container" if in_ctr else ""
            fix_msg = (
                "Start the container with --shm-size=4g (or --ipc=host), or remount /dev/shm with at least 2 GiB:\n"
                "  sudo mount -o remount,size=4G /dev/shm"
                if in_ctr
                else "Remount /dev/shm with at least 2 GiB:\n  sudo mount -o remount,size=4G /dev/shm"
            )
            add("dev-shm", "Shared memory /dev/shm size", "warn",
                f"/dev/shm is {shm_usage['total'] // MIB} MiB{where} (below 2.0 GiB minimum for multi-image vision)",
                fix_msg)
        else:
            add("dev-shm", "Shared memory /dev/shm size", "pass", f"/dev/shm is {shm_usage['total'] / GIB:.1f} GiB")

    # 6. Non-performance ACPI platform profile
    profile = _read(Path(host.sysfs) / "firmware/acpi/platform_profile")
    if profile is None:
        add("acpi-profile", "ACPI platform power profile", "skip",
            "/sys/firmware/acpi/platform_profile is not exposed on this host")
    elif profile == "performance":
        add("acpi-profile", "ACPI platform power profile", "pass", "performance")
    else:
        add("acpi-profile", "ACPI platform power profile", "warn",
            f"ACPI platform profile is {profile} (expected performance)",
            "Set the ACPI platform profile to performance for full sustained APU bandwidth:\n"
            "  echo performance | sudo tee /sys/firmware/acpi/platform_profile\n"
            "Or with power-profiles-daemon: powerprofilesctl set performance")


def _nvme_ctrl_from_block(sysfs, blk_name):
    """Walk sysfs block slaves from BLK_NAME to collect backing nvmeX controller names."""
    found = []
    seen = set()
    queue = [(blk_name, 0)]
    block_root = Path(sysfs) / "class/block"
    while queue:
        name, depth = queue.pop(0)
        if not name or name in seen or depth > 8:
            continue
        seen.add(name)
        m = _NVME_DEV_RE.match(name)
        if m:
            found.append(m.group(1))
            continue
        slaves_dir = block_root / name / "slaves"
        if slaves_dir.is_dir():
            try:
                for child in sorted(slaves_dir.iterdir()):
                    queue.append((child.name, depth + 1))
            except OSError:
                pass
    return found


def _nvme_controllers_for_paths(host, mounts, paths):
    """Sorted unique NVMe controller names (e.g. ['nvme0']) backing PATHS, strictly read-only."""
    if not mounts:
        return []
    sysfs = Path(host.sysfs)
    block_root = sysfs / "class/block"
    controllers = []
    seen = set()

    def add_ctrl(ctrl):
        if ctrl and ctrl not in seen:
            seen.add(ctrl)
            controllers.append(ctrl)

    for raw_path in paths:
        if raw_path is None:
            continue
        mount = _mount_for_path(mounts, raw_path)
        if mount is None:
            continue
        src = mount[2]
        if not src.startswith("/dev/"):
            continue
        tail = src[len("/dev/"):]
        direct = _NVME_DEV_RE.match(tail)
        if direct:
            add_ctrl(direct.group(1))
            continue
        blk_candidates = []
        if src.startswith("/dev/mapper/") and block_root.is_dir():
            dm_target = src.rsplit("/", 1)[1]
            for dm_dir in sorted(block_root.glob("dm-*")):
                if _read(dm_dir / "dm/name") == dm_target:
                    blk_candidates.append(dm_dir.name)
        elif "/" not in tail and (block_root / tail).exists():
            blk_candidates.append(tail)
        if not blk_candidates and sysfs == Path("/sys"):
            # On the real host, resolve /dev/ symlinks (e.g. /dev/disk/by-uuid/... on Btrfs) before st_dev fallback.
            try:
                real_src = os.path.realpath(src)
                if real_src.startswith("/dev/"):
                    real_tail = real_src[len("/dev/"):]
                    direct_real = _NVME_DEV_RE.match(real_tail)
                    if direct_real:
                        add_ctrl(direct_real.group(1))
                        continue
                    if "/" not in real_tail and (block_root / real_tail).exists():
                        blk_candidates.append(real_tail)
            except OSError:
                pass
        if not blk_candidates and sysfs == Path("/sys"):
            probe = Path(raw_path)
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            try:
                st_dev = os.stat(probe).st_dev
                dev_link = sysfs / f"dev/block/{os.major(st_dev)}:{os.minor(st_dev)}"
                if dev_link.exists():
                    blk_candidates.append(os.path.basename(os.path.realpath(dev_link)))
            except OSError:
                pass
        for blk in blk_candidates:
            for ctrl in _nvme_ctrl_from_block(sysfs, blk):
                add_ctrl(ctrl)
    return sorted(controllers)


def _clean_sysfs_text(text):
    """Strip non-printable control characters from sysfs strings before terminal output."""
    if not text:
        return ""
    return "".join(ch for ch in text if ch.isprintable()).strip()


def _nvme_sysfs_temps(host, ctrl):
    """Read (model, [(label, temp_c), ...]) from non-privileged sysfs hwmon files for CTRL."""
    nvme_dir = Path(host.sysfs) / "class/nvme" / ctrl
    if not nvme_dir.is_dir():
        return None, []
    model = _clean_sysfs_text(_read(nvme_dir / "model")) or None
    hwmon_dirs = []
    for pattern in ("hwmon/hwmon*", "hwmon*"):
        for cand in sorted(nvme_dir.glob(pattern)):
            if cand.is_dir() and cand not in hwmon_dirs:
                hwmon_dirs.append(cand)
    temps = []
    for hdir in hwmon_dirs:
        for inp in sorted(hdir.glob("temp*_input")):
            raw = _int(inp)
            if raw is None or raw <= 0:
                continue
            stem = inp.name[:-len("_input")]
            label = _clean_sysfs_text(_read(hdir / f"{stem}_label")) or ("Composite" if stem == "temp1" else stem)
            temps.append((label, raw / 1000.0))
    return model, temps


def _kelvin_or_celsius(val):
    """Convert NVMe temperature value to Celsius (nvme-cli JSON uses Kelvin; smartctl JSON uses Celsius)."""
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num - 273.15 if num > 200.0 else num


def _safe_nonneg_int(val):
    if isinstance(val, bool):
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return iv if iv >= 0 else None


def _nvme_smart_tool(host, ctrl):
    """Read NVMe SMART JSON via nvme or smartctl ONLY when accessible without sudo. Returns dict or None."""
    if host.runner is None:
        return None
    dev_root = Path(host.dev)
    node = None
    for cand in (dev_root / ctrl, dev_root / f"{ctrl}n1"):
        if cand.exists() and host.can_access(cand, os.R_OK):
            node = cand
            break
    if node is None:
        return None

    nvme_bin = host.which("nvme")
    if nvme_bin:
        res = host.runner.run([nvme_bin, "smart-log", str(node), "-o", "json"])
        if res.rc == 0 and res.out.strip():
            try:
                data = json.loads(res.out)
            except ValueError:
                data = None
            if isinstance(data, dict):
                temps = []
                comp = _kelvin_or_celsius(data.get("temperature"))
                if comp is not None:
                    temps.append(("Composite", comp))
                for idx in range(1, 9):
                    sc = _kelvin_or_celsius(data.get(f"temperature_sensor_{idx}"))
                    if sc is not None:
                        temps.append((f"Sensor {idx}", sc))
                return {
                    "source": "nvme",
                    "temps": temps,
                    "percent_used": _safe_nonneg_int(data.get("percent_used", data.get("percentage_used"))),
                    "media_errors": _safe_nonneg_int(data.get("media_errors")),
                    "warning_temp_time": _safe_nonneg_int(
                        data.get("warning_temp_time", data.get("warning_comp_temp_time"))
                    ),
                    "critical_comp_time": _safe_nonneg_int(
                        data.get("critical_comp_time", data.get("critical_comp_temp_time"))
                    ),
                    "critical_warning": _safe_nonneg_int(data.get("critical_warning")),
                }

    smart_bin = host.which("smartctl")
    if smart_bin:
        res = host.runner.run([smart_bin, "-A", "-H", "-j", str(node)])
        # smartctl bits 0 and 1 indicate CLI error or device open/permission error; bits 2..7 carry SMART status.
        if (res.rc & 0x03) == 0 and res.out.strip():
            try:
                data = json.loads(res.out)
            except ValueError:
                data = None
            log = data.get("nvme_smart_health_information_log") if isinstance(data, dict) else None
            if isinstance(log, dict):
                temps = []
                comp = _kelvin_or_celsius(log.get("temperature"))
                if comp is not None:
                    temps.append(("Composite", comp))
                sensors = log.get("temperature_sensors")
                if isinstance(sensors, list):
                    for idx, raw_s in enumerate(sensors, 1):
                        sc = _kelvin_or_celsius(raw_s)
                        if sc is not None:
                            temps.append((f"Sensor {idx}", sc))
                smart_passed = None
                if isinstance(data.get("smart_status"), dict):
                    raw_passed = data["smart_status"].get("passed")
                    if isinstance(raw_passed, bool):
                        smart_passed = raw_passed
                return {
                    "source": "smartctl",
                    "temps": temps,
                    "percent_used": _safe_nonneg_int(log.get("percentage_used", log.get("percent_used"))),
                    "media_errors": _safe_nonneg_int(log.get("media_errors")),
                    "warning_temp_time": _safe_nonneg_int(log.get("warning_temp_time")),
                    "critical_comp_time": _safe_nonneg_int(log.get("critical_comp_time")),
                    "critical_warning": _safe_nonneg_int(log.get("critical_warning")),
                    "smart_passed": smart_passed,
                }
    return None


def _nvme_health_check(host, s, add, mounts):
    """Read-only NVMe SMART health check (temperature, temp-throttle minutes, media errors, percentage used)."""
    title = "NVMe SMART health"
    if mounts is None:
        add("nvme-health", title, "skip", "/proc/mounts is not available on this host")
        return
    paths = [s.ckpt or s.model_folder, s.model_folder]
    if s.state_dir is not None:
        paths.append(s.state_dir)
    controllers = _nvme_controllers_for_paths(host, mounts, paths)
    if not controllers:
        add("nvme-health", title, "skip", "models and state folders are not on an NVMe block device")
        return

    summaries = []
    warnings = []
    warned_ctrls = []
    for ctrl in controllers:
        model, sysfs_temps = _nvme_sysfs_temps(host, ctrl)
        smart = _nvme_smart_tool(host, ctrl)
        temps = list(sysfs_temps)
        if smart and smart["temps"]:
            # Merge SMART temperatures; keep sysfs entries and append/update from SMART.
            by_label = {lbl: val for lbl, val in temps}
            for lbl, val in smart["temps"]:
                by_label[lbl] = max(by_label.get(lbl, val), val) if lbl in by_label else val
            temps = list(by_label.items())
        if not temps and smart is None:
            continue

        parts = []
        ctrl_warned = False
        if temps:
            hottest_label, hottest_c = max(temps, key=lambda item: item[1])
            parts.append(f"{hottest_c:.1f} C ({hottest_label})")
            if hottest_c >= NVME_TEMP_WARN_C:
                ctrl_warned = True
                warnings.append(
                    f"{ctrl} temperature {hottest_c:.1f} C ({hottest_label}) reaches {NVME_TEMP_WARN_C:.0f} C warning threshold"
                )
        if smart is not None:
            pct = smart["percent_used"]
            media = smart["media_errors"]
            warn_m = smart["warning_temp_time"]
            crit_m = smart["critical_comp_time"]
            crit_w = smart["critical_warning"]
            if pct is not None:
                parts.append(f"{pct}% used")
                if pct >= NVME_PERCENT_USED_WARN:
                    ctrl_warned = True
                    warnings.append(f"{ctrl} endurance {pct}% used (warning at {NVME_PERCENT_USED_WARN}%)")
            if media is not None:
                parts.append(f"media errors {media}")
                if media > 0:
                    ctrl_warned = True
                    warnings.append(f"{ctrl} reports media errors {media}")
            if warn_m is not None or crit_m is not None:
                wm = warn_m or 0
                cm = crit_m or 0
                parts.append(f"warning/critical temp time {wm}/{cm} min")
                if wm > 0:
                    ctrl_warned = True
                    warnings.append(f"{ctrl} recorded {wm} min at warning temp")
                if cm > 0:
                    ctrl_warned = True
                    warnings.append(f"{ctrl} recorded {cm} min at critical temp")
            if crit_w is not None and crit_w > 0:
                parts.append(f"critical warning 0x{crit_w:x}")
                ctrl_warned = True
                warnings.append(f"{ctrl} critical warning bitmask 0x{crit_w:x}")
            if smart.get("smart_passed") is False:
                parts.append("SMART status failed")
                ctrl_warned = True
                warnings.append(f"{ctrl} SMART health status failed")
            source_tag = smart["source"]
        else:
            source_tag = "sysfs hwmon"
        if not parts:
            continue
        if ctrl_warned:
            warned_ctrls.append(ctrl)
        label = f"{ctrl} ({model})" if model else ctrl
        summaries.append(f"{label}: {', '.join(parts)} ({source_tag})")

    if not summaries:
        add("nvme-health", title, "skip",
            f"no readable sysfs hwmon or SMART log for {', '.join(controllers)}")
        return
    if warnings:
        first_ctrl = warned_ctrls[0] if warned_ctrls else controllers[0]
        add("nvme-health", title, "warn", "; ".join(warnings) + " [" + "; ".join(summaries) + "]",
            f"Improve M.2 cooling or inspect SMART counters with: sudo nvme smart-log /dev/{first_ctrl}. "
            "If media errors or drive wear are high, move models and states to a healthy NVMe drive "
            "(--models-dir DIR, --state-dir DIR). This tool does not use sudo.")
    else:
        add("nvme-health", title, "pass", "; ".join(summaries))


def _find_readable_sample_file(search_dirs, min_file_bytes):
    """Find the largest readable regular file >= MIN_FILE_BYTES within shallow depth of SEARCH_DIRS."""
    best = None
    best_size = 0
    seen_dirs = set()
    for raw_dir in search_dirs:
        if raw_dir is None:
            continue
        root = Path(raw_dir)
        try:
            key = os.path.realpath(root)
        except OSError:
            continue
        if key in seen_dirs or not root.is_dir():
            continue
        seen_dirs.add(key)
        queue = [(root, 0)]
        scanned = 0
        while queue and scanned < 256:
            cur, depth = queue.pop(0)
            try:
                entries = sorted(cur.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                scanned += 1
                if scanned > 256:
                    break
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and st.st_size >= min_file_bytes and os.access(entry, os.R_OK):
                    if st.st_size > best_size:
                        best = entry
                        best_size = st.st_size
                elif stat.S_ISDIR(st.st_mode) and depth < 2 and not entry.is_symlink():
                    queue.append((entry, depth + 1))
    return best, best_size


def measure_nvme_read_rate(search_dirs, *, sample_bytes=NVME_READ_SAMPLE_BYTES,
                           min_file_bytes=NVME_READ_MIN_FILE_BYTES, chunk_bytes=NVME_READ_CHUNK_BYTES):
    """Strictly read-only bounded sequential read benchmark on an existing file. Zero disk writes.

    Returns {'read_mbps', 'bytes', 'path', 'direct'}, or None when no readable file >= min_file_bytes exists.
    """
    sample, file_size = _find_readable_sample_file(search_dirs, min_file_bytes)
    if sample is None:
        return None
    page = 4096
    to_read = (min(file_size, sample_bytes) // page) * page
    if to_read < page:
        return None
    chunk = max(page, (min(chunk_bytes, to_read) // page) * page)

    direct = False
    fd = -1
    base_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    direct_flag = getattr(os, "O_DIRECT", 0)
    if direct_flag:
        try:
            fd = os.open(sample, base_flags | direct_flag)
            direct = True
        except OSError:
            fd = -1
    if fd < 0:
        try:
            fd = os.open(sample, base_flags)
        except OSError:
            return None

    def _read_fd(cur_fd, cur_direct):
        st = os.fstat(cur_fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if not cur_direct and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(cur_fd, 0, to_read, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        done = 0
        t0 = time.monotonic()
        view = memoryview(buf)
        try:
            while done < to_read:
                want = min(chunk, to_read - done)
                n = os.readv(cur_fd, [view[:want]])
                if n <= 0:
                    break
                done += n
        finally:
            view.release()
        elapsed = time.monotonic() - t0
        if done < page:
            return None
        return {
            "read_mbps": round(done / 1e6 / max(elapsed, 1e-6)),
            "bytes": done,
            "path": sample.name,
            "direct": cur_direct,
        }

    buf = None
    try:
        try:
            buf = mmap.mmap(-1, chunk)
        except OSError:
            return None
        try:
            return _read_fd(fd, direct)
        except OSError:
            if not direct:
                return None
            os.close(fd)
            fd = -1
            direct = False
            try:
                fd = os.open(sample, base_flags)
            except OSError:
                return None
            try:
                return _read_fd(fd, False)
            except OSError:
                return None
    finally:
        if fd >= 0:
            if not direct and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, 0, to_read, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            os.close(fd)
        if buf is not None:
            buf.close()


def _nvme_read_rate_check(host, s, add, measure, nvme_read_check):
    """Bounded read-only sequential read speed check to catch thermal or QLC NVMe throttling."""
    title = "NVMe sequential read rate"
    if not (nvme_read_check or measure):
        add("nvme-read-rate", title, "skip", "not asked in this run (add --nvme-read-check)")
        return
    if not nvme_read_check and _server_alive(host, s):
        add("nvme-read-rate", title, "skip", "the server runs (add --nvme-read-check to force)")
        return
    if host.nvme_read_measure is None:
        add("nvme-read-rate", title, "skip", "read-rate probe is not available on this host")
        return
    dirs = [s.ckpt or s.model_folder, s.model_folder]
    if s.state_dir is not None:
        dirs.append(s.state_dir)
    res = host.nvme_read_measure(dirs)
    if not res:
        add("nvme-read-rate", title, "skip", "no readable model or state file of 64 MiB or larger exists yet")
        return
    mbps = res["read_mbps"]
    nbytes = res["bytes"]
    sample_name = res.get("path", "file")
    mode = "O_DIRECT" if res.get("direct") else "buffered"
    size_mib = max(1, nbytes // MIB)
    detail = f"read {mbps:,} MB/s ({mbps / 1000:.2f} GB/s) over {size_mib} MiB from {sample_name} ({mode})"
    if mbps < NVME_READ_FLOOR_MBPS:
        add("nvme-read-rate", title, "warn",
            detail + f"; below {NVME_READ_FLOOR_MBPS:,} MB/s (1.0 GB/s) NVMe floor",
            "Check NVMe temperature and PCIe link width for thermal or QLC throttling, "
            "or move models and states to a faster NVMe drive (--models-dir DIR, --state-dir DIR).")
    else:
        add("nvme-read-rate", title, "pass", detail)


TEMP_ENV_VARS = ("TMPDIR", "TEMP", "TMP")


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


def _memory_check(host, s, add, total, fit):
    """The memory class of this machine, and the model against it."""
    flashnext = s.flashnext
    if total is None:
        # machine.fit(None) is the 128 GB class, so this test comes first (review M1). Stage 1 keeps the fail level
        # (stage 2, the start-time fit, decides it later); the fix adds the advice of memfit.
        need = "The 4.05 pack with 4 long sessions needs a 128 GB machine. " if flashnext else \
            "Crucible reads MemTotal in /proc/meminfo to know which models fit. "
        add("memory", "System memory 120 GiB or more" if flashnext else "System memory 56 GiB or more", "fail",
            "this machine has unknown", need + memory_advice(host), ("start",))
        return
    gib = f"{total / 1024 / 1024:.0f} GiB"
    if s.entry is None:
        title = "System memory 56 GiB or more"
        if fit.supported:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine. ./crucible models lists the models that fit")
        else:
            add("memory", title, "fail", f"this machine has {gib}", machine.refusal(total), ("start",))
        return
    low = {64: machine.LOW_MIN_KB, 96: machine.MID_MIN_KB, 128: MEM_MIN_KB}[s.entry.min_ram_gb]
    if flashnext:
        low = MEM_MIN_KB if total >= MEM_MIN_KB else machine.MID_MIN_KB   # the titles of the pack setup
    title = f"System memory {low // machine.KIB_PER_GIB} GiB or more"
    if packs.fits(s.entry, fit):
        if not flashnext:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine: {s.model} with {_layout_text(s)}."
                + machine.uma_advice(_vram_total(host) if fit is not machine.FULL else None))
        elif fit is machine.FULL:
            add("memory", title, "pass", gib)
        else:
            add("memory", title, "pass", f"{gib}, a {fit.name} machine: the {s.pack} pack with {_layout_text(s)}. "
                + machine.START_FIT_NOTE + machine.uma_advice(_vram_total(host)))
        return
    if not fit.supported:
        fix = machine.refusal(total)
    elif flashnext and fit.packs:
        fix = (f"The {s.pack} pack needs a {s.entry.min_ram_gb} GB machine. On a {fit.name} machine, use the 3.05 pack: "
               "./crucible setup --pack 3.05")
    else:
        fix = (f"{s.model} needs a {s.entry.min_ram_gb} GB machine. On a {fit.name} machine, use another model: "
               f"./crucible setup --model {packs.default_model(fit)} (./crucible models lists the models that fit). "
               + machine.UMA_FIX)
    add("memory", title, "fail", f"this machine has {gib}", fix, ("start",))


def _same_disk(host, a, b):
    """True when the folders A and B (or their nearest parents that exist) are on one filesystem."""
    def device(path):
        path = Path(os.path.abspath(path))
        for folder in (path, *path.parents):
            try:
                return host.path_stat(folder).st_dev
            except OSError:
                continue
        return None
    return device(a) == device(b)


def _disk_model_check(host, s, add, state):
    title = "Disk space for the model"
    if state == "ok":
        add("disk-models", title, "pass", "the model is on the disk already")
        return
    free = host.disk_free(s.model_folder)
    detail = f"{_gb(free)} free; {s.model_name} needs about {s.spec.disk_gb} GB"
    if free >= s.spec.disk_gb * GB:
        add("disk-models", title, "pass", detail)
    else:
        add("disk-models", title, "fail", detail,
            f"Free about {s.spec.disk_gb} GB, or choose another folder: ./crucible setup --models-dir DIR", ("download",))


def _model_check(s, add, state, detail):
    title = f"Model {s.model} is complete"
    if state == "ok":
        add("pack", title, "pass", str(s.ckpt))
    elif state == "missing":
        add("pack", title, "skip", "not downloaded yet: ./crucible setup downloads it")
    else:
        add("pack", title, "fail", detail, "Run ./crucible setup again: a stopped download continues.")


def run_checks(host, s, measure=False, offer_private_runtime=True, nvme_read_check=False):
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
    _temp_env_check(host, add)

    # HIP runtime (ROCm 10.2+ passes)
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

    # Memory
    total = _meminfo(host, "MemTotal")
    fit = machine.fit(total)
    _memory_check(host, s, add, total, fit)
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

    # Strix Halo host-trap preflight checks (read-only /proc and /sys checks)
    _strix_halo_host_traps(host, s, add, total, fit, distro, gtt)

    # Disk
    state, detail = s.model_state() if s.entry else ("ok", "")
    if s.entry:
        _disk_model_check(host, s, add, state)
    if getattr(s, "ngram16", False) and not settings_mod.ngram16_ready(s):
        need_ng = options.NGRAM16_PEAK_GB * GB
        same = _same_disk(host, s.model_folder, s.ngram16_dir)
        if same and state != "ok":
            need_ng += s.spec.disk_gb * GB   # the pack is not on the disk yet and goes to the same disk
        free_ng = host.disk_free(s.ngram16_dir)
        what = f"the 16-bit n-gram table needs about {options.NGRAM16_PEAK_GB} GB at the peak" + \
            (f", and the model {s.spec.disk_gb} GB" if same and state != "ok" else "")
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
                "Use ./crucible setup --state-dir DIR with a private folder on a local SSD.", ("start",))
        elif problem and not (s.work / "server.pid").exists():
            add("state-dir", "State folder", "warn", f"{problem} The server stops at start if "
                "the folder holds a file that is not a Crucible state file", "Use a new, empty folder: ./crucible setup --state-dir DIR")
        else:
            add("state-dir", "State folder", "pass", str(sd))
        _disk_speed(host, s, add, measure)
    else:
        why = "--no-state-dir" if getattr(s, "no_state_dir", False) else "no state folder"
        if getattr(s, "state_off_yarn", False):
            why = settings_mod.yarn_state_reason(s)
        elif getattr(s, "state_off_ssd", False):
            why = "no local SSD detected for the default folder"
        add("state-dir", "State folder", "skip", f"the conversation cache stays in memory ({why})")
        if s.nvme_engram:
            _disk_speed(host, s, add, measure, target=s.model_folder, for_engram=True)
    _nvme_health_check(host, s, add, _proc_mounts(host))
    _nvme_read_rate_check(host, s, add, measure, nvme_read_check)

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
        add("venv", "Python environment", "skip", "not made yet: ./crucible setup makes it" if s.needs_venv else
            "not needed for these settings")
    out.extend(engine_results(s, rel=rel))
    if s.entry:
        _model_check(s, add, state, detail)
    _key_file_check(s, add)
    out.extend(ngram16_results(s))
    out.extend(ablation_results(s))
    out.extend(trunk_results(s))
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


def trunk_results(s):
    """The check of the full-k54 trunk (--nemo-trunk). The engine hashes the weights at its start, so this check reads
    their size only."""
    if not getattr(s, "full_trunk", False):
        return []
    title = "full-k54 trunk"
    if sidecars.complete(sidecars.TRUNK, s.trunk_dir, quick=True):
        return [CheckResult("nemo-trunk", title, "pass", str(s.trunk_dir))]
    if not (s.work / "config.json").exists():
        return [CheckResult("nemo-trunk", title, "skip", "not downloaded yet: ./crucible setup downloads it")]
    return [CheckResult("nemo-trunk", title, "fail", f"{s.trunk_dir} is missing or incomplete",
                        "Run ./crucible setup again: it downloads the files again. Or use the stock trunk: "
                        "./crucible setup --nemo-trunk stock", ("start",))]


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
    path = f" --path {shlex.quote(str(s.api_key_file))}"
    if problem is None:
        add("key-file", title, "pass", str(s.api_key_file))
    elif not os.path.lexists(s.api_key_file) and not (s.work / "config.json").exists():
        add("key-file", title, "skip", f"{s.api_key_file} is not made yet: ./crucible setup makes it")
    elif not os.path.lexists(s.api_key_file):
        add("key-file", title, "fail", f"{s.api_key_file} does not exist",
            f"Make the key: ./crucible api-key{path}",
            ("start",))
    else:
        if "chmod 600" in problem:
            fix = f"chmod 600 {s.api_key_file}"
        elif os.path.islink(s.api_key_file):  # --force refuses a link
            fix = f"Remove the link, then make the key: rm {shlex.quote(str(s.api_key_file))} && ./crucible api-key{path}"
        else:
            fix = f"Make a new key: ./crucible api-key{path} --force"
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


def main(host, s, as_json=False, measure=True, nvme_read_check=False):
    results = run_checks(host, s, measure=measure, nvme_read_check=nvme_read_check)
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
NO_MODEL_FIX = "Choose a model: ./crucible setup --model ALIAS (./crucible models lists them), or run ./crucible serve ALIAS."


def start_failures(host, s):
    """The failed checks that stop a start. Build-only checks (compiler, make) do not count. The files that a start reads count."""
    checks = run_checks(host, s)
    results = [r for r in checks if r.id not in ("venv", "engine", "pack")]
    fails = [r for r in results if r.status == "fail" and "start" in r.blocks and "build" not in r.blocks]
    fix = "Run ./crucible setup again: it repairs what is missing."
    if s.entry is None:
        fails.append(CheckResult("model", "Model", "fail", "no model is selected", NO_MODEL_FIX, ("start",)))
        return fails
    engine_checks = [r for r in checks if r.id == "engine"]
    if not any(r.status == "pass" for r in engine_checks):
        failed = next((r for r in engine_checks if r.status == "fail"), None)
        fails.append(failed or CheckResult("engine", "Engine is built", "fail", missing_engine(s) + " is missing",
                                           plugin_fix(s), ("start",)))
    state, detail = s.model_state()
    if state != "ok":
        what = "is missing" if state == "missing" else "is incomplete (" + detail + ")"
        name, folder = f"Model {s.model}", f"the model folder {s.ckpt or s.model_folder}"
        fails.append(CheckResult("pack", name, "fail", f"{folder} {what}", fix, ("start",)))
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
