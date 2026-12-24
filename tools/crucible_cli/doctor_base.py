"""The parts that every doctor check uses: the result row, units, and readers of /proc and /sys. Read only."""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import machine, service

GTT_PARAMS = machine.FULL.gtt_params          # the 128 GB class: "amdgpu.gttsize=126976 ttm.pages_limit=32505856"
GTT_MIN_BYTES = machine.FULL.gtt_min_bytes    # 130 GB: the tested machine shows about 133 GB
GB = 1_000_000_000
GIB = 1024 ** 3
MIB = 1024 ** 2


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


def _cards(host):
    base = Path(host.sysfs) / "class/drm"
    return sorted(base.glob("card*/device")) if base.is_dir() else []


def _vram_total(host):
    """The largest mem_info_vram_total of the amdgpu cards (the UMA frame buffer on Strix Halo), or None."""
    values = [v for v in (_int(c / "mem_info_vram_total") for c in _cards(host)) if v is not None]
    return max(values) if values else None


def _gb(n):
    return f"{n / GB:.1f} GB"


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


def _server_alive(host, s):
    """True when the server that this tool started runs, or the service is active or loads the model (the service writes no server.pid)."""
    if service.serving(host):
        return True
    try:
        pid = int((s.work / "server.pid").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    return bool(host.runner and host.runner.alive(pid))
