"""The GTT host rule: is the GPU memory limit (GTT) of this machine large enough? One pure function, gtt_verdict.

./crucible doctor uses it for its "GPU memory limit (GTT)" line. A container host check uses the same rule. It reads
only sysfs and /proc/meminfo, not the kernel command line. tests/data/host_check/gtt_vectors.json holds the test
vectors. tests/test_host_check.py reads them, and a port of the rule to another language can read the same file.

Inputs:
- gtt_total_bytes: the mem_info_gtt_total values (bytes) of /sys/class/drm/card*/device. None or 0: a value that could not
  be read. The largest value counts.
- memtotal_kb: MemTotal of /proc/meminfo in KiB, or None. It gives the memory class (machine.fit); None gives the
  128 GB class.
- pack: a pack name ("4.05", "3.05", "4.18") or None. With a pack, the pack must be one of the packs of the class.
  The doctor gives no pack: its memory line checks the pack.
- container: True for a check that cannot see the kernel command line or the doctor. Then "no value" is a warning,
  not a failure: the engine still checks the real free memory at start.
- params_on_cmdline: True when /proc/cmdline holds amdgpu.gttsize and ttm.pages_limit; None or False when not.

The rule, in order:
1. No value: fail (container: warn), code "no-gtt".
2. A pack that the class does not hold: fail, code "pack".
3. The largest value below the minimum of the class (machine.Fit.gtt_min_bytes): fail, code "gtt-low".
4. Else pass, code "ok".
"""
from dataclasses import dataclass
from pathlib import Path

from . import machine, packs

STATUSES = ("pass", "warn", "fail")
CODES = ("ok", "no-gtt", "pack", "gtt-low")
GB = 1_000_000_000
MIN_MAX_MAP_COUNT = 524288
RECOMMENDED_MAX_MAP_COUNT = 1048576

_IMMUTABLE_VARIANTS = frozenset({
    "bazzite", "silverblue", "kinoite", "sericea", "onyx", "sway-atomic", "budgie-atomic", "iot",
})

NO_GTT = "no amdgpu memory value found in /sys/class/drm"
NO_GTT_CONTAINER = NO_GTT + ". The engine checks the free memory at start."
WHY = "The GPU of Strix Halo uses the system memory, and Linux lets it use only part of it by default. "
FULL_NEED = "The 4.05 pack with 4 long sessions needs about 133 GB."
ON_CMDLINE = " The two parameters are on the command line already: restart if you changed them just now."


@dataclass(frozen=True)
class Distro:
    id: str           # arch | ubuntu | debian | fedora | bazzite | ostree | linux
    name: str
    version_id: str = ""
    immutable: bool = False


GENERIC_LINUX = Distro("linux", "Linux", "", False)


def _strip_quotes(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def parse_os_release(text, ostree_booted=False):
    """Parse /etc/os-release text into a Distro. Pure and injectable for unit tests."""
    kv = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        kv[key.strip()] = _strip_quotes(val)
    raw_id = kv.get("ID", "").lower()
    id_like = set(kv.get("ID_LIKE", "").lower().split())
    variant = kv.get("VARIANT_ID", "").lower()
    name = kv.get("PRETTY_NAME") or kv.get("NAME") or "Linux"
    ver = kv.get("VERSION_ID", "")
    is_bazzite = raw_id == "bazzite" or "bazzite" in variant or "bazzite" in name.lower()
    is_ostree = bool(ostree_booted) or variant in _IMMUTABLE_VARIANTS
    if is_bazzite:
        return Distro("bazzite", name if name != "Linux" else "Bazzite", ver, True)
    if is_ostree:
        return Distro("ostree", name if name != "Linux" else "Fedora Atomic", ver, True)
    if raw_id == "arch" or "arch" in id_like:
        return Distro("arch", name if name != "Linux" else "Arch Linux", ver, False)
    if raw_id == "ubuntu" or "ubuntu" in id_like:
        return Distro("ubuntu", name if name != "Linux" else "Ubuntu", ver, False)
    if raw_id == "debian" or "debian" in id_like:
        return Distro("debian", name if name != "Linux" else "Debian", ver, False)
    if raw_id == "fedora" or "fedora" in id_like:
        return Distro("fedora", name if name != "Linux" else "Fedora", ver, False)
    return Distro("linux", name, ver, False)


def detect_distro(host):
    """Detect the Linux distribution from host.etc/os-release and host.run_dir/ostree-booted."""
    etc = Path(getattr(host, "etc", Path("/etc")))
    run_dir = Path(getattr(host, "run_dir", Path("/run")))
    ostree = (run_dir / "ostree-booted").exists()
    candidates = [etc / "os-release"]
    if etc == Path("/etc"):
        candidates.append(Path("/usr/lib/os-release"))
    for path in candidates:
        try:
            return parse_os_release(path.read_text(errors="replace"), ostree_booted=ostree)
        except OSError:
            continue
    return Distro("ostree", "Linux (OSTree)", "", True) if ostree else GENERIC_LINUX


@dataclass(frozen=True)
class Verdict:
    status: str   # pass, warn or fail
    code: str     # one of CODES
    reason: str   # the text for the user
    params: str   # the two kernel parameters for this machine (the fix of a "gtt-low" failure)

    def as_dict(self):
        return {"status": self.status, "code": self.code, "reason": self.reason, "params": self.params}


def gb_text(n):
    """133143986176 -> "133.1 GB" (decimal GB, one decimal)."""
    return f"{n / GB:.1f} GB"


def gtt_verdict(gtt_total_bytes, memtotal_kb, pack=None, container=False, params_on_cmdline=None):
    """The verdict of the GTT rule (see the module text)."""
    if pack is not None and pack not in packs.PACKS:
        raise ValueError(f"unknown pack {pack!r}; known: {', '.join(packs.PACKS)}")
    fit = machine.fit(memtotal_kb)
    values = [t for t in gtt_total_bytes if t]
    if not values:
        return Verdict("warn" if container else "fail", "no-gtt", NO_GTT_CONTAINER if container else NO_GTT,
                       fit.gtt_params)
    if pack is not None and pack not in fit.packs:
        if fit.packs:
            reason = f"the {pack} pack needs a 128 GB machine. On a {fit.name} machine, use the 3.05 pack."
        elif fit.supported:
            reason = (f"the {pack} pack does not fit a {fit.name} machine. Use a model for {fit.name}: "
                      f"{', '.join(packs.PICKS[fit.name][:2])}.")
        else:
            reason = machine.refusal(memtotal_kb)
        return Verdict("fail", "pack", reason, fit.gtt_params)
    best = max(values)
    if best >= fit.gtt_min_bytes:
        return Verdict("pass", "ok", gb_text(best), fit.gtt_params)
    gttsize_mib = fit.gtt_params.split()[0].split("=")[1]
    need = FULL_NEED if fit is machine.FULL else f"On a {fit.name} machine, set the limit to {gttsize_mib} MiB."
    note = ON_CMDLINE if params_on_cmdline else ""
    return Verdict("fail", "gtt-low", f"the limit is {gb_text(best)}. {WHY}{need}{note}", fit.gtt_params)
