"""The doctor checks of the known Strix Halo host traps. They only read /proc and /sys."""
import re
from pathlib import Path

from . import rocm
from .doctor_base import GIB, MIB, _int, _mount_for_path, _proc_mounts, _read, _vram_total
from .doctor_fixes import kernel_fix

ZFS_ARC_WARN_BYTES = 8 * GIB
TMPFS_TMP_WARN_BYTES = 4 * GIB
UMA_WARN_BYTES = 1024 * MIB
DEV_SHM_MIN_BYTES = 2 * GIB
GFX_PIPE1_ISSUE = "https://github.com/ROCm/amdgpu/issues/251"
GFX_PIPE1_FIXED_7_3 = 11   # Linux 7.3.11 and 7.4 turn off gfx pipe1 again (upstream 8125240b6d69)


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


def _has_gfx_pipe1(major, minor, patch, is_rc):
    """True for the mainline kernels that use the second gfx pipe: 7.3 to 7.3.10, and each 7.4 release candidate."""
    if (major, minor) == (7, 3):
        return patch < GFX_PIPE1_FIXED_7_3
    return (major, minor) == (7, 4) and patch == 0 and is_rc


def _gfx_pipe1_check(host, add):
    """The gfx_0.1.0 ring timeouts of Linux 7.3 on gfx1151. No row for another GPU or an unknown kernel version."""
    release = _read(Path(host.proc) / "sys/kernel/osrelease")
    version = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", release or "")
    if version is None or not host.platform.startswith("linux") or "gfx1151" not in rocm.kfd_gfx(host):
        return
    major, minor, patch = (int(x or 0) for x in version.groups())
    title = "Linux kernel gfx pipe1 on gfx1151"
    if not _has_gfx_pipe1(major, minor, patch, bool(re.search(r"[-.]rc\d", release))):
        add("gfx-pipe1", title, "pass", f"Linux {release}")
        return
    add("gfx-pipe1", title, "warn",
        f"Linux {release} can stop the GPU with 'ring gfx_0.1.0 timeout' errors, mostly when a desktop or a game runs",
        "Use Linux 7.3.11 or later, Linux 7.4 or later, or Linux 7.2. As an alternative, use a 7.3 kernel with the patch "
        "\"drm/amdgpu/gfx11: disable gfx pipe1 support\".\n"
        "If your distribution kernel has this patch, ignore this warning.\n"
        f"Details: {GFX_PIPE1_ISSUE}")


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
