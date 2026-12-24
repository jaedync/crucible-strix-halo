"""The doctor checks of the NVMe drives: SMART health and the read rate. Zero disk writes."""
import json
import math
import mmap
import os
import re
import stat
import time
from pathlib import Path

from .doctor_base import MIB, _int, _mount_for_path, _read, _server_alive

NVME_TEMP_WARN_C = 70.0
NVME_PERCENT_USED_WARN = 90
NVME_READ_FLOOR_MBPS = 1000
NVME_READ_SAMPLE_BYTES = 128 * MIB
NVME_READ_MIN_FILE_BYTES = 64 * MIB
NVME_READ_CHUNK_BYTES = 4 * MIB
_NVME_DEV_RE = re.compile(r"^(nvme\d+)(?:n\d+(?:p\d+)?)?$")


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
