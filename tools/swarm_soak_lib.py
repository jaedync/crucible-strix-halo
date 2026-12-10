"""Helper utilities for tools/swarm_soak.py: synthetic data, PNGs, telemetry, HTTP client, and evaluation."""
import base64
from datetime import datetime, timedelta, timezone
import http.client
import json
import math
import os
from pathlib import Path
import random
import struct
import time
from urllib.parse import urlparse
import zlib
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

CHARS_PER_TOKEN = 3.58
FAULT_CLASSES = (
    "prefill_disconnect",
    "decode_disconnect",
    "slow_reader",
    "malformed_requests",
    "grammar_contention",
    "cache_eviction",
)
WORDS = (
    "alpha beta gamma delta value index buffer config request handler stream module parser "
    "token cache state result error check update return import class function method field "
    "record table query path file line count limit offset length string number object array"
).split()
TOOL_NAMES = (
    "read", "write", "edit", "bash", "grep", "find", "ls", "fetch", "search", "test",
    "build", "lint", "format", "diff", "commit", "status", "log", "blame", "open", "close",
    "rename", "move", "delete",
)


def in_blocked_day_window(now=None):
    """True when `now` falls inside 08:55 to 17:00 America/Chicago (5-min buffer before 09:00).

    Fails closed (returns True) if America/Chicago timezone data is unavailable (review S-C2).
    """
    dt = datetime.now(timezone.utc) if now is None else now
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if ZoneInfo is None:
        return True
    try:
        local = dt.astimezone(ZoneInfo("America/Chicago"))
    except Exception:
        return True
    return (local.hour == 8 and local.minute >= 55) or (9 <= local.hour < 17)


def make_png_data_url(width=512, height=512, seed=1):
    """Build a deterministic valid 24-bit RGB PNG data URL using Python stdlib only."""
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    rng = random.Random(seed)
    bg = (20 + (seed * 37) % 180, 40 + (seed * 53) % 160, 60 + (seed * 29) % 140)
    fg = (255 - bg[0], 220, 40)
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        c = fg if (y // 32 + seed) % 3 == 0 else bg
        row_bytes = bytes(c) * width
        if y == height // 2:
            marker = bytes((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)))
            row_bytes = marker + row_bytes[3:]
        rows.extend(row_bytes)
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=1)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def synthetic_lines(rng, chars):
    out, size = [], 0
    target = max(32, int(chars))
    while size < target:
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 10)))
        line = f"src/{rng.choice(WORDS)}_{rng.randint(0, 99)}/{rng.choice(WORDS)}.py:{rng.randint(1, 2000)}: {words}"
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)[:target]


def tool_specs(count=23, strict=False):
    rng = random.Random(-2)
    specs = []
    for idx in range(count):
        name = TOOL_NAMES[idx] if idx < len(TOOL_NAMES) else f"tool_{idx}"
        fn = dict(
            name=name,
            description=f"{name}: " + " ".join(rng.choice(WORDS) for _ in range(16)),
            parameters=dict(
                type="object", required=["path"], additionalProperties=False,
                properties=dict(path=dict(type="string", description="Target path"),
                                options=dict(type="string", description="Options")),
            ),
        )
        if strict:
            fn["strict"] = True
        specs.append(dict(type="function", function=fn))
    return specs


def oversized_tool_spec(nodes=16500):
    props = {f"f_{i}": dict(type="string") for i in range(nodes)}
    return [dict(type="function", function=dict(
        name="huge_tool",
        description="Oversized schema for SchemaLimitError check.",
        parameters=dict(type="object", properties=props, required=[]),
    ))]


def strict_json_schema(index):
    return dict(
        type="json_schema",
        json_schema=dict(
            name=f"soak_schema_{index}", strict=True,
            schema=dict(
                type="object", additionalProperties=False, required=["ok", "id"],
                properties=dict(ok=dict(type="boolean"), id=dict(type="integer"),
                                tag=dict(type="string", enum=[f"t{index}", f"u{index}"])),
            ),
        ),
    )


def chaos_schedule(seed, count, allow_restart=False):
    """Deterministic seeded list of fault class names covering all live fault classes."""
    rng = random.Random(seed)
    order = []
    while len(order) < count:
        block = list(FAULT_CLASSES)
        rng.shuffle(block)
        order.extend(block)
    result = order[:count]
    if allow_restart and count >= 8:
        result[count // 2] = "planned_restart"
    return result


def memavailable_mib(path="/proc/meminfo"):
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def memtotal_mib(path="/proc/meminfo"):
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def pid_starttime(pid):
    """Return Linux /proc/<pid>/stat starttime token for a live non-zombie process, else None."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        with open(f"/proc/{pid}/stat") as handle:
            rest = handle.read().rsplit(")", 1)[1].split()
        return None if rest[0] in ("Z", "X") else rest[19]
    except (OSError, IndexError, ValueError):
        return None


def live_descendants(root_pid):
    """Return {pid: starttime} for root_pid and all live non-zombie descendants (PID-reuse safe)."""
    if isinstance(root_pid, bool) or not isinstance(root_pid, int) or root_pid <= 0:
        return {}
    kids, starts = {}, {}
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            try:
                with open(f"/proc/{pid}/stat") as handle:
                    rest = handle.read().rsplit(")", 1)[1].split()
                if rest[0] not in ("Z", "X"):
                    starts[pid] = rest[19]
                    kids.setdefault(int(rest[1]), []).append(pid)
            except (OSError, IndexError, ValueError):
                continue
    except OSError:
        st = pid_starttime(root_pid)
        return {root_pid: st} if st is not None else {}
    out, stack = {}, [root_pid]
    while stack:
        pid = stack.pop()
        if pid not in out and pid in starts:
            out[pid] = starts[pid]
            stack.extend(kids.get(pid, ()))
    return out


def live_pgrp_members(pgid, *, uid=None, sid=None, exclude_pid=None):
    """Return {pid: starttime} for live non-zombie processes of `uid` in process group `pgid` and session `sid`."""
    if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid <= 0:
        return {}
    if uid is None:
        uid = os.getuid()
    if sid is None:
        sid = os.getsid(0)
    if exclude_pid is None:
        exclude_pid = os.getpid()
    out = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == exclude_pid:
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            with open(f"/proc/{pid}/stat") as handle:
                rest = handle.read().rsplit(")", 1)[1].split()
            if rest[0] in ("Z", "X"):
                continue
            if int(rest[2]) == pgid and int(rest[3]) == sid:
                out[pid] = rest[19]
        except (OSError, IndexError, ValueError):
            continue
    return out


def live_marked_processes(mark, *, uid=None, exclude_pid=None):
    """Return {pid: starttime} for live processes of `uid` carrying `mark=` in environ, plus their descendants."""
    if not isinstance(mark, str) or not mark:
        return {}
    if uid is None:
        uid = os.getuid()
    if exclude_pid is None:
        exclude_pid = os.getpid()
    want = (mark + "=").encode("utf-8")
    kids, starts, tops = {}, {}, []
    try:
        names = os.listdir("/proc")
    except OSError:
        return {}
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == exclude_pid:
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            with open(f"/proc/{pid}/stat") as handle:
                rest = handle.read().rsplit(")", 1)[1].split()
            if rest[0] in ("Z", "X"):
                continue
            starts[pid] = rest[19]
            kids.setdefault(int(rest[1]), []).append(pid)
            with open(f"/proc/{pid}/environ", "rb") as env_handle:
                if any(entry.startswith(want) for entry in env_handle.read().split(b"\0")):
                    tops.append(pid)
        except (OSError, IndexError, ValueError):
            continue
    out, stack = {}, list(tops)
    while stack:
        pid = stack.pop()
        if pid not in out and pid in starts:
            out[pid] = starts[pid]
            stack.extend(kids.get(pid, ()))
    return out


def signal_pid_map(pid_map, sig):
    """Send sig to each pid in {pid: starttime} only if its starttime still matches (no PID-reuse kill)."""
    for pid, expected_start in pid_map.items():
        if pid_starttime(pid) == expected_start:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass


def child_pids(root_pid):
    if root_pid is None:
        return []
    desc = live_descendants(root_pid)
    return list(desc.keys()) if desc else ([root_pid] if pid_starttime(root_pid) is not None else [])


def _is_finite_number(val):
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _is_nonneg_int(val):
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def tree_rss_breakdown_mib(root_pid):
    """Return dict(rss_mib, rss_anon_mib, rss_file_mib, rss_shmem_mib, rss_heap_mib) for process tree."""
    empty = dict(rss_mib=None, rss_anon_mib=None, rss_file_mib=None, rss_shmem_mib=None, rss_heap_mib=None)
    if isinstance(root_pid, bool) or not isinstance(root_pid, int) or root_pid <= 0:
        return empty
    totals = {"VmRSS:": 0, "RssAnon:": 0, "RssFile:": 0, "RssShmem:": 0}
    found = {"VmRSS:": False, "RssAnon:": False, "RssFile:": False, "RssShmem:": False}
    for pid in child_pids(root_pid):
        try:
            with open(f"/proc/{pid}/status") as handle:
                seen_in_pid = 0
                for line in handle:
                    for prefix in totals:
                        if line.startswith(prefix):
                            totals[prefix] += int(line.split()[1])
                            found[prefix] = True
                            seen_in_pid += 1
                            break
                    if seen_in_pid == len(totals):
                        break
        except (OSError, ValueError, IndexError):
            continue
    anon_kb = totals["RssAnon:"]
    shmem_kb = totals["RssShmem:"] if found["RssShmem:"] else 0
    return dict(
        rss_mib=round(totals["VmRSS:"] / 1024.0, 2) if found["VmRSS:"] else None,
        rss_anon_mib=round(anon_kb / 1024.0, 2) if found["RssAnon:"] else None,
        rss_file_mib=round(totals["RssFile:"] / 1024.0, 2) if found["RssFile:"] else None,
        rss_shmem_mib=round(totals["RssShmem:"] / 1024.0, 2) if found["RssShmem:"] else None,
        rss_heap_mib=round((anon_kb + shmem_kb) / 1024.0, 2) if found["RssAnon:"] else None,
    )


def tree_rss_mib(root_pid):
    """Total VmRSS (MiB) of root_pid and its live descendants, or None if unavailable."""
    return tree_rss_breakdown_mib(root_pid)["rss_mib"]


def gpu_memory_mib():
    """Return (vram_mib, gtt_mib) from amdgpu sysfs if present, else (None, None)."""
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return None, None
    for card in sorted(drm.glob("card[0-9]*/device")):
        vram_p, gtt_p = card / "mem_info_vram_used", card / "mem_info_gtt_used"
        if vram_p.is_file() and gtt_p.is_file():
            try:
                vram = round(int(vram_p.read_text().strip()) / (1024.0 * 1024.0), 2)
                gtt = round(int(gtt_p.read_text().strip()) / (1024.0 * 1024.0), 2)
                return vram, gtt
            except (OSError, ValueError):
                continue
    return None, None


def _ols_slope(pts):
    if len(pts) < 2:
        return None
    n = len(pts)
    mean_x = sum(x for x, _ in pts) / n
    mean_y = sum(y for _, y in pts) / n
    denom = sum((x - mean_x) ** 2 for x, _ in pts)
    if not math.isfinite(denom) or denom <= 0.0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in pts) / denom
    return slope if math.isfinite(slope) else None


def _segment_rss_slope(samples, start_elapsed_s, key):
    segments = []
    cur_seg_id = object()
    for s in samples:
        if not isinstance(s, dict):
            continue
        raw_t = s.get("elapsed_s", 0.0)
        val = s.get(key)
        if not _is_finite_number(raw_t) or not _is_finite_number(val):
            continue
        has_seg = ("restart_epoch" in s) or ("server_pid" in s)
        seg_id = (s.get("restart_epoch"), s.get("server_pid")) if has_seg else None
        if not segments or seg_id != cur_seg_id:
            cur_seg_id = seg_id
            segments.append((s.get("restart_epoch"), float(raw_t), []))
        segments[-1][2].append((float(raw_t), float(val)))
    min_span_s = 60.0 if start_elapsed_s >= 60.0 else 0.0
    slopes = []
    for seg_idx, (epoch, seg_start, raw_pts) in enumerate(segments):
        is_restarted = seg_idx > 0 or (isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0)
        cutoff = (seg_start + start_elapsed_s) if is_restarted else start_elapsed_s
        post = [(t / 3600.0, y) for t, y in raw_pts if t >= cutoff]
        if len(post) < 2:
            continue
        span_s = (max(x for x, _ in post) - min(x for x, _ in post)) * 3600.0
        if not math.isfinite(span_s) or span_s < min_span_s:
            continue
        slope = _ols_slope(post)
        if slope is not None and math.isfinite(slope):
            slopes.append(slope)
    return round(max(slopes), 4) if slopes else None


def rss_slope_mib_per_hour(samples, start_elapsed_s=7200.0, metric_key=None):
    """Worst-case per-segment post-warmup OLS slope (MiB/hour), preferring non-file RSS and never bridging restarts."""
    if metric_key is not None:
        return _segment_rss_slope(samples, start_elapsed_s, metric_key)
    for key in ("rss_heap_mib", "rss_anon_mib", "rss_mib"):
        slope = _segment_rss_slope(samples, start_elapsed_s, key)
        if slope is not None:
            return slope
    return None


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 4)


def evaluate_soak(summary, mem_floor_mib=16384.0, max_rss_slope=2.0, min_replay_hit_rate=0.95,
                  max_non_cacheable_rate=0.05):
    """Evaluate all Track 3B pass/fail criteria (fail-closed on missing metrics or zero work; review S-H1)."""
    failures = []
    zero_rules = (
        ("fatal_errors", "fatal engine error"),
        ("unexpected_restarts", "unexpected server restart"),
        ("stuck_slots", "stuck slot exceeded threshold"),
        ("lease_mismatches", "lease or slot-multiset mismatch"),
        ("http_500_count", "unhandled HTTP 500 response"),
        ("healthy_errors", "healthy worker turn error"),
        ("chaos_failures", "injected fault check failed"),
        ("zero_cache_failures", "repeat-turn cache hit regression"),
        ("canary_drifts", "deterministic canary output drift"),
        ("shutdown_failures", "unclean SIGTERM shutdown or orphan process"),
        ("worker_exceptions", "unexpected worker or chaos thread exception"),
    )
    for key, reason in zero_rules:
        if key not in summary or summary[key] is None:
            failures.append(dict(metric=key, value=None, limit=0, reason=f"missing required metric: {key}"))
        elif summary[key] > 0:
            failures.append(dict(metric=key, value=summary[key], limit=0, reason=reason))
    for key, reason in (("healthy_turns", "no completed healthy turns"),
                        ("telemetry_samples", "no telemetry samples recorded"),
                        ("canary_probes", "no canary probes executed")):
        val = summary.get(key)
        if val is None or val < 1:
            failures.append(dict(metric=key, value=val, limit=1, reason=reason))
    if min_replay_hit_rate > 0:
        r_hits = summary.get("replay_hits")
        r_misses = summary.get("replay_misses")
        has_valid_replay = _is_nonneg_int(r_hits) and _is_nonneg_int(r_misses)
        cache_hits_val = summary.get("cache_hits")
        has_cache_hits = _is_nonneg_int(cache_hits_val) and cache_hits_val > 0
        if (r_hits is not None or r_misses is not None) and not has_valid_replay:
            failures.append(dict(
                metric="replay_hit_rate", value=None, limit=min_replay_hit_rate,
                reason="invalid replay_hits/replay_misses counter",
            ))
        elif has_cache_hits and (not has_valid_replay or (r_hits + r_misses) == 0):
            failures.append(dict(
                metric="replay_hit_rate", value=None, limit=min_replay_hit_rate,
                reason="missing or zero replay_hits/replay_misses while cache_hits > 0",
            ))
        elif has_valid_replay and (r_hits + r_misses) > 0:
            rate = r_hits / (r_hits + r_misses)
            if rate < min_replay_hit_rate:
                failures.append(dict(
                    metric="replay_hit_rate", value=round(rate, 4), limit=min_replay_hit_rate,
                    reason="multi-turn session_replay hit rate below threshold",
                ))
        by_kind = summary.get("replay_by_kind")
        if by_kind is not None:
            if not isinstance(by_kind, dict):
                failures.append(dict(
                    metric="replay_hit_rate", value=None, limit=min_replay_hit_rate,
                    reason="invalid replay_by_kind mapping",
                ))
            else:
                for kind, counts in sorted(by_kind.items()):
                    if not isinstance(counts, dict):
                        failures.append(dict(
                            metric=f"replay_hit_rate_{kind}", value=None, limit=min_replay_hit_rate,
                            reason=f"invalid {kind}-worker replay counters",
                        ))
                        continue
                    kh = counts.get("hits", 0)
                    km = counts.get("misses", 0)
                    if not _is_nonneg_int(kh) or not _is_nonneg_int(km):
                        failures.append(dict(
                            metric=f"replay_hit_rate_{kind}", value=None, limit=min_replay_hit_rate,
                            reason=f"invalid {kind}-worker replay counters",
                        ))
                        continue
                    ktotal = kh + km
                    if ktotal > 0 and (ktotal >= 10 or kh == 0):
                        krate = kh / ktotal
                        if krate < min_replay_hit_rate:
                            failures.append(dict(
                                metric=f"replay_hit_rate_{kind}", value=round(krate, 4), limit=min_replay_hit_rate,
                                reason=f"{kind}-worker multi-turn session_replay hit rate below threshold",
                            ))
        # R1-H1: fail closed if outer-whitespace / non-cacheable skips suppress replay checks or exceed ceiling.
        nv_turns = summary.get("non_vision_turns_by_kind")
        nc_total = summary.get("non_cacheable_replies")
        nc_by_kind = summary.get("non_cacheable_by_kind")
        if nc_total is not None and not _is_nonneg_int(nc_total):
            failures.append(dict(metric="non_cacheable_rate", value=None, limit=max_non_cacheable_rate,
                                 reason="invalid non_cacheable_replies counter"))
        if nc_by_kind is not None and not isinstance(nc_by_kind, dict):
            failures.append(dict(metric="non_cacheable_rate", value=None, limit=max_non_cacheable_rate,
                                 reason="invalid non_cacheable_by_kind mapping"))
        if nv_turns is not None:
            if not isinstance(nv_turns, dict):
                failures.append(dict(metric="non_cacheable_rate", value=None, limit=max_non_cacheable_rate,
                                     reason="invalid non_vision_turns_by_kind mapping"))
            else:
                total_nv = 0
                for kind, kturns in sorted(nv_turns.items()):
                    if not _is_nonneg_int(kturns):
                        failures.append(dict(metric=f"non_cacheable_rate_{kind}", value=None,
                                             limit=max_non_cacheable_rate,
                                             reason=f"invalid {kind}-worker turn counter"))
                        continue
                    total_nv += kturns
                    if kturns >= 20:
                        k_counts = by_kind.get(kind) if isinstance(by_kind, dict) else None
                        k_checks = 0
                        if isinstance(k_counts, dict):
                            kh_v, km_v = k_counts.get("hits", 0), k_counts.get("misses", 0)
                            if _is_nonneg_int(kh_v) and _is_nonneg_int(km_v):
                                k_checks = kh_v + km_v
                        if k_checks == 0:
                            failures.append(dict(
                                metric=f"replay_checks_{kind}", value=0, limit=1,
                                reason=f"zero replay checks for active {kind} worker despite {kturns} turns",
                            ))
                        if isinstance(nc_by_kind, dict):
                            k_nc = nc_by_kind.get(kind, 0)
                            if not _is_nonneg_int(k_nc):
                                failures.append(dict(metric=f"non_cacheable_rate_{kind}", value=None,
                                                     limit=max_non_cacheable_rate,
                                                     reason=f"invalid {kind}-worker non_cacheable counter"))
                            elif k_nc / kturns > max_non_cacheable_rate:
                                failures.append(dict(
                                    metric=f"non_cacheable_rate_{kind}", value=round(k_nc / kturns, 4),
                                    limit=max_non_cacheable_rate,
                                    reason=f"{kind}-worker non-cacheable reply rate exceeded ceiling",
                                ))
                if total_nv >= 20:
                    if has_valid_replay and (r_hits + r_misses) == 0:
                        failures.append(dict(
                            metric="replay_hit_rate", value=None, limit=min_replay_hit_rate,
                            reason=f"zero replay checks despite {total_nv} non-vision turns",
                        ))
                    if _is_nonneg_int(nc_total) and (nc_total / total_nv) > max_non_cacheable_rate:
                        failures.append(dict(
                            metric="non_cacheable_rate", value=round(nc_total / total_nv, 4),
                            limit=max_non_cacheable_rate,
                            reason="non-cacheable reply rate exceeded ceiling",
                        ))
    if summary.get("rss_heap_slope_mib_per_hour") is not None:
        slope_key = "rss_heap_slope_mib_per_hour"
        slope = summary["rss_heap_slope_mib_per_hour"]
    elif summary.get("rss_anon_slope_mib_per_hour") is not None:
        slope_key = "rss_anon_slope_mib_per_hour"
        slope = summary["rss_anon_slope_mib_per_hour"]
    else:
        slope_key = "rss_slope_mib_per_hour"
        slope = summary.get("rss_slope_mib_per_hour")
    if slope is not None:
        if not _is_finite_number(slope):
            failures.append(dict(metric=slope_key, value=slope, limit=max_rss_slope,
                                 reason="invalid RSS growth slope"))
        elif slope > max_rss_slope:
            failures.append(dict(metric=slope_key, value=slope, limit=max_rss_slope,
                                 reason="RSS growth slope exceeded limit"))
    elif summary.get("rss_slope_required") is True:
        failures.append(dict(metric="rss_slope_mib_per_hour", value=None, limit=max_rss_slope,
                             reason="missing steady-state RSS slope on managed run exceeding warmup"))
    if mem_floor_mib > 0:
        min_mem = summary.get("min_mem_available_mib")
        if min_mem is None:
            failures.append(dict(metric="min_mem_available_mib", value=None, limit=mem_floor_mib,
                                 reason="missing MemAvailable telemetry"))
        elif min_mem < mem_floor_mib:
            failures.append(dict(metric="min_mem_available_mib", value=min_mem, limit=mem_floor_mib,
                                 reason="MemAvailable dropped below floor"))
    return dict(verdict="FAIL" if failures else "PASS", failures=failures)


def http_target(url):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"url must start with http:// or https:// and include a host: {url!r}")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    return parsed.hostname, port


def host_header(host, port):
    """RFC 3986 Host header value, bracketing IPv6 literals (review S-M3)."""
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def validate_target_port(url=None, port=None):
    """Refuse port 8790 (daily production engine) across both --port and --url (review S-C1)."""
    if port == 8790:
        raise ValueError("Port 8790 is reserved for the daily engine; use an isolated soak port such as 8794.")
    if url is not None:
        _, parsed_port = http_target(url)
        if parsed_port == 8790:
            raise ValueError("Port 8790 is reserved for the daily engine; use an isolated soak port such as 8794.")


def fetch_json(url, path, timeout=5.0):
    host, port = http_target(url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(body) if body else {}
    finally:
        conn.close()


def _read_sse(resp, start, result, progress_cb):
    last_chunk_t = None
    saw_done = False
    saw_finish = False
    tc_by_idx = {}
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            saw_done = True
            break
        now = time.monotonic()
        if progress_cb is not None:
            progress_cb(now)
        chunk = json.loads(line[6:])
        if isinstance(chunk.get("error"), dict):
            result["error"] = str(chunk["error"].get("message"))[:300]
        usage = chunk.get("usage")
        if usage:
            details = usage.get("prompt_tokens_details") or {}
            result["prompt_tokens"] = usage.get("prompt_tokens")
            result["completion_tokens"] = usage.get("completion_tokens")
            result["cached_tokens"] = details.get("cached_tokens", usage.get("cached_tokens"))
        for choice in chunk.get("choices") or ():
            if choice.get("finish_reason"):
                saw_finish = True
                result["finish_reason"] = choice["finish_reason"]
            delta = choice.get("delta") or {}
            delta_tcs = delta.get("tool_calls") or ()
            if delta_tcs:
                for tc in delta_tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index", 0)
                    entry = tc_by_idx.setdefault(
                        idx, dict(id="", type="function", function=dict(name="", arguments=""))
                    )
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    if tc.get("type"):
                        entry["type"] = str(tc["type"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
            if delta.get("content") or delta.get("reasoning_content") or delta_tcs:
                if result["ttft_s"] is None:
                    result["ttft_s"] = now - start
                elif last_chunk_t is not None:
                    result["itls_ms"].append((now - last_chunk_t) * 1000.0)
                last_chunk_t = now
            result["content"] += delta.get("content") or ""
            result["reasoning"] += delta.get("reasoning_content") or ""
    result["tool_calls"] = [tc_by_idx[i] for i in sorted(tc_by_idx)]
    if not result["error"]:
        if not saw_done and not saw_finish:
            result["error"] = "truncated SSE stream (missing [DONE])"
        elif not (result["content"] or result["reasoning"] or result["tool_calls"]):
            result["error"] = "empty SSE completion"


def post_chat_stream(url, body, timeout=300.0, progress_cb=None):
    """POST /v1/chat/completions with SSE parsing and per-chunk ITL measurement."""
    host, port = http_target(url)
    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    start = time.monotonic()
    result = dict(
        status=0, content="", reasoning="", tool_calls=[], finish_reason=None,
        prompt_tokens=None, cached_tokens=None, completion_tokens=None,
        ttft_s=None, itls_ms=[], error=None, seconds=0.0,
    )
    try:
        conn.request("POST", "/v1/chat/completions", body=payload,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        resp = conn.getresponse()
        result["status"] = resp.status
        if resp.status != 200:
            result["error"] = f"HTTP {resp.status}: " + resp.read().decode("utf-8", errors="replace")[:300]
            return result
        if not body.get("stream", False):
            data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage") or {}
            choice0 = (data.get("choices") or [{}])[0]
            msg = choice0.get("message") or {}
            result["content"] = msg.get("content") or ""
            result["reasoning"] = msg.get("reasoning_content") or ""
            result["tool_calls"] = list(msg.get("tool_calls") or ())
            result["finish_reason"] = choice0.get("finish_reason")
            result["prompt_tokens"] = usage.get("prompt_tokens")
            result["completion_tokens"] = usage.get("completion_tokens")
            result["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", usage.get("cached_tokens"))
            result["ttft_s"] = time.monotonic() - start
            return result
        _read_sse(resp, start, result, progress_cb)
        return result
    finally:
        result["seconds"] = time.monotonic() - start
        conn.close()
