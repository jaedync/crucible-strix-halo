#!/usr/bin/env python3
"""24-hour multi-agent swarm soak driver (Track 3B reliability).

Exercises mixed long and short stream slots, interleaved vision inputs, XML tool calls,
conversation cache spills/evictions, deterministic 7-class fault injection, periodic
telemetry JSONL sampling, hourly greedy canary probes, and strict pass/fail gating.

Runs against an existing server (--url) or manages a Crucible server on an isolated port
(--tree/--engine/--checkpoint, default port 8794, never 8790). Refuses to run inside the
09:00-17:00 America/Chicago daily engine window unless --allow-day-window is set.
When launching under `gpu-run ... | tee <log>`, enable `set -o pipefail` so preemption exit
code 79 is not masked as 0.

For turns scored by replay_hit_rate, replay_previous_prompt_tokens sums the prior
prompt lengths. replay_shortfall_tokens sums the part of each prior prompt outside
the reported cached prefix. Both are null without checks. replay_by_kind breaks
these totals down by worker type. A missing prompt count, deliberate eviction or
restart breaks the comparison. Invalid token counts are worker errors.

Exit codes: 0 PASS, 1 FAIL, 2 ERROR.
"""
import argparse
from collections import deque
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

from swarm_soak_lib import (
    CHARS_PER_TOKEN, FAULT_CLASSES, chaos_schedule, child_pids, evaluate_soak,
    fetch_json, gpu_memory_mib, host_header, http_target, in_blocked_day_window, live_descendants,
    live_marked_processes, live_pgrp_members, make_png_data_url, memavailable_mib, memtotal_mib,
    oversized_tool_spec, percentile, pid_starttime, post_chat_stream, rss_slope_mib_per_hour,
    signal_pid_map, strict_json_schema, synthetic_lines, tool_specs, tree_rss_breakdown_mib,
    tree_rss_mib, validate_target_port,
)

PORT = 8794
MAX_CONVERSATION_CACHE_MIB = 131072
DEFAULT_CONVERSATION_CACHE_MIB_128G = 24576
DEFAULT_CONVERSATION_CACHE_MIB_SMALL = 4096
PREEMPT_GRACE_S = 2.0
PREEMPT_JOIN_BUDGET_S = 0.25
# Runs in a clean single-threaded process after execve() (avoiding multithreaded preexec_fn hazards),
# binds PR_SET_PDEATHSIG(SIGKILL) so even a SIGTERM-ignoring server dies on driver SIGKILL, and
# execs the server in-place keeping the exact same PID, PGID, and caller session ID.
_PDEATHSIG_TRAMPOLINE = (
    "import ctypes, os, signal, sys; "
    "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT}); "
    "libc = ctypes.CDLL('libc.so.6', use_errno=True); "
    "libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]; "
    "libc.prctl.restype = ctypes.c_int; "
    "rc = libc.prctl(1, signal.SIGKILL, 0, 0, 0); "
    "rc == 0 or os._exit(127); "
    "os.getppid() == int(sys.argv[1]) or os._exit(128 + int(signal.SIGKILL)); "
    "os.execvp(sys.argv[2], sys.argv[2:])"
)
SWARM_SERVER_ARGS = (
    "--streams 3 --ctx 131072 --short-streams 2 --short-ctx 16384 --prefill 4096 "
    "--state-dir /tmp/soak-state --state-disk-gib 8 "
    "--state-disk-write-gib-per-day 24 --default-thinking on --thinking-answer-room 1024 "
    "--clamp-max-tokens --max-body-mib 16 --vision"
)
LEASE_LEAK_RE = re.compile(r"(_kept|lease mismatch|slot multiset|fatal engine)", re.I)

def _crucible_bin(tree: Path) -> str:
    binary = Path(tree) / "build" / "crucible"
    return str(binary.resolve()) if binary.is_file() else "crucible"


class _PreemptedStartError(RuntimeError):
    """Raised when managed server startup is interrupted by SIGTERM/SIGINT."""


class _SignalRelay:
    """Async-signal-safe SIGTERM/SIGINT relay via non-blocking os.pipe() (avoids Event.set() lock deadlock)."""

    def __init__(self, stop_ev: threading.Event, preempt_ev: threading.Event, on_signal=None):
        self._stop_ev = stop_ev
        self._preempt_ev = preempt_ev
        self._on_signal_cb = on_signal
        self._done_ev = threading.Event()
        self.signal_num: int | None = None
        self.stopped_by_signal = False
        self._r_fd, self._w_fd = os.pipe()
        os.set_blocking(self._r_fd, False)
        os.set_blocking(self._w_fd, False)
        self._old_sigterm = None
        self._old_sigint = None
        self._installed = False
        self._closed = False
        self._thread = None

    @property
    def done_ev(self) -> threading.Event:
        return self._done_ev

    def start(self):
        r_fd, w_fd = self._r_fd, self._w_fd

        def _relay_loop():
            while not self._done_ev.is_set():
                try:
                    ready, _, _ = select.select([r_fd], [], [], 0.2)
                except (OSError, ValueError):
                    return
                if not ready:
                    continue
                try:
                    data = os.read(r_fd, 64)
                except BlockingIOError:
                    continue
                except OSError:
                    return
                if not data:
                    return
                sig_byte = next((b for b in data if b != 0), None)
                if sig_byte is not None:
                    if self.signal_num is None:
                        self.signal_num = int(sig_byte)
                    self.stopped_by_signal = True
                    # Set events from this normal thread (never from signal handler context).
                    self._preempt_ev.set()
                    self._stop_ev.set()
                    if self._on_signal_cb is not None:
                        self._on_signal_cb(self.signal_num)
                    return
                if 0 in data:
                    return

        self._thread = threading.Thread(target=_relay_loop, name="soak-signal-relay", daemon=True)
        self._thread.start()
        if threading.current_thread() is threading.main_thread():
            def _handler(signum, _frame):
                if self.signal_num is None:
                    self.signal_num = int(signum)
                try:
                    os.write(w_fd, bytes([int(signum) & 0xFF]))
                except OSError:
                    pass

            self._old_sigterm = signal.signal(signal.SIGTERM, _handler)
            self._old_sigint = signal.signal(signal.SIGINT, _handler)
            self._installed = True

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Restore signal handlers first so _handler can no longer write to _w_fd.
        if self._installed and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._old_sigterm)
            signal.signal(signal.SIGINT, self._old_sigint)
            self._installed = False
        self._done_ev.set()
        with contextlib.suppress(OSError):
            os.write(self._w_fd, b"\x00")
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        for fd in (self._r_fd, self._w_fd):
            with contextlib.suppress(OSError):
                os.close(fd)


@dataclass(frozen=True)
class SwarmConfig:
    output: Path
    telemetry_path: Path | None = None
    url: str | None = None
    model: str | None = None
    tree: Path | None = None
    engine: Path | None = None
    checkpoint: Path | None = None
    python: str = sys.executable
    port: int = PORT
    server_args: str = SWARM_SERVER_ARGS
    conversation_cache_mib: int | None = None
    ready_timeout_s: float = 300.0
    duration_s: float = 24.0 * 3600.0
    long_workers: int = 3
    short_workers: int = 3
    vision_workers: int = 1
    chaos_interval_s: float = 180.0
    telemetry_interval_s: float = 5.0
    canary_interval_s: float = 3600.0
    stuck_threshold_s: float = 120.0
    request_timeout_s: float = 300.0
    eviction_burst_max_s: float = 360.0
    eviction_cooldown_s: float = 3600.0
    slow_pause_s: float = 10.0
    restart_at_s: tuple[float, ...] = ()
    mem_floor_mib: float = 16384.0
    max_rss_slope: float = 2.0
    min_replay_hit_rate: float = 0.95
    rss_slope_start_s: float = 7200.0
    seed: int = 20261206
    scale: float = 1.0
    allow_day_window: bool = False
    oversized_schema_nodes: int = 16500
    preempt_grace_s: float = PREEMPT_GRACE_S


def default_conversation_cache_mib(total_mib: float | None = None) -> int:
    """Return a safe default --conversation-cache-mib sized for host RAM (24 GiB on 128 GiB, 4 GiB on <=96 GiB)."""
    mem = memtotal_mib() if total_mib is None else total_mib
    if mem is not None and mem >= 120 * 1024:
        return DEFAULT_CONVERSATION_CACHE_MIB_128G
    return DEFAULT_CONVERSATION_CACHE_MIB_SMALL


def _validate_cache_mib(cache_mib: int) -> int:
    if isinstance(cache_mib, bool) or not isinstance(cache_mib, int):
        raise ValueError(f"--conversation-cache-mib must be an integer, got {cache_mib!r}")
    if cache_mib < 1 or cache_mib > MAX_CONVERSATION_CACHE_MIB:
        raise ValueError(f"--conversation-cache-mib must be between 1 and {MAX_CONVERSATION_CACHE_MIB}, got {cache_mib}")
    return cache_mib


def _parse_flag_int(tokens: list[str], flag: str) -> int | None:
    prefix = flag + "="
    val = None
    for i, tok in enumerate(tokens):
        if tok == "--":
            break
        if tok == flag and i + 1 < len(tokens):
            val = tokens[i + 1]
        elif tok.startswith(prefix):
            val = tok.split("=", 1)[1]
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _apply_conversation_cache_mib(server_args: str, cache_mib: int | None,
                                  total_mib: float | None = None) -> list[str]:
    """Split server_args and apply --conversation-cache-mib before any '--' without duplicating flags."""
    tokens = shlex.split(server_args or "")
    if "--" in tokens:
        cut = tokens.index("--")
        opts, rest = tokens[:cut], tokens[cut:]
    else:
        opts, rest = tokens, []
    if cache_mib is None:
        has_flag = any(t == "--conversation-cache-mib" or t.startswith("--conversation-cache-mib=") for t in opts)
        if opts and not has_flag:
            opts = opts + ["--conversation-cache-mib", str(default_conversation_cache_mib(total_mib))]
        return opts + rest
    _validate_cache_mib(cache_mib)
    out = []
    skip_next = False
    for tok in opts:
        if skip_next:
            skip_next = False
            continue
        if tok == "--conversation-cache-mib":
            skip_next = True
            continue
        if tok.startswith("--conversation-cache-mib="):
            continue
        out.append(tok)
    out.extend(["--conversation-cache-mib", str(cache_mib)])
    return out + rest


def _eviction_burst_plan(cfg: SwarmConfig, total_mib: float | None = None) -> tuple[int, int]:
    """Return (count, prefix_tokens) for cache_eviction: bounded <=16 prompts; scale prompt size for large managed caches."""
    if cfg.scale < 0.5:
        return 4, max(48, int(24000 * cfg.scale))
    # In --url mode, do not guess remote server cache size from local driver MemTotal.
    if cfg.tree is None:
        return 16, max(48, int(24000 * cfg.scale))
    cache_mib = cfg.conversation_cache_mib
    if cache_mib is None:
        try:
            cache_mib = _parse_flag_int(shlex.split(cfg.server_args or ""), "--conversation-cache-mib")
        except ValueError:
            cache_mib = None
    if cache_mib is None:
        cache_mib = default_conversation_cache_mib(total_mib)
    # 16 x 48K prompts (~1.45 GiB each = ~23.2 GiB + active workers > 24 GiB) avoids 39x queue waits.
    base_tokens = 48000 if cache_mib >= 16384 else 24000
    return 16, max(48, int(base_tokens * cfg.scale))


class _ServerManager:
    """Starts, restarts, and cleanly stops a managed Crucible server (--tree mode)."""

    def __init__(self, cfg: SwarmConfig, log_path: Path, preempt_ev: threading.Event | None = None):
        self.cfg, self.log_path = cfg, log_path
        self.process, self.log_handle = None, None
        self.lock, self.restarting = threading.RLock(), threading.Event()
        self.preempt_ev = preempt_ev if preempt_ev is not None else threading.Event()
        self._proc_lock = threading.Lock()
        self._active_pid = None
        self._active_pgid = None
        self._active_starttime = None
        self._active_mark = None
        self._preempt_at = None
        self._forced_kill_pids = set()
        self._forced_kill_pgids = set()
        self._spawn_stop_ev = None
        self._spawn_thread = None
        self.shutdown_failures = 0
        self.stopped_for_shutdown = False

    @property
    def pid(self):
        with self._proc_lock:
            proc = self.process
            if proc is None:
                return None
            if proc.poll() is not None:
                self._active_pid = None
                self._active_starttime = None
                return None
            return proc.pid

    def _effective_preempt_grace_s(self) -> float:
        raw = self.cfg.preempt_grace_s
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
            return PREEMPT_GRACE_S
        return min(float(raw), 2.5)

    def preempt_deadline(self) -> float:
        anchor = self._preempt_at
        if anchor is None:
            anchor = time.monotonic()
            self._preempt_at = anchor
        return anchor + self._effective_preempt_grace_s()

    def _collect_targets(self, pid, pgid, start_t, mark) -> dict[int, str]:
        """Collect all live non-zombie processes belonging to this managed server (leader, PGID, or env mark)."""
        targets = {}
        if pid is not None and start_t is not None and pid_starttime(pid) == start_t:
            targets.update(live_descendants(pid))
        if pgid is not None:
            targets.update(live_pgrp_members(pgid))
        if mark:
            targets.update(live_marked_processes(mark))
        return targets

    def _signal_targets(self, pgid, targets: dict[int, str], sig: int):
        # Only signal the process group when live_pgrp_members confirms same-UID/same-SID membership.
        if pgid is not None and live_pgrp_members(pgid):
            with contextlib.suppress(OSError):
                os.killpg(pgid, sig)
        if targets:
            signal_pid_map(targets, sig)

    def _spawn_in_dedicated_thread(self, cmd, cwd, log_handle, env):
        # Linux PR_SET_PDEATHSIG fires when the spawning thread exits. Keep a dedicated thread alive for
        # the exact lifetime of the child so planned_restart on chaos_thread cannot kill Server #2 early.
        self._close_spawner()
        stop_spawner = threading.Event()
        ready = threading.Event()
        box = {"proc": None, "err": None}
        if sys.platform.startswith("linux"):
            launch_cmd = [self.cfg.python, "-I", "-c", _PDEATHSIG_TRAMPOLINE, str(os.getpid()), *cmd]
        else:
            launch_cmd = cmd

        def _spawner():
            try:
                # process_group=0 calls C-level setpgid(0, 0) without multithreaded preexec_fn bytecode,
                # keeping the child in the caller's session (for gpu-run) with its own PGID (for killpg).
                box["proc"] = subprocess.Popen(
                    launch_cmd, cwd=cwd, stdout=log_handle, stderr=subprocess.STDOUT,
                    env=env, process_group=0,
                )
            except BaseException as exc:
                box["err"] = exc
                ready.set()
                return
            ready.set()
            stop_spawner.wait()

        t = threading.Thread(target=_spawner, name="soak-server-spawner", daemon=True)
        t.start()
        ready.wait()
        if box["err"] is not None:
            t.join(timeout=1.0)
            raise box["err"]
        self._spawn_stop_ev = stop_spawner
        self._spawn_thread = t
        return box["proc"]

    def _close_spawner(self):
        ev, thr = self._spawn_stop_ev, self._spawn_thread
        self._spawn_stop_ev = None
        self._spawn_thread = None
        if ev is not None:
            ev.set()
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=1.0)

    def preempt_terminate(self, done_ev: threading.Event | None = None):
        """Lock-free signal-relay teardown: SIGTERM PGID + descendants immediately, escalate to SIGKILL <= 2.5s."""
        if self._preempt_at is None:
            self._preempt_at = time.monotonic()
        deadline = self.preempt_deadline()
        snap = None
        wait_pub_until = min(deadline, time.monotonic() + 0.3)
        while time.monotonic() <= wait_pub_until:
            if done_ev is not None and done_ev.is_set():
                return
            with self._proc_lock:
                if self._active_pgid is not None or self._active_pid is not None:
                    snap = (self._active_pid, self._active_pgid, self._active_starttime, self._active_mark)
                    break
            time.sleep(0.02)
        if snap is None:
            return
        pid, pgid, start_t, mark = snap
        seen = self._collect_targets(pid, pgid, start_t, mark)
        self._signal_targets(pgid, seen, signal.SIGTERM)
        while time.monotonic() < deadline:
            remaining = self._collect_targets(pid, pgid, start_t, mark)
            for p, s in seen.items():
                if p not in remaining and pid_starttime(p) == s:
                    remaining[p] = s
            if not remaining:
                return
            seen.update(remaining)
            time.sleep(0.05)
        remaining = self._collect_targets(pid, pgid, start_t, mark)
        for p, s in seen.items():
            if p not in remaining and pid_starttime(p) == s:
                remaining[p] = s
        if not remaining:
            return
        with self._proc_lock:
            if pid is not None:
                self._forced_kill_pids.add(pid)
            if pgid is not None:
                self._forced_kill_pgids.add(pgid)
        self._signal_targets(pgid, remaining, signal.SIGKILL)

    def start(self, stop_ev=None):
        if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
            self.stopped_for_shutdown = True
            raise _PreemptedStartError("managed server start interrupted by shutdown signal")
        self.stopped_for_shutdown = False
        cmd = ([_crucible_bin(self.cfg.tree), "serve", str(self.cfg.checkpoint), "--host", "127.0.0.1",
                "--port", str(self.cfg.port), "--engine", str(self.cfg.engine)] +
               _apply_conversation_cache_mib(self.cfg.server_args, self.cfg.conversation_cache_mib))
        mark = f"SOAK_SERVER_MARK_{os.getpid()}_{os.urandom(6).hex()}"
        child_env = dict(os.environ)
        child_env[mark] = "1"
        self.log_handle = open(self.log_path, "a", encoding="utf-8")
        try:
            proc = self._spawn_in_dedicated_thread(cmd, self.cfg.tree, self.log_handle, child_env)
        except Exception:
            self.log_handle.close()
            self.log_handle = None
            raise
        with self._proc_lock:
            self.process = proc
            self._active_pid = proc.pid
            self._active_pgid = proc.pid
            self._active_starttime = pid_starttime(proc.pid)
            self._active_mark = mark
        if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
            self.stopped_for_shutdown = True
            self.stop(grace_s=self._effective_preempt_grace_s())
            raise _PreemptedStartError("managed server start interrupted by shutdown signal")
        deadline = time.monotonic() + self.cfg.ready_timeout_s
        url = f"http://127.0.0.1:{self.cfg.port}"
        while time.monotonic() < deadline:
            if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
                self.stopped_for_shutdown = True
                self.stop(grace_s=self._effective_preempt_grace_s())
                raise _PreemptedStartError("managed server start interrupted by shutdown signal")
            if proc.poll() is not None:
                rc = proc.returncode
                self.stop(grace_s=self._effective_preempt_grace_s())
                if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
                    raise _PreemptedStartError("managed server start interrupted by shutdown signal")
                raise RuntimeError(f"managed server exited with {rc}")
            try:
                status, data = fetch_json(url, "/v1/models", timeout=1.0)
                if status == 200 and data.get("data"):
                    return data["data"][0]["id"]
            except OSError:
                pass
            time.sleep(0.2)
        self.stop(grace_s=self._effective_preempt_grace_s() if self.preempt_ev.is_set() else 15.0)
        raise RuntimeError("managed server did not become ready before timeout")

    def stop(self, grace_s=15.0):
        with self.lock:
            with self._proc_lock:
                proc = self.process
                pid = self._active_pid if self._active_pid is not None else (proc.pid if proc is not None else None)
                pgid = self._active_pgid
                start_t = self._active_starttime
                mark = self._active_mark
            if proc is None:
                self._close_spawner()
                return True
            ok = True
            seen = self._collect_targets(pid, pgid, start_t, mark)
            if proc.poll() is None or seen:
                self._signal_targets(pgid, seen, signal.SIGTERM)
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.send_signal(signal.SIGTERM)
                deadline = time.monotonic() + grace_s
                while True:
                    if self.preempt_ev.is_set():
                        deadline = min(deadline, self.preempt_deadline())
                    exited = proc.poll() is not None
                    if exited:
                        with self._proc_lock:
                            self._active_pid = None
                            self._active_starttime = None
                    remaining = self._collect_targets(None if exited else pid, pgid, start_t, mark)
                    for p, s in seen.items():
                        if p not in remaining and pid_starttime(p) == s:
                            remaining[p] = s
                    if exited and not remaining:
                        break
                    seen.update(remaining)
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    time.sleep(min(0.05, rem))
                exited = proc.poll() is not None
                remaining = self._collect_targets(None if exited else pid, pgid, start_t, mark)
                for p, s in seen.items():
                    if p not in remaining and pid_starttime(p) == s:
                        remaining[p] = s
                if not exited or remaining:
                    ok = False
                    self._signal_targets(pgid, remaining, signal.SIGKILL)
                    if not exited:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=5.0)
                    kill_wait = time.monotonic() + 0.5
                    while time.monotonic() < kill_wait:
                        still = self._collect_targets(None, pgid, None, mark)
                        if not still:
                            break
                        self._signal_targets(pgid, still, signal.SIGKILL)
                        time.sleep(0.03)
            with self._proc_lock:
                forced = (pid in self._forced_kill_pids) or (pgid in self._forced_kill_pgids)
                self._forced_kill_pids.discard(pid)
                self._forced_kill_pgids.discard(pgid)
                self.process = None
                self._active_pid = None
                self._active_pgid = None
                self._active_starttime = None
                self._active_mark = None
            if forced or proc.returncode not in (0, -signal.SIGTERM):
                ok = False
            if self.log_handle is not None:
                self.log_handle.close()
                self.log_handle = None
            self._close_spawner()
            if not ok:
                self.shutdown_failures += 1
            return ok

    def planned_restart(self, stats=None, stop_ev=None):
        if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
            return True
        self.restarting.set()
        if stats is not None:
            stats.begin_restart()
        try:
            with self.lock:
                if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
                    return True
                clean = self.stop(grace_s=15.0)
                if self.preempt_ev.is_set() or (stop_ev is not None and stop_ev.is_set()):
                    self.stopped_for_shutdown = True
                    return clean
                self.start(stop_ev=stop_ev)
                return clean
        finally:
            if stats is not None:
                stats.end_restart()
            self.restarting.clear()


class _SwarmStats:
    """Thread-safe shared metrics, bounded latency reservoirs, and in-flight stuck-slot tracker."""

    def __init__(self):
        self.lock = threading.Lock()
        self.http_counts = {"200": 0, "400": 0, "500": 0, "other": 0}
        self.healthy_turns = self.healthy_errors = self.chaos_events = self.chaos_failures = 0
        self.cache_hits = self.cache_misses = self.zero_cache_failures = 0
        self.replay_by_kind = {
            kind: dict(hits=0, misses=0, previous_prompt_tokens=0, shortfall_tokens=0)
            for kind in ("long", "short")
        }
        self.non_cacheable_replies = 0
        self.non_cacheable_by_kind = {"long": 0, "short": 0}
        self.turns_by_kind = {"long": 0, "short": 0}
        self.ttfts_s, self.itls_ms = deque(maxlen=4096), deque(maxlen=4096)
        self.inflight, self.chaos_log = {}, []
        self.stuck_slots = self.canary_probes = self.canary_drifts = 0
        self.fatal_errors = self.unexpected_restarts = self.lease_mismatches = 0
        self.worker_exceptions = self.cache_epoch = self.evicting_count = 0
        self.restart_epoch = self.restarting_count = 0
        self.canary_baseline = None

    def bump_cache_epoch(self):
        with self.lock:
            self.cache_epoch += 1

    def begin_eviction(self):
        with self.lock:
            self.evicting_count += 1
            self.cache_epoch += 1

    def end_eviction(self):
        with self.lock:
            self.cache_epoch += 1
            self.evicting_count = max(0, self.evicting_count - 1)

    def cache_state(self):
        with self.lock:
            return self.cache_epoch, self.evicting_count

    def begin_restart(self):
        with self.lock:
            self.restarting_count += 1
            self.restart_epoch += 1
            self.cache_epoch += 1

    def end_restart(self):
        with self.lock:
            self.restart_epoch += 1
            self.cache_epoch += 1
            self.restarting_count = max(0, self.restarting_count - 1)

    def restart_state(self):
        with self.lock:
            return self.restart_epoch, self.restarting_count

    def record_status(self, status):
        with self.lock:
            self.http_counts[str(status) if status in (200, 400, 500) else "other"] += 1

    def mark_inflight(self, worker, now):
        with self.lock:
            self.inflight[worker] = now

    def clear_inflight(self, worker):
        with self.lock:
            self.inflight.pop(worker, None)

    def check_stuck(self, now, threshold_s):
        with self.lock:
            stuck = sum(1 for ts in self.inflight.values() if now - ts > threshold_s)
            if stuck:
                self.stuck_slots += stuck
            return stuck


def _validate_positive_timeout(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _recv_interruptible(sock, nbytes: int, deadline: float, stop_ev: threading.Event | None) -> bytes | None:
    """Receive up to nbytes before deadline, waking every 0.5s to honor stop_ev (returns None on stop)."""
    while True:
        if stop_ev is not None and stop_ev.is_set():
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        slice_s = min(remaining, 0.5) if stop_ev is not None else remaining
        sock.settimeout(slice_s)
        try:
            return sock.recv(nbytes)
        except TimeoutError:
            if stop_ev is not None and stop_ev.is_set():
                return None
            if time.monotonic() >= deadline:
                raise


def _raw_post_and_abort(host, port, body, delay_s, read_chunks=0,
                        first_chunk_timeout_s=60.0, chunk_timeout_s=15.0,
                        stop_ev: threading.Event | None = None):
    if read_chunks > 0:
        first_chunk_timeout_s = _validate_positive_timeout(first_chunk_timeout_s, "first_chunk_timeout_s")
        chunk_timeout_s = _validate_positive_timeout(chunk_timeout_s, "chunk_timeout_s")
    if stop_ev is not None and stop_ev.is_set():
        return
    payload = json.dumps(body).encode("utf-8")
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host_header(host, port)}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
           "Connection: close\r\n\r\n").encode("ascii") + payload
    connect_timeout = min(10.0, first_chunk_timeout_s) if read_chunks > 0 else 10.0
    sock = socket.create_connection((host, port), timeout=connect_timeout)
    try:
        sock.sendall(req)
        if read_chunks > 0:
            marker = b"data: "
            overlap = len(marker) - 1
            now = time.monotonic()
            first_deadline = now + first_chunk_timeout_s
            overall_deadline = first_deadline + chunk_timeout_s * read_chunks
            progress_deadline = first_deadline
            chunks_seen = 0
            tail = b""
            while chunks_seen < read_chunks:
                data = _recv_interruptible(sock, 512, min(progress_deadline, overall_deadline), stop_ev)
                if data is None or data == b"":
                    break
                window = tail + data
                count = window.count(marker)
                if count > 0:
                    chunks_seen += count
                    after_last = window[window.rfind(marker) + len(marker):]
                    tail = after_last[-overlap:]
                    progress_deadline = min(overall_deadline, time.monotonic() + chunk_timeout_s)
                else:
                    tail = window[-overlap:]
        elif stop_ev is not None:
            stop_ev.wait(delay_s)
        else:
            time.sleep(delay_s)
    finally:
        with contextlib.suppress(OSError):
            sock.close()


def _fault_malformed(host, port, model, cfg, stats):
    bad_payloads = [
        b"{invalid json",
        json.dumps(dict(model=model, messages=[dict(role="user", content="hi")], max_tokens=-5)).encode(),
        json.dumps(dict(model=model, messages=[dict(role="user", content="hi")], max_tokens=8,
                        tools=oversized_tool_spec(cfg.oversized_schema_nodes))).encode(),
        json.dumps(dict(model=model, messages=[dict(role="user", content="hi")], max_tokens=8,
                        response_format=dict(type="json_schema", json_schema=dict(
                            name="bad", schema=dict(type="string", pattern="[invalid"))))).encode(),
    ]
    statuses = []
    for raw in bad_payloads:
        conn = http.client.HTTPConnection(host, port, timeout=10.0)
        try:
            conn.request("POST", "/v1/chat/completions", body=raw,
                         headers={"Content-Type": "application/json", "Connection": "close"})
            resp = conn.getresponse()
            resp.read()
            statuses.append(resp.status)
            stats.record_status(resp.status)
        finally:
            conn.close()
    return all(s == 400 for s in statuses), f"statuses={statuses}"


def _fault_grammar_contention(cfg, model, stats):
    results, lock = [], threading.Lock()

    def one(i):
        body = dict(model=model, max_tokens=16, temperature=0, stream=False,
                    messages=[dict(role="user", content=f"Return JSON object for item {i}.")],
                    response_format=strict_json_schema(i))
        r = post_chat_stream(cfg.url, body, timeout=cfg.request_timeout_s)
        stats.record_status(r["status"])
        with lock:
            results.append(r["status"])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return len(results) == 4 and all(s == 200 for s in results), f"statuses={results}"


def _post_json_status_interruptible(host: str, port: int, body: dict, timeout_s: float,
                                    stop_ev: threading.Event | None = None) -> int | None:
    """POST /v1/chat/completions with <=0.5s stop_ev slices; return HTTP status or None if stopped."""
    timeout_s = _validate_positive_timeout(timeout_s, "timeout_s")
    if stop_ev is not None and stop_ev.is_set():
        return None
    deadline = time.monotonic() + timeout_s
    payload = json.dumps(body).encode("utf-8")
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host_header(host, port)}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
           "Connection: close\r\n\r\n").encode("ascii") + payload
    sock = socket.create_connection((host, port), timeout=min(10.0, timeout_s))
    try:
        sock.sendall(req)
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = _recv_interruptible(sock, 1024, deadline, stop_ev)
            if chunk is None:
                return None
            if chunk == b"":
                return 0
            head += chunk
            if len(head) > 65536:
                return 0
        hdr_bytes, body_buf = head.split(b"\r\n\r\n", 1)
        hdr_lines = hdr_bytes.decode("latin-1", errors="replace").split("\r\n")
        parts = hdr_lines[0].split()
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        content_length = None
        for line in hdr_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == "content-length":
                    val = v.strip()
                    if val.isdigit():
                        content_length = int(val)
        received = len(body_buf)
        while content_length is None or received < content_length:
            chunk = _recv_interruptible(sock, 4096, deadline, stop_ev)
            if chunk is None:
                return None
            if chunk == b"":
                break
            received += len(chunk)
        return status
    finally:
        with contextlib.suppress(OSError):
            sock.close()


def _fault_cache_eviction(cfg, model, rng, stats, stop_ev: threading.Event | None = None):
    burst_max_s = _validate_positive_timeout(cfg.eviction_burst_max_s, "eviction_burst_max_s")
    host, port = http_target(cfg.url)
    count, prefix_tokens = _eviction_burst_plan(cfg)
    burst_deadline = time.monotonic() + burst_max_s
    concurrency = 2 if cfg.scale >= 0.5 else 1
    lock = threading.Lock()
    state = {"next_idx": 0, "capped": False, "stopped": False, "err": None}
    statuses = []

    def worker():
        while True:
            if stop_ev is not None and stop_ev.is_set():
                with lock:
                    state["stopped"] = True
                return
            with lock:
                if state["err"] is not None or state["stopped"]:
                    return
                idx = state["next_idx"]
                if idx >= count:
                    return
                if statuses and time.monotonic() >= burst_deadline:
                    state["capped"] = True
                    return
                state["next_idx"] = idx + 1
                prompt_text = f"evict_{idx}\n" + synthetic_lines(rng, prefix_tokens * CHARS_PER_TOKEN)
            body = dict(model=model, max_tokens=8, temperature=0, stream=False,
                        messages=[dict(role="user", content=prompt_text)])
            try:
                status = _post_json_status_interruptible(host, port, body, timeout_s=cfg.request_timeout_s,
                                                         stop_ev=stop_ev)
            except Exception as exc:
                with lock:
                    if state["err"] is None:
                        state["err"] = exc
                return
            if status is None:
                with lock:
                    state["stopped"] = True
                return
            stats.record_status(status)
            with lock:
                statuses.append(status)

    if concurrency == 1:
        worker()
    else:
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if state["err"] is not None and not (stop_ev is not None and stop_ev.is_set()):
        raise state["err"]
    if state["stopped"]:
        return True, f"stopped_after={len(statuses)}"
    detail = f"evictions={len(statuses)}/{count} (capped)" if state["capped"] else f"evictions={len(statuses)}"
    return bool(statuses) and all(s == 200 for s in statuses), detail


def _fault_slow_reader(host, port, model, cfg, stats, stop_ev: threading.Event | None = None):
    if stop_ev is not None and stop_ev.is_set():
        return True, "stopped"
    timeout_s = max(60.0, cfg.request_timeout_s, cfg.slow_pause_s + 15.0)
    deadline = time.monotonic() + timeout_s
    payload = json.dumps(dict(
        model=model, max_tokens=24, temperature=0, stream=True,
        messages=[dict(role="user", content="List ten short module names.")],
    )).encode("utf-8")
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host_header(host, port)}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
           "Connection: close\r\n\r\n").encode("ascii") + payload
    sock = socket.create_connection((host, port), timeout=min(10.0, timeout_s))
    try:
        sock.sendall(req)
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = _recv_interruptible(sock, 1024, deadline, stop_ev)
            if chunk is None:
                return True, "stopped"
            if chunk == b"":
                return False, "status=eof"
            head += chunk
            if len(head) > 65536:
                return False, "status=header_too_large"
        hdr_bytes, body_buf = head.split(b"\r\n\r\n", 1)
        status_line = hdr_bytes.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        parts = status_line.split()
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        stats.record_status(status)
        while b"\n" not in body_buf:
            chunk = _recv_interruptible(sock, 512, deadline, stop_ev)
            if chunk is None:
                return True, "stopped"
            if chunk == b"":
                break
            body_buf += chunk
            if len(body_buf) > 65536:
                break
        if stop_ev is not None:
            if stop_ev.wait(cfg.slow_pause_s):
                return True, "stopped"
        else:
            time.sleep(cfg.slow_pause_s)
        while True:
            chunk = _recv_interruptible(sock, 4096, deadline, stop_ev)
            if chunk is None:
                return True, "stopped"
            if chunk == b"":
                break
        return status == 200, f"status={status}"
    finally:
        with contextlib.suppress(OSError):
            sock.close()


def inject_fault(fault_name, cfg: SwarmConfig, model: str, rng: random.Random,
                 stats: _SwarmStats, manager: _ServerManager | None, stop_ev: threading.Event | None = None):
    """Execute one deterministic fault class and verify the server remains healthy."""
    host, port = http_target(cfg.url)
    record = dict(fault=fault_name, ok=True, detail="")
    if fault_name == "prefill_disconnect":
        body = dict(model=model, max_tokens=16, temperature=0, stream=True,
                    messages=[dict(role="user",
                                   content=synthetic_lines(rng, max(64, int(32000 * cfg.scale)) * CHARS_PER_TOKEN))])
        delay = rng.uniform(0.05, 0.30) * min(1.0, max(0.2, cfg.scale * 10))
        _raw_post_and_abort(host, port, body, delay_s=delay, stop_ev=stop_ev)
        if stop_ev is not None and stop_ev.is_set():
            return dict(fault=fault_name, ok=True, detail="stopped")
        record["ok"] = fetch_json(cfg.url, "/health", timeout=5.0)[0] == 200
    elif fault_name == "decode_disconnect":
        body = dict(model=model, max_tokens=32, temperature=0, stream=True,
                    messages=[dict(role="user", content="Write a step-by-step trace of a parser.")])
        first_timeout = max(60.0, cfg.request_timeout_s)
        chunk_timeout = min(15.0, max(5.0, cfg.request_timeout_s))
        _raw_post_and_abort(
            host, port, body, delay_s=0.0, read_chunks=rng.randint(2, 5),
            first_chunk_timeout_s=first_timeout, chunk_timeout_s=chunk_timeout, stop_ev=stop_ev,
        )
        if stop_ev is not None and stop_ev.is_set():
            return dict(fault=fault_name, ok=True, detail="stopped")
        record["ok"] = fetch_json(cfg.url, "/health", timeout=5.0)[0] == 200
    elif fault_name == "slow_reader":
        record["ok"], record["detail"] = _fault_slow_reader(host, port, model, cfg, stats, stop_ev=stop_ev)
        if stop_ev is not None and stop_ev.is_set():
            return dict(fault=fault_name, ok=True, detail="stopped")
    elif fault_name == "malformed_requests":
        record["ok"], record["detail"] = _fault_malformed(host, port, model, cfg, stats)
    elif fault_name == "grammar_contention":
        record["ok"], record["detail"] = _fault_grammar_contention(cfg, model, stats)
    elif fault_name == "cache_eviction":
        stats.begin_eviction()
        try:
            record["ok"], record["detail"] = _fault_cache_eviction(cfg, model, rng, stats, stop_ev=stop_ev)
        finally:
            stats.end_eviction()
        if stop_ev is not None and stop_ev.is_set():
            return dict(fault=fault_name, ok=True, detail="stopped")
    elif fault_name == "planned_restart" and manager is not None:
        record["ok"] = manager.planned_restart(stats=stats, stop_ev=stop_ev)
    else:
        record["ok"], record["detail"] = False, f"unsupported fault class: {fault_name}"
    if stop_ev is not None and stop_ev.is_set() and not record["ok"]:
        return dict(fault=fault_name, ok=True, detail="stopped")
    with stats.lock:
        stats.chaos_events += 1
        if not record["ok"]:
            stats.chaos_failures += 1
        stats.chaos_log.append(record)
    return record


def run_canary(cfg: SwarmConfig, model: str, stats: _SwarmStats, manager: _ServerManager | None = None):
    """Run deterministic greedy canary probe and check for empty output or content drift."""
    body = dict(
        model=model, max_tokens=64, temperature=0, seed=7, stream=False, cache_control="bypass",
        chat_template_kwargs=dict(enable_thinking=False),
        messages=[dict(role="user", content="CANARY_PROBE: reply with a deterministic checksum summary.")],
    )
    start_r_epoch, start_restarting = stats.restart_state()

    def restart_overlapped():
        end_r_epoch, end_restarting = stats.restart_state()
        return (manager is not None and (manager.restarting.is_set() or manager.preempt_ev.is_set() or
                                         start_restarting > 0 or end_restarting > 0 or end_r_epoch != start_r_epoch))

    try:
        res = post_chat_stream(cfg.url, body, timeout=cfg.request_timeout_s)
    except Exception:
        if restart_overlapped():
            return None
        with stats.lock:
            stats.canary_probes += 1
            stats.canary_drifts += 1
        return None
    if (res["status"] != 200 or res["error"]) and restart_overlapped():
        return None
    stats.record_status(res["status"])
    calls = _valid_replay_tool_calls(res.get("tool_calls"), body["messages"])
    # Compare the actions, not their randomly generated call IDs.
    sample = res["content"] + "|" + res["reasoning"]
    if calls:
        sample += json.dumps([call["function"] for call in calls], sort_keys=True)
    digest = hashlib.sha256(sample.encode("utf-8")).hexdigest()[:16]
    with stats.lock:
        stats.canary_probes += 1
        if res["status"] != 200 or res["error"] or not (res["content"].strip() or calls):
            stats.canary_drifts += 1
        elif stats.canary_baseline is None:
            stats.canary_baseline = digest
        elif digest != stats.canary_baseline:
            stats.canary_drifts += 1
    return digest


def _configured_answer_room(server_args: str, default: int = 1024) -> int:
    """The server default is auto, whose short-request floor is 1024 tokens."""
    try:
        tokens = shlex.split(server_args or "")
    except ValueError:
        return default
    room = default
    for i, tok in enumerate(tokens):
        val = None
        if tok == "--thinking-answer-room" and i + 1 < len(tokens):
            val = tokens[i + 1]
        elif tok.startswith("--thinking-answer-room="):
            val = tok.split("=", 1)[1]
        if val is not None:
            try:
                room = 1024 if val == "auto" else max(0, int(val))
            except ValueError:
                pass
    return room


def _worker_turn_body(kind, turn_idx, cfg, model, rng, sys_msg, messages, tools):
    # Return a fresh turn message list without mutating `messages` until HTTP 200 succeeds (review S-M2).
    if kind == "vision":
        size = rng.choice((512, 640)) if cfg.scale >= 0.5 else 64
        if turn_idx % 2 == 0:
            turn_messages = [sys_msg, dict(role="user", content=[
                dict(type="image_url", image_url=dict(url=make_png_data_url(size, size, cfg.seed + turn_idx))),
                dict(type="text", text=f"Vision turn {turn_idx}: describe the colored bands."),
            ])]
        else:
            turn_messages = list(messages) + [dict(role="user",
                                                   content=f"Follow-up {turn_idx}: summarize the previous image.")]
    else:
        append_tokens = max(24, int((4000 if kind == "long" else 512) * cfg.scale))
        turn_messages = list(messages) + [dict(role="user", content=f"Turn {turn_idx}:\n" +
                                               synthetic_lines(rng, append_tokens * CHARS_PER_TOKEN))]
    # Keep smoke max_tokens >= 64 (above the ~26-token forced thinking close sentence) so close_thinking()
    # never cancels a turn with room=0 and skips session_replay tail saves (v0.42.13 live smoke finding).
    max_tokens = 64 if cfg.scale < 0.2 else 256
    body = dict(model=model, messages=turn_messages, max_tokens=max_tokens,
                temperature=0, seed=cfg.seed + turn_idx, stream=True, stream_options=dict(include_usage=True))
    if kind == "long":
        body["tools"] = tools
        answer_room = _configured_answer_room(cfg.server_args)
        if cfg.scale >= 0.2:
            # Ensure max_tokens - answer_room >= think_budget so think_cap() enforces max_thinking_tokens=64
            # instead of clamping thinking to 1 token under answer_room.
            think_budget = 64
            body["max_thinking_tokens"] = think_budget
            body["max_tokens"] = max(256, answer_room + think_budget + 192)
        elif answer_room == 0:
            body["max_thinking_tokens"] = 16
    return turn_messages, body


def _valid_replay_tool_calls(tool_calls, existing_messages):
    """Return normalized OpenAI tool_calls list when every call is replay-safe, else None."""
    if not tool_calls:
        return None
    seen_ids = {
        call["id"]
        for msg in existing_messages
        if isinstance(msg, dict)
        for call in (msg.get("tool_calls") or ())
        if isinstance(call, dict) and call.get("id")
    }
    normalized = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            return None
        cid = tc.get("id")
        fn = tc.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if (not isinstance(cid, str) or not cid or len(cid) > 256 or cid in seen_ids or
                not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or
                not isinstance(args, str)):
            return None
        try:
            parsed = json.loads(args)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        seen_ids.add(cid)
        normalized.append(dict(id=cid, type="function", function=dict(name=name, arguments=args)))
    return normalized


def _worker_sys_tokens(kind: str, scale: float) -> int:
    # Keep short-worker system prompts above the 4096-token prefill frontier grid at full scale so Turn 0
    # captures a 4096 Shared frontier fallback if rare Qwen4 whitespace/BPE drift rejects the tail, while
    # staying well within short_ctx=16384 (~4.8K..8.8K across 6 turns). Vision keeps 1000 (<4096).
    base = 9000 if kind == "long" else (4200 if kind == "short" else 1000)
    return max(32, int(base * scale))


def _content_is_replay_exact(content: str) -> bool:
    """True when content survives Qwen4 lstrip/rstrip and has no truncated-UTF-8 replacement char."""
    return content == content.strip() and "\ufffd" not in content


def _append_assistant_reply(turn_messages, res):
    """Append assistant reply (preserving reasoning_content and tool_calls) and report cacheability."""
    raw_calls = res.get("tool_calls") or []
    content = res.get("content") or ""
    reasoning = res.get("reasoning") or ""
    if raw_calls:
        calls = _valid_replay_tool_calls(raw_calls, turn_messages)
        if calls is None:
            # Truncated or malformed tool call cannot be replayed verbatim; preserve text and skip next cache assert.
            asst = dict(role="assistant", content=content or "ok")
            if reasoning:
                asst["reasoning_content"] = reasoning
            return turn_messages + [asst], False
        asst = dict(role="assistant", content=content or None, tool_calls=calls)
        if reasoning:
            asst["reasoning_content"] = reasoning
        tool_msgs = [
            dict(role="tool", tool_call_id=c["id"], name=c["function"]["name"], content='{"status":"ok"}')
            for c in calls
        ]
        cacheable = ((not content) or _content_is_replay_exact(content)) and ("\ufffd" not in reasoning)
        return turn_messages + [asst] + tool_msgs, cacheable
    if not content.strip():
        # Synthetic "ok" (or whitespace-only / unclosed thinking) diverges from the engine's saved tail.
        asst = dict(role="assistant", content="ok")
        if reasoning:
            asst["reasoning_content"] = reasoning
        return turn_messages + [asst], False
    asst = dict(role="assistant", content=content)
    if reasoning:
        asst["reasoning_content"] = reasoning
    return turn_messages + [asst], _content_is_replay_exact(content) and ("\ufffd" not in reasoning)


def _worker_loop(name, kind, cfg: SwarmConfig, model: str, stop_ev: threading.Event,
                 stats: _SwarmStats, manager: _ServerManager | None):
    rng = random.Random(cfg.seed + sum(ord(c) for c in name) * 31)
    tools = tool_specs(23, strict=(kind == "long"))
    sys_tokens = _worker_sys_tokens(kind, cfg.scale)
    sys_msg = dict(role="system", content=f"[{name}] " + synthetic_lines(rng, sys_tokens * CHARS_PER_TOKEN))
    messages, prev_prompt_tokens, turn_idx = [sys_msg], 0, 0
    seen_epoch, _ = stats.cache_state()
    while not stop_ev.is_set():
        if manager is not None and manager.restarting.is_set():
            time.sleep(0.1)
            continue
        start_epoch, start_evicting = stats.cache_state()
        if start_epoch != seen_epoch or start_evicting > 0:
            prev_prompt_tokens = 0
            seen_epoch = start_epoch
        start_r_epoch, start_restarting = stats.restart_state()
        turn_messages, body = _worker_turn_body(kind, turn_idx, cfg, model, rng, sys_msg, messages, tools)

        def restart_overlapped():
            end_r_epoch, end_restarting = stats.restart_state()
            return (manager is not None and (manager.restarting.is_set() or start_restarting > 0 or
                                             end_restarting > 0 or end_r_epoch != start_r_epoch))

        stats.mark_inflight(name, time.monotonic())
        try:
            res = post_chat_stream(cfg.url, body, timeout=cfg.request_timeout_s,
                                   progress_cb=lambda now: stats.mark_inflight(name, now))
        except (OSError, http.client.HTTPException):
            if not restart_overlapped() and not (manager is not None and manager.preempt_ev.is_set()):
                with stats.lock:
                    stats.healthy_errors += 1
            time.sleep(0.05)
            continue
        except Exception:
            if not restart_overlapped() and not (manager is not None and manager.preempt_ev.is_set()):
                with stats.lock:
                    stats.healthy_errors += 1
                    stats.worker_exceptions += 1
            time.sleep(0.05)
            continue
        finally:
            stats.clear_inflight(name)
        end_epoch, end_evicting = stats.cache_state()
        evicted = start_evicting > 0 or end_evicting > 0 or end_epoch != seen_epoch
        seen_epoch = end_epoch
        if evicted:
            prev_prompt_tokens = 0
        failed = res["status"] != 200 or bool(res["error"])
        if failed and (restart_overlapped() or (manager is not None and manager.preempt_ev.is_set())):
            prev_prompt_tokens = 0
            time.sleep(0.05)
            continue
        pt, ct = res.get("prompt_tokens"), res.get("cached_tokens")
        if kind != "vision" and not failed:
            invalid_prompt = pt is not None and (type(pt) is not int or pt <= 0)
            invalid_cached = ct is not None and (type(ct) is not int or ct < 0)
            failed = invalid_prompt or invalid_cached or (pt is not None and ct is not None and ct > pt)
        stats.record_status(res["status"])
        with stats.lock:
            if failed:
                stats.healthy_errors += 1
            else:
                stats.healthy_turns += 1
                if kind != "vision":
                    stats.turns_by_kind[kind] = stats.turns_by_kind.get(kind, 0) + 1
                if res["ttft_s"] is not None:
                    stats.ttfts_s.append(res["ttft_s"])
                stats.itls_ms.extend(res["itls_ms"])
                if kind != "vision":
                    if pt is not None and ct is not None and 0 < prev_prompt_tokens < pt:
                        bucket = stats.replay_by_kind[kind]
                        shortfall = max(0, prev_prompt_tokens - ct)
                        bucket["previous_prompt_tokens"] += prev_prompt_tokens
                        bucket["shortfall_tokens"] += shortfall
                        bucket["misses" if shortfall else "hits"] += 1
                        if ct > 0:
                            stats.cache_hits += 1
                        else:
                            stats.cache_misses += 1
                            stats.zero_cache_failures += 1
                    prev_prompt_tokens = pt if pt is not None and not evicted else 0
        if not failed:
            messages, cacheable = _append_assistant_reply(turn_messages, res)
            if not cacheable:
                prev_prompt_tokens = 0
                if kind != "vision":
                    with stats.lock:
                        stats.non_cacheable_replies += 1
                        stats.non_cacheable_by_kind[kind] = stats.non_cacheable_by_kind.get(kind, 0) + 1
            if len(messages) >= 13:
                messages, prev_prompt_tokens = [sys_msg], 0
        turn_idx += 1


def _telemetry_record(elapsed_s, cfg: SwarmConfig, stats: _SwarmStats, manager: _ServerManager | None):
    health = None
    try:
        st, data = fetch_json(cfg.url, "/health", timeout=3.0)
        if st == 200:
            health = data
        elif st == 500:
            stats.record_status(500)
    except (OSError, ValueError, http.client.HTTPException):
        pass
    vram_mib, gtt_mib = gpu_memory_mib()
    stuck = stats.check_stuck(time.monotonic(), cfg.stuck_threshold_s)
    with stats.lock:
        ttfts_copy = list(stats.ttfts_s)
        itls_copy = list(stats.itls_ms)
        counts = dict(stats.http_counts)
        snap = dict(
            healthy_turns=stats.healthy_turns, healthy_errors=stats.healthy_errors,
            chaos_events=stats.chaos_events, cache_hits=stats.cache_hits,
            cache_misses=stats.cache_misses, canary_drifts=stats.canary_drifts,
        )
    restart_epoch, restarting_count = stats.restart_state()
    empty_rss = dict(rss_mib=None, rss_anon_mib=None, rss_file_mib=None, rss_shmem_mib=None, rss_heap_mib=None)
    if manager is not None and not manager.restarting.is_set() and restarting_count == 0:
        srv_pid = manager.pid
        rss = tree_rss_breakdown_mib(srv_pid)
        end_epoch, end_restarting = stats.restart_state()
        if end_epoch != restart_epoch or end_restarting > 0 or manager.restarting.is_set():
            srv_pid = None
            rss = empty_rss
    else:
        srv_pid = None
        rss = empty_rss
    # Compute percentiles outside stats.lock and avoid measuring driver PID RSS in --url mode (review S-M1).
    return dict(
        ts_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=round(elapsed_s, 2),
        rss_mib=rss["rss_mib"], rss_anon_mib=rss["rss_anon_mib"], rss_file_mib=rss["rss_file_mib"],
        rss_shmem_mib=rss["rss_shmem_mib"], rss_heap_mib=rss["rss_heap_mib"],
        server_pid=srv_pid, restart_epoch=restart_epoch,
        mem_available_mib=memavailable_mib(), gpu_vram_mib=vram_mib, gpu_gtt_mib=gtt_mib,
        health=health, http_status_counts=counts,
        ttft_p50_s=percentile(ttfts_copy, 50), ttft_p99_s=percentile(ttfts_copy, 99),
        itl_p50_ms=percentile(itls_copy, 50), itl_p99_ms=percentile(itls_copy, 99),
        stuck_slots=stuck, **snap,
    )


def _build_report(cfg, started, stats, samples, manager, model, url, telemetry_path,
                  stopped_by_day_window=False, stopped_by_signal=False, signal_num=None):
    elapsed_s = round(time.monotonic() - started, 2)
    mem_vals = [s["mem_available_mib"] for s in samples if s.get("mem_available_mib") is not None]
    replay_by_kind = {k: dict(v) for k, v in stats.replay_by_kind.items() if v["hits"] + v["misses"] > 0}
    totals = {key: sum(v[key] for v in replay_by_kind.values())
              for key in ("hits", "misses", "previous_prompt_tokens", "shortfall_tokens")}
    replay_total = totals["hits"] + totals["misses"]
    replay_rate = round(totals["hits"] / replay_total, 4) if replay_total else None
    nv_turns_by_kind = {k: v for k, v in stats.turns_by_kind.items() if v > 0}
    nc_by_kind = {k: v for k, v in stats.non_cacheable_by_kind.items()
                  if stats.turns_by_kind.get(k, 0) > 0 or v > 0}
    rss_heap_slope = rss_slope_mib_per_hour(samples, start_elapsed_s=cfg.rss_slope_start_s, metric_key="rss_heap_mib")
    rss_anon_slope = rss_slope_mib_per_hour(samples, start_elapsed_s=cfg.rss_slope_start_s, metric_key="rss_anon_mib")
    rss_total_slope = rss_slope_mib_per_hour(samples, start_elapsed_s=cfg.rss_slope_start_s, metric_key="rss_mib")
    rss_slope = (
        rss_heap_slope if rss_heap_slope is not None
        else (rss_anon_slope if rss_anon_slope is not None else rss_total_slope)
    )
    rss_slope_required = manager is not None and elapsed_s >= (cfg.rss_slope_start_s + 60.0)
    summary = dict(
        elapsed_s=elapsed_s,
        healthy_turns=stats.healthy_turns, healthy_errors=stats.healthy_errors,
        chaos_events=stats.chaos_events, chaos_failures=stats.chaos_failures,
        cache_hits=stats.cache_hits, cache_misses=stats.cache_misses,
        zero_cache_failures=stats.zero_cache_failures,
        replay_hits=totals["hits"], replay_misses=totals["misses"],
        replay_hit_rate=replay_rate, replay_by_kind=replay_by_kind,
        replay_previous_prompt_tokens=totals["previous_prompt_tokens"] if replay_total else None,
        replay_shortfall_tokens=totals["shortfall_tokens"] if replay_total else None,
        non_cacheable_replies=stats.non_cacheable_replies,
        non_cacheable_by_kind=nc_by_kind,
        non_vision_turns_by_kind=nv_turns_by_kind,
        http_status_counts=dict(stats.http_counts), http_500_count=stats.http_counts["500"],
        ttft_p50_s=percentile(list(stats.ttfts_s), 50), ttft_p99_s=percentile(list(stats.ttfts_s), 99),
        itl_p50_ms=percentile(list(stats.itls_ms), 50), itl_p99_ms=percentile(list(stats.itls_ms), 99),
        stuck_slots=stats.stuck_slots, canary_probes=stats.canary_probes,
        canary_drifts=stats.canary_drifts, canary_baseline=stats.canary_baseline,
        fatal_errors=stats.fatal_errors, unexpected_restarts=stats.unexpected_restarts,
        lease_mismatches=stats.lease_mismatches, worker_exceptions=stats.worker_exceptions,
        shutdown_failures=manager.shutdown_failures if manager is not None else 0,
        rss_slope_mib_per_hour=rss_slope,
        rss_heap_slope_mib_per_hour=rss_heap_slope,
        rss_anon_slope_mib_per_hour=rss_anon_slope,
        rss_total_slope_mib_per_hour=rss_total_slope,
        rss_slope_required=rss_slope_required,
        min_mem_available_mib=min(mem_vals) if mem_vals else None,
        telemetry_samples=len(samples),
    )
    verdict = evaluate_soak(summary, mem_floor_mib=cfg.mem_floor_mib, max_rss_slope=cfg.max_rss_slope,
                            min_replay_hit_rate=cfg.min_replay_hit_rate)
    final_verdict = "PREEMPTED" if stopped_by_signal else verdict["verdict"]
    return dict(verdict=final_verdict, failures=verdict["failures"], summary=summary,
                chaos_log=stats.chaos_log, model=model, url=url,
                telemetry_path=str(telemetry_path), seed=cfg.seed,
                stopped_by_day_window=stopped_by_day_window,
                stopped_by_signal=stopped_by_signal, signal_num=signal_num)


def run_swarm(cfg: SwarmConfig):
    """Execute the full multi-agent swarm soak and write telemetry JSONL + summary JSON report."""
    validate_target_port(url=cfg.url, port=cfg.port)
    if not cfg.allow_day_window and in_blocked_day_window():
        raise RuntimeError("Refusing to run inside the 08:55-17:00 America/Chicago daily engine window. "
                           "Use --allow-day-window only for isolated non-GPU tests.")
    telemetry_path = cfg.telemetry_path or cfg.output.with_suffix(".telemetry.jsonl")
    server_log_path = cfg.output.with_suffix(".server.log")
    stop_ev = threading.Event()
    preempt_ev = threading.Event()
    manager = _ServerManager(cfg, server_log_path, preempt_ev=preempt_ev) if cfg.tree is not None else None
    if manager is not None:
        server_log_path.parent.mkdir(parents=True, exist_ok=True)
        server_log_path.write_text("", encoding="utf-8")  # truncate stale logs from prior runs (review S-L1)
    stats, samples, started = _SwarmStats(), [], time.monotonic()
    stopped_by_day_window = False
    relay = _SignalRelay(
        stop_ev, preempt_ev,
        on_signal=(lambda _sig: manager.preempt_terminate(done_ev=relay.done_ev)) if manager is not None else None,
    )
    relay.start()
    url, model = cfg.url, cfg.model
    try:
        try:
            if manager is not None:
                model = manager.start(stop_ev=stop_ev)
                url = f"http://127.0.0.1:{cfg.port}"
                cfg = SwarmConfig(**(cfg.__dict__ | dict(url=url, model=model)))
            elif not model:
                model = fetch_json(url, "/v1/models", timeout=10.0)[1]["data"][0]["id"]
        except _PreemptedStartError:
            pass
        if not (relay.stopped_by_signal or relay.signal_num is not None):
            run_canary(cfg, model, stats, manager=manager)
        if not (relay.stopped_by_signal or relay.signal_num is not None):
            specs = [("long", cfg.long_workers), ("short", cfg.short_workers), ("vision", cfg.vision_workers)]
            workers = [threading.Thread(target=_worker_loop, args=(f"{k}-{i}", k, cfg, model, stop_ev, stats, manager),
                                        daemon=True) for k, n in specs for i in range(n)]
            fault_plan = chaos_schedule(cfg.seed, max(12, int(cfg.duration_s / max(0.1, cfg.chaos_interval_s)) + 6))
            restarts = sorted(cfg.restart_at_s)
            non_eviction_faults = tuple(f for f in FAULT_CLASSES if f not in ("cache_eviction", "planned_restart"))

            def chaos_loop():
                rng, idx, sub_idx = random.Random(cfg.seed ^ 0x5A5A), 0, 0
                last_eviction_at = None
                while not stop_ev.wait(cfg.chaos_interval_s):
                    if manager is not None and restarts and time.monotonic() - started >= restarts[0]:
                        restarts.pop(0)
                        try:
                            inject_fault("planned_restart", cfg, model, rng, stats, manager, stop_ev=stop_ev)
                        except Exception as exc:
                            if not stop_ev.is_set():
                                with stats.lock:
                                    stats.chaos_events += 1
                                    stats.chaos_failures += 1
                                    stats.worker_exceptions += 1
                                    stats.chaos_log.append(dict(fault="planned_restart", ok=False, detail=str(exc)))
                        continue
                    fault = fault_plan[idx % len(fault_plan)]
                    idx += 1
                    if (fault == "cache_eviction" and cfg.eviction_cooldown_s > 0
                            and last_eviction_at is not None
                            and (time.monotonic() - last_eviction_at) < cfg.eviction_cooldown_s):
                        fault = non_eviction_faults[sub_idx % len(non_eviction_faults)]
                        sub_idx += 1
                    if fault == "cache_eviction":
                        last_eviction_at = time.monotonic()
                    try:
                        inject_fault(fault, cfg, model, rng, stats, manager, stop_ev=stop_ev)
                    except OSError as exc:
                        if stop_ev.is_set():
                            break
                        if manager is None or not manager.restarting.is_set():
                            with stats.lock:
                                stats.chaos_events += 1
                                stats.chaos_failures += 1
                                stats.chaos_log.append(dict(fault=fault, ok=False, detail=str(exc)))
                    except Exception as exc:
                        if stop_ev.is_set():
                            break
                        with stats.lock:
                            stats.chaos_events += 1
                            stats.chaos_failures += 1
                            stats.worker_exceptions += 1
                            stats.chaos_log.append(dict(fault=fault, ok=False, detail=str(exc)))
                    if fault == "cache_eviction":
                        last_eviction_at = time.monotonic()

            chaos_thread = threading.Thread(target=chaos_loop, daemon=True)
            for t in workers + [chaos_thread]:
                t.start()
            next_canary = started + cfg.canary_interval_s
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(telemetry_path, "w", encoding="utf-8") as tlog:
                while not stop_ev.is_set() and time.monotonic() - started < cfg.duration_s:
                    now = time.monotonic()
                    if not cfg.allow_day_window and in_blocked_day_window():
                        stopped_by_day_window = True
                        break
                    if manager is not None and not stop_ev.is_set() and not manager.restarting.is_set() and manager.pid is None:
                        with stats.lock:
                            stats.unexpected_restarts += 1
                            stats.fatal_errors += 1
                        break
                    if now >= next_canary and (manager is None or not manager.restarting.is_set()):
                        run_canary(cfg, model, stats, manager=manager)
                        next_canary = now + cfg.canary_interval_s
                    rec = _telemetry_record(now - started, cfg, stats, manager)
                    samples.append(rec)
                    tlog.write(json.dumps(rec) + "\n")
                    tlog.flush()
                    remaining = cfg.duration_s - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                    stop_ev.wait(min(cfg.telemetry_interval_s, remaining))
            stop_ev.set()
            signaled = relay.stopped_by_signal or relay.signal_num is not None
            if signaled:
                # Fast preemption path: terminate the managed server first (unblocking active HTTP workers)
                # and bound daemon thread joins so GPU memory releases well inside Kiln's 5.0s kill_grace_s.
                if manager is not None:
                    manager.stopped_for_shutdown = True
                    manager.stop(grace_s=manager._effective_preempt_grace_s())
                join_deadline = time.monotonic() + PREEMPT_JOIN_BUDGET_S
                for t in workers + [chaos_thread]:
                    rem = join_deadline - time.monotonic()
                    if rem > 0:
                        t.join(timeout=rem)
            else:
                for t in workers + [chaos_thread]:
                    t.join(timeout=15.0)
            if not signaled and (manager is None or not manager.stopped_for_shutdown):
                # Allow a brief drain window for the server to process TCP FIN on sockets closed at stop_ev.
                drain_deadline = time.monotonic() + 3.0
                try:
                    while True:
                        st, data = fetch_json(cfg.url, "/health", timeout=5.0)
                        if st != 200:
                            stats.record_status(st)
                            with stats.lock:
                                stats.fatal_errors += 1
                            break
                        if data.get("busy_sessions", 0) == 0:
                            break
                        if time.monotonic() >= drain_deadline:
                            with stats.lock:
                                stats.lease_mismatches += 1
                            break
                        time.sleep(0.1)
                except (OSError, ValueError, http.client.HTTPException):
                    with stats.lock:
                        stats.fatal_errors += 1
    finally:
        signaled = relay.stopped_by_signal or relay.signal_num is not None
        if manager is not None:
            manager.stop(grace_s=manager._effective_preempt_grace_s() if signaled else 15.0)
        relay.close()
    signaled = relay.stopped_by_signal or relay.signal_num is not None
    if manager is not None and server_log_path.is_file() and LEASE_LEAK_RE.search(server_log_path.read_text(errors="replace")):
        stats.lease_mismatches += 1
    report = _build_report(cfg, started, stats, samples, manager, model, url, telemetry_path,
                           stopped_by_day_window=stopped_by_day_window,
                           stopped_by_signal=signaled, signal_num=relay.signal_num)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help="Output JSON report path")
    p.add_argument("--telemetry", type=Path, default=None, help="Telemetry JSONL path (default <output>.telemetry.jsonl)")
    p.add_argument("--url", default=None, help="Running OpenAI-compatible server URL")
    p.add_argument("--model", default=None, help="Model ID (default from /v1/models)")
    p.add_argument("--tree", type=Path, default=None, help="Crucible checkout to launch server/ from")
    p.add_argument("--engine", type=Path, default=None, help="Crucible engine binary (with --tree)")
    p.add_argument("--checkpoint", type=Path, default=None, help="Model checkpoint directory (with --tree)")
    p.add_argument("--port", type=int, default=PORT, help="Isolated soak port (default 8794, never 8790)")
    p.add_argument("--server-args", default=SWARM_SERVER_ARGS, help="Server flags when managing --tree")
    p.add_argument("--conversation-cache-mib", type=int, default=None,
                   help="Override --conversation-cache-mib for managed --tree server (1..=131072; auto-sized by MemTotal when omitted)")
    p.add_argument("--duration-hours", type=float, default=None, help="Soak duration in hours (default 24.0)")
    p.add_argument("--duration-seconds", type=float, default=None, help="Soak duration in seconds (overrides hours)")
    p.add_argument("--long-workers", type=int, default=3)
    p.add_argument("--short-workers", type=int, default=3)
    p.add_argument("--vision-workers", type=int, default=1)
    p.add_argument("--chaos-interval-s", type=float, default=180.0)
    p.add_argument("--telemetry-interval-s", type=float, default=5.0)
    p.add_argument("--canary-interval-s", type=float, default=3600.0)
    p.add_argument("--stuck-threshold-s", type=float, default=120.0)
    p.add_argument("--slow-pause-s", type=float, default=10.0)
    p.add_argument("--restart-at-hours", default="12,20", help="Comma-separated restart hours for --tree mode")
    p.add_argument("--mem-floor-mib", type=float, default=16384.0)
    p.add_argument("--max-rss-slope", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--scale", type=float, default=1.0, help="Prompt-size scale factor (1.0 production, 0.01 smoke)")
    p.add_argument("--allow-day-window", action="store_true", help="Bypass 09:00-17:00 America/Chicago guard")
    args = p.parse_args(argv)
    if bool(args.url) == bool(args.tree) or (args.tree and not (args.engine and args.checkpoint)):
        p.error("Provide --url, or --tree together with --engine and --checkpoint.")
    if args.conversation_cache_mib is not None:
        if args.url:
            p.error("--conversation-cache-mib can only be used with --tree, not --url.")
        if args.conversation_cache_mib < 1 or args.conversation_cache_mib > MAX_CONVERSATION_CACHE_MIB:
            p.error(f"--conversation-cache-mib must be between 1 and {MAX_CONVERSATION_CACHE_MIB}.")
    try:
        validate_target_port(url=args.url, port=args.port)
    except ValueError as exc:
        p.error(str(exc))
    duration_s = args.duration_seconds if args.duration_seconds is not None else (args.duration_hours or 24.0) * 3600.0
    restarts = tuple(float(h.strip()) * 3600.0 for h in args.restart_at_hours.split(",") if h.strip()) if args.tree else ()
    return SwarmConfig(
        output=args.output, telemetry_path=args.telemetry, url=args.url, model=args.model,
        tree=args.tree, engine=args.engine, checkpoint=args.checkpoint, port=args.port,
        server_args=args.server_args, conversation_cache_mib=args.conversation_cache_mib,
        duration_s=duration_s, long_workers=args.long_workers,
        short_workers=args.short_workers, vision_workers=args.vision_workers,
        chaos_interval_s=args.chaos_interval_s, telemetry_interval_s=args.telemetry_interval_s,
        canary_interval_s=args.canary_interval_s, stuck_threshold_s=args.stuck_threshold_s,
        slow_pause_s=args.slow_pause_s, restart_at_s=restarts, mem_floor_mib=args.mem_floor_mib,
        max_rss_slope=args.max_rss_slope, seed=args.seed, scale=args.scale,
        allow_day_window=args.allow_day_window,
    )


def main(argv=None):
    cfg = parse_args(argv)
    try:
        report = run_swarm(cfg)
    except Exception as exc:
        print(json.dumps(dict(verdict="ERROR", error=str(exc))), flush=True)
        return 2
    print(json.dumps(dict(verdict=report["verdict"], failures=report["failures"], summary=report["summary"])), flush=True)
    if report.get("stopped_by_signal"):
        sig = report.get("signal_num")
        return (128 + sig) if isinstance(sig, int) and sig > 0 else (128 + int(signal.SIGTERM))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
