"""Unit and integration tests for tools/gpu-run (event-driven flock and private lock safety)."""
from __future__ import annotations

import fcntl
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "gpu-run"
EXPIRED = 75


def load_gpu_run(module_name: str = "crucible_public_gpu_run"):
    """Load tools/gpu-run as a Python module without writing bytecode beside it."""
    old_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loader = importlib.machinery.SourceFileLoader(module_name, str(SCRIPT))
        spec = importlib.util.spec_from_loader(module_name, loader)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old_flag


def make_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def open_private_lock(path: Path) -> int:
    make_private_dir(path.parent)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    os.fchmod(fd, 0o600)
    return fd


def wait_for_flock_waiter(lock_path: Path, waiter_pid: int, timeout_s: float = 5.0) -> bool:
    """Wait until /proc/locks shows waiter_pid blocked on lock_path's inode."""
    st = os.stat(lock_path)
    target = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            lines = Path("/proc/locks").read_text().splitlines()
        except OSError:
            return False
        for line in lines:
            parts = line.split()
            if (
                len(parts) >= 7
                and parts[1] == "->"
                and parts[2] == "FLOCK"
                and parts[5] == str(waiter_pid)
                and parts[6] == target
            ):
                return True
        select.select([], [], [], 0.005)
    return False


def run_gpu(
    args: list[str],
    env_updates: dict[str, str | None],
    umask_val: int | None = None,
    timeout: float = 10.0,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    for k, v in env_updates.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v

    def _set_umask() -> None:
        if umask_val is not None:
            os.umask(umask_val)

    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        preexec_fn=_set_umask if umask_val is not None else None,
    )


def test_no_time_sleep_in_gpu_run():
    source = SCRIPT.read_text()
    assert "time.sleep" not in source
    assert "POLL_S" not in source


def test_default_lock_uses_xdg_state_home_and_home_fallback(tmp_path: Path):
    xdg_state = make_private_dir(tmp_path / "xdg_state")
    res = run_gpu(
        ["--", sys.executable, "-c", "print('ok')"],
        {"GPU_RUN_LOCK": None, "XDG_STATE_HOME": str(xdg_state), "HOME": str(tmp_path / "unused_home")},
        umask_val=0o002,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"
    expected = xdg_state / "crucible" / "gpu.lock"
    assert expected.is_file()
    assert stat.S_IMODE(expected.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(expected.stat().st_mode) == 0o600

    home_dir = make_private_dir(tmp_path / "fake_home")
    res_home = run_gpu(
        ["--", sys.executable, "-c", "print('home-ok')"],
        {"GPU_RUN_LOCK": None, "XDG_STATE_HOME": None, "HOME": str(home_dir)},
        umask_val=0o002,
    )
    assert res_home.returncode == 0, res_home.stderr
    assert res_home.stdout.strip() == "home-ok"
    home_lock = home_dir / ".local" / "state" / "crucible" / "gpu.lock"
    assert home_lock.is_file()
    assert stat.S_IMODE(home_lock.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(home_lock.stat().st_mode) == 0o600


def test_gpu_run_lock_env_override_and_permissions_under_umask_0002(tmp_path: Path):
    base = make_private_dir(tmp_path / "base")
    lock_path = base / "nested" / "crucible" / "custom.lock"
    res = run_gpu(
        ["-p", "1", "--", sys.executable, "-c", "import sys; sys.exit(7)"],
        {"GPU_RUN_LOCK": str(lock_path)},
        umask_val=0o002,
    )
    assert res.returncode == 7, res.stderr
    assert lock_path.is_file()
    assert stat.S_IMODE(lock_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


def test_zero_wait_attempts_once_nonblocking(tmp_path: Path):
    lock_path = tmp_path / "state" / "gpu.lock"
    fd = open_private_lock(lock_path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        busy = run_gpu(["-w", "0", "--", "true"], {"GPU_RUN_LOCK": str(lock_path)})
        assert busy.returncode == EXPIRED
        assert "wait of 0 s expired" in busy.stderr
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    free = run_gpu(["-w", "0", "--", sys.executable, "-c", "print('free')"], {"GPU_RUN_LOCK": str(lock_path)})
    assert free.returncode == 0, free.stderr
    assert free.stdout.strip() == "free"


def test_fractional_timeout_exits_75_when_lock_held(tmp_path: Path):
    lock_path = tmp_path / "state" / "gpu.lock"
    fd = open_private_lock(lock_path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        res = run_gpu(["-w", "0.12", "--", "true"], {"GPU_RUN_LOCK": str(lock_path)}, timeout=5.0)
        assert res.returncode == EXPIRED
        assert "wait of 0.12 s expired" in res.stderr
    finally:
        os.close(fd)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc/locks check")
def test_blocking_flock_handoff_wakes_on_release(tmp_path: Path):
    lock_path = tmp_path / "state" / "gpu.lock"
    make_private_dir(lock_path.parent)
    holder_code = (
        "import fcntl, os, sys; "
        "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600); "
        "os.fchmod(fd, 0o600); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "sys.stdout.write('locked\\n'); sys.stdout.flush(); "
        "sys.stdin.readline(); "
        "fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    waiter = None
    try:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "locked"
        env = dict(os.environ, GPU_RUN_LOCK=str(lock_path))
        waiter = subprocess.Popen(
            [sys.executable, str(SCRIPT), "-w", "10", "--", sys.executable, "-c", "print('acquired')"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert wait_for_flock_waiter(lock_path, waiter.pid, timeout_s=5.0), (
            "waiter did not block inside kernel flock(LOCK_EX)"
        )
        assert waiter.poll() is None
        holder.stdin.write("release\n")
        holder.stdin.flush()
        holder.wait(timeout=5.0)
        out, err = waiter.communicate(timeout=5.0)
        assert waiter.returncode == 0, err
        assert out.strip() == "acquired"
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5.0)
        if waiter is not None and waiter.poll() is None:
            waiter.kill()
            waiter.wait(timeout=5.0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux SIGALRM/ITIMER_REAL")
def test_masked_sigalrm_and_active_itimer_fallback(tmp_path: Path):
    mod = load_gpu_run()
    lock_path = tmp_path / "state" / "gpu.lock"
    holder_fd = open_private_lock(lock_path)
    waiter_fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX)

        # Masked SIGALRM must not hang in blocking flock.
        prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            assert mod.acquire_lock(waiter_fd, 0.08) is False
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

        # Pre-existing ITIMER_REAL must not be clobbered or cause a hang.
        prev_handler = signal.signal(signal.SIGALRM, lambda *_: None)
        signal.setitimer(signal.ITIMER_REAL, 30.0)
        try:
            assert mod.acquire_lock(waiter_fd, 0.08) is False
            remaining, _ = signal.getitimer(signal.ITIMER_REAL)
            assert remaining > 10.0
        finally:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev_handler)

        # Normal path restores SIGALRM handler and clears ITIMER_REAL.
        before = signal.getsignal(signal.SIGALRM)
        assert mod.acquire_lock(waiter_fd, 0.05) is False
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
        assert signal.getsignal(signal.SIGALRM) is before
    finally:
        os.close(waiter_fd)
        os.close(holder_fd)


def test_symlink_lock_is_refused(tmp_path: Path):
    state_dir = make_private_dir(tmp_path / "state")
    target = state_dir / "real.txt"
    target.write_text("keep")
    os.chmod(target, 0o600)
    link_lock = state_dir / "gpu.lock"
    link_lock.symlink_to(target)
    marker = state_dir / "ran"

    res = run_gpu(
        ["-w", "1", "--", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"],
        {"GPU_RUN_LOCK": str(link_lock)},
    )
    assert res.returncode not in (0, EXPIRED)
    assert not marker.exists()
    assert target.read_text() == "keep"


def test_symlink_parent_and_ancestor_dir_refused(tmp_path: Path):
    base = make_private_dir(tmp_path / "base")
    real_dir = make_private_dir(base / "real_dir")
    link_leaf = base / "link_leaf"
    link_leaf.symlink_to(real_dir)
    marker = base / "ran"

    res_leaf = run_gpu(
        ["-w", "1", "--", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"],
        {"GPU_RUN_LOCK": str(link_leaf / "gpu.lock")},
    )
    assert res_leaf.returncode not in (0, EXPIRED)
    assert not marker.exists()

    res_ancestor = run_gpu(
        ["-w", "1", "--", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"],
        {"GPU_RUN_LOCK": str(link_leaf / "nested" / "gpu.lock")},
    )
    assert res_ancestor.returncode not in (0, EXPIRED)
    assert not marker.exists()


def test_fifo_lock_is_refused_without_blocking(tmp_path: Path):
    state_dir = make_private_dir(tmp_path / "state")
    fifo_lock = state_dir / "gpu.lock"
    os.mkfifo(fifo_lock, 0o600)
    marker = state_dir / "ran"

    res = run_gpu(
        ["-w", "1", "--", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"],
        {"GPU_RUN_LOCK": str(fifo_lock)},
        timeout=5.0,
    )
    assert res.returncode not in (0, EXPIRED)
    assert not marker.exists()


def test_group_writable_lock_and_parent_dir_are_refused(tmp_path: Path):
    base = make_private_dir(tmp_path / "base")
    gw_dir = base / "gw_dir"
    gw_dir.mkdir()
    os.chmod(gw_dir, 0o775)
    res_dir = run_gpu(["-w", "1", "--", "true"], {"GPU_RUN_LOCK": str(gw_dir / "gpu.lock")})
    assert res_dir.returncode not in (0, EXPIRED)

    ok_dir = make_private_dir(base / "ok_dir")
    gw_lock = ok_dir / "gpu.lock"
    gw_lock.write_text("")
    os.chmod(gw_lock, 0o664)
    res_lock = run_gpu(["-w", "1", "--", "true"], {"GPU_RUN_LOCK": str(gw_lock)})
    assert res_lock.returncode not in (0, EXPIRED)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc/locks check")
def test_unlink_and_replace_while_waiting_prevents_overlap(tmp_path: Path):
    lock_path = tmp_path / "state" / "gpu.lock"
    make_private_dir(lock_path.parent)
    log_path = tmp_path / "events.log"

    holder_a_code = (
        "import fcntl, os, sys; "
        "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600); "
        "os.fchmod(fd, 0o600); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "sys.stdout.write('a_locked\\n'); sys.stdout.flush(); "
        "sys.stdin.readline(); "
        "fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)"
    )
    holder_c_code = (
        "import sys; from pathlib import Path; "
        "p = Path(sys.argv[1]); "
        "p.open('a').write('c_start\\n'); "
        "sys.stdout.write('c_locked\\n'); sys.stdout.flush(); "
        "sys.stdin.readline(); "
        "p.open('a').write('c_end\\n')"
    )
    waiter_b_code = (
        "import sys; from pathlib import Path; "
        "Path(sys.argv[1]).open('a').write('b_start\\n')"
    )

    env = dict(os.environ, GPU_RUN_LOCK=str(lock_path))
    holder_a = subprocess.Popen(
        [sys.executable, "-c", holder_a_code, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    waiter_b = None
    holder_c = None
    try:
        assert holder_a.stdout is not None and holder_a.stdin is not None
        assert holder_a.stdout.readline().strip() == "a_locked"

        waiter_b = subprocess.Popen(
            [sys.executable, str(SCRIPT), "-w", "10", "--", sys.executable, "-c", waiter_b_code, str(log_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        assert wait_for_flock_waiter(lock_path, waiter_b.pid, timeout_s=5.0)

        # Unlink the locked inode while waiter_b blocks on it, then start holder_c on a new inode.
        lock_path.unlink()
        holder_c = subprocess.Popen(
            [sys.executable, str(SCRIPT), "-w", "10", "--", sys.executable, "-c", holder_c_code, str(log_path)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        assert holder_c.stdout is not None and holder_c.stdin is not None
        assert holder_c.stdout.readline().strip() == "c_locked"

        # Release holder_a on the unlinked inode: waiter_b must re-open and block behind holder_c.
        holder_a.stdin.write("go\n")
        holder_a.stdin.flush()
        holder_a.wait(timeout=5.0)

        assert wait_for_flock_waiter(lock_path, waiter_b.pid, timeout_s=5.0), (
            "waiter_b did not re-open and block on the replacement lock inode"
        )
        assert log_path.read_text().splitlines() == ["c_start"]

        holder_c.stdin.write("go\n")
        holder_c.stdin.flush()
        _, err_c = holder_c.communicate(timeout=5.0)
        assert holder_c.returncode == 0, err_c
        _, err_b = waiter_b.communicate(timeout=5.0)
        assert waiter_b.returncode == 0, err_b
        assert log_path.read_text().splitlines() == ["c_start", "c_end", "b_start"]
    finally:
        for proc in (holder_a, holder_c, waiter_b):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5.0)


def test_preexisting_owned_0644_lock_and_0755_dir_are_tightened_to_0600_0700(tmp_path: Path):
    state_dir = tmp_path / "state_755"
    state_dir.mkdir(mode=0o755)
    os.chmod(state_dir, 0o755)
    lock_path = state_dir / "gpu.lock"
    lock_path.write_text("")
    os.chmod(lock_path, 0o644)

    res = run_gpu(["-w", "1", "--", "true"], {"GPU_RUN_LOCK": str(lock_path)}, umask_val=0o002)
    assert res.returncode == 0, res.stderr
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


def test_relative_xdg_state_home_is_ignored_per_xdg_spec(tmp_path: Path):
    fake_home = make_private_dir(tmp_path / "home")
    work_dir = make_private_dir(tmp_path / "cwd")
    res = run_gpu(
        ["--", "true"],
        {"GPU_RUN_LOCK": None, "XDG_STATE_HOME": "relative/state", "HOME": str(fake_home)},
        umask_val=0o002,
        cwd=work_dir,
    )
    assert res.returncode == 0, res.stderr
    assert (fake_home / ".local" / "state" / "crucible" / "gpu.lock").is_file()
    assert not (work_dir / "relative").exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux ITIMER_REAL")
def test_large_wait_caps_setitimer_step_without_overflow(tmp_path: Path, monkeypatch):
    mod = load_gpu_run("crucible_public_gpu_run_overflow")
    lock_path = tmp_path / "state" / "gpu.lock"
    holder_fd = open_private_lock(lock_path)
    waiter_fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
    recorded_steps: list[float] = []
    real_setitimer = signal.setitimer

    def fake_setitimer(which, delay, interval=0.0):
        if delay > 0:
            recorded_steps.append(delay)
        return real_setitimer(which, delay, interval)

    def fake_libc_flock(_fd, _op):
        return 0

    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        monkeypatch.setattr(signal, "setitimer", fake_setitimer)
        monkeypatch.setattr(mod, "_load_libc_flock", lambda: fake_libc_flock)
        assert mod.acquire_lock(waiter_fd, 1e20) is True
        assert recorded_steps == [3600.0]
    finally:
        os.close(waiter_fd)
        os.close(holder_fd)


def test_shell_scripts_and_oracle_docs_precreate_lock_under_umask_077_and_align_xdg(tmp_path: Path):
    expected_expr = '${GPU_RUN_LOCK:-${XDG_STATE_HOME:-$HOME/.local/state}/crucible/gpu.lock}'
    for rel in (
        "bench/qsa_long_run.sh",
        "bench/qsa_spec_run.sh",
        "docs/oracle/oracle-baseline.md",
        "docs/oracle/oracle-baseline-405.md",
    ):
        text = (ROOT / rel).read_text()
        assert expected_expr in text, rel
        assert ': >> "$lock"' in text, rel

    fake_xdg = make_private_dir(tmp_path / "xdg")
    snippet = (
        f'lock="{expected_expr}"; '
        '(umask 077 && mkdir -p "$(dirname "$lock")" && : >> "$lock"); '
        'flock -w 5 "$lock" true'
    )
    env = dict(os.environ, XDG_STATE_HOME=str(fake_xdg))
    env.pop("GPU_RUN_LOCK", None)
    res = subprocess.run(
        ["bash", "-c", snippet],
        env=env,
        capture_output=True,
        text=True,
        timeout=5.0,
        preexec_fn=lambda: os.umask(0o002),
    )
    assert res.returncode == 0, res.stderr
    created = fake_xdg / "crucible" / "gpu.lock"
    assert stat.S_IMODE(created.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(created.stat().st_mode) == 0o600
    follow = run_gpu(["-w", "1", "--", "true"], {"GPU_RUN_LOCK": None, "XDG_STATE_HOME": str(fake_xdg)}, umask_val=0o002)
    assert follow.returncode == 0, follow.stderr
