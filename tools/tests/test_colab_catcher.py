# SPDX-License-Identifier: Apache-2.0
"""Exercise the real command boundary without a Colab account or accelerator."""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

COLAB = Path(__file__).resolve().parents[1] / "colab"
sys.path.insert(0, str(COLAB))
import colab_catcher as catcher

FAKE = r"""
import hashlib, json, os, signal, sys
from pathlib import Path

args = sys.argv[1:]
cmd = args[0]
assert os.environ['COLAB_CLI_ASSIGN_RETRIES'] == '0'
assert os.environ['COLAB_CLI_REQUEST_TIMEOUT'] == '60'
root = Path(__file__).parent
mode = os.environ.get('FAKE_MODE', '')
state = root / 'active'
active = state.read_text() if state.exists() else ''
with (root / 'calls').open('a') as f:
    print(json.dumps(args), file=f)
if cmd == 'version':
    print('Version: 0.8.1')
elif cmd == 'usage':
    count = int(bool(active))
    balance = 159 if active and mode == 'budget' else 200
    print(f'Current balance: {balance}.00 compute units')
    print(f'Usage rate: {10 * count}.00/hr')
    print(f'Active assignments: {count}')
elif cmd == 'sessions':
    if mode == 'bad-status':
        print('Unavailable')
    elif active or mode == 'busy':
        print(f'[{active or "other"}] vm | Hardware: GPU | Shape: High | Variant: GPU')
    else:
        print('[colab] No active sessions found on server.')
elif cmd == 'new':
    assert not active
    if mode == 'capacity' and (root / 'calls').read_text().count('["new"') <= 2:
        print('[colab] Backend returned HTTP 503 while allocating GPU.', file=sys.stderr)
        sys.exit(1)
    state.write_text(args[args.index('--session') + 1])
    if mode == 'ambiguous':
        sys.exit(1)
    print('[colab] Session READY.')
elif cmd == 'stop':
    if active:
        assert args == ['stop', '--session', active]
    if mode != 'stuck' and not (mode == 'retry-stop' and (root / 'calls').read_text().count('["stop"') == 1):
        state.write_text('')
    else:
        sys.exit(1)
else:
    assert active and args[args.index('--session') + 1] == active
    if cmd == 'exec':
        code = sys.stdin.read()
        compile(code, 'remote', 'exec')
        if 'pilot' in code:
            (root / 'pilot').write_text(code)
            if mode in ('SIGINT', 'SIGTERM', 'SIGHUP'):
                os.kill(os.getppid(), getattr(signal, mode))
            if mode == 'verify':
                sys.exit(1)
        if 'full' in code:
            (root / 'full').write_text(code)
    elif cmd == 'download':
        remote, dest = args[-2:]
        data = b'fixture'
        sha = hashlib.sha256(data).hexdigest()
        if remote.endswith('.json'):
            data = json.dumps(dict(tokens=5010000, loss_before=3.0, loss_after=4.0 if mode=='loss' else 2.5,
                           sha256=sha, delta_l2=1, tensors=18, chunks=1)).encode()
        elif remote.endswith('.sha256'):
            data = (sha+'  draft_overlay.safetensors\n').encode()
        elif mode == 'corrupt':
            data = b'wrong'
        Path(dest).write_bytes(data)
    else:
        assert cmd in ('upload', 'drivemount')
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    cli = tmp_path / "colab"
    cli.write_text(f"#!{sys.executable} -S\n" + FAKE)
    cli.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FAKE_MODE", "")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def calls(root):
    return [json.loads(line) for line in (root / "calls").read_text().splitlines()]


def stopped(root):
    assert (root / "active").read_text() == ""
    commands = [row[0] for row in calls(root)]
    final = commands[len(commands) - commands[::-1].index("stop") :]
    assert "sessions" in final and "usage" in final


FULL = ["--mode", "full", "--max-units", "40", "--output", "out"]


def test_dry_and_bad_limits(fake):
    catcher.main([])
    for argv in (["--max-units", "nan"], ["--max-units", "0"], ["--max-wall-s", "-1"], ["--gpus", "H100"]):
        with pytest.raises(SystemExit):
            catcher.main(argv)
    assert not (fake / "calls").exists()


@pytest.mark.parametrize("mode", ["busy", "bad-status"])
def test_no_allocation(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(RuntimeError):
        catcher.main(FULL)
    assert {row[0] for row in calls(fake)} <= {"version", "usage", "sessions"}


def test_backoff_priority_and_full(fake, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "capacity")
    waits = []
    monkeypatch.setattr(catcher, "pause", lambda seconds: waits.append(seconds))
    catcher.main([*FULL, "--gpus", "G4", "A100:high-mem"])
    assert len(waits) == 1 and 270 <= waits[0] <= 330
    rows = calls(fake)
    new = [row for row in rows if row[0] == "new"]
    assert [r[r.index("--gpu") + 1] for r in new] == ["G4", "A100", "G4"]
    assert ["--high-mem" in r for r in new] == [False, True, False]
    for i, row in enumerate(rows):
        if row[0] == "new":
            assert rows[i - 1][0] == "sessions"
    assert (fake / "pilot").exists() and "5000000" in (fake / "full").read_text()
    assert any(row[0] == "drivemount" for row in rows)
    for phase in ("pilot", "full"):
        folder = fake / "out" / phase
        assert (folder / "draft_overlay.safetensors").read_bytes() == b"fixture"
        assert (
            (folder / "draft_overlay.safetensors.sha256")
            .read_text()
            .startswith(hashlib.sha256(b"fixture").hexdigest())
        )
        assert (folder / "metrics.json").is_file()
    stopped(fake)


@pytest.mark.parametrize("mode", ["budget", "verify", "loss", "ambiguous", "corrupt"])
def test_abort_before_full(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(RuntimeError):
        catcher.main(FULL)
    assert not (fake / "full").exists()
    assert all(row[0] != "drivemount" for row in calls(fake))
    if mode == "budget":
        assert not (fake / "pilot").exists()
    stopped(fake)


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_real_signal(fake, monkeypatch, sig):
    monkeypatch.setenv("FAKE_MODE", sig)
    result = subprocess.run([sys.executable, COLAB / "colab_catcher.py", *FULL], timeout=30, check=False)
    assert result.returncode != 0 and not (fake / "full").exists()
    stopped(fake)


def test_stop_must_be_verified(fake, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "stuck")
    monkeypatch.setattr(catcher.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="stop"):
        catcher.main(["--max-units", "40"])
    assert sum(row[0] == "stop" for row in calls(fake)) >= 2


def test_pilot_only_retries_stop(fake, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "retry-stop")
    monkeypatch.setattr(catcher.time, "sleep", lambda _: None)
    catcher.main(["--max-units", "40"])
    assert (fake / "pilot").exists() and not (fake / "full").exists()
    stopped(fake)


@pytest.mark.parametrize("phase", ["pilot", "full"])
def test_runtime_phases(tmp_path, monkeypatch, phase):
    import nano_job as job

    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job, "HERE", tmp_path)
    monkeypatch.setattr(job, "gpu", lambda _: "packed")
    monkeypatch.setattr(job.shutil, "disk_usage", lambda _: SimpleNamespace(free=96 * 2**30))
    calls = []
    monkeypatch.setattr(job, "setup", lambda method: calls.append(method))
    tokens = 8192 if phase == "pilot" else 5000000
    if phase == "full":
        with pytest.raises(RuntimeError, match="Drive"):
            job.main(phase, tokens)
        (tmp_path / "drive/MyDrive").mkdir(parents=True)

    def run(argv, *, check, env):
        assert check and env["NANO_STOP_FILE"] == str(tmp_path / "nano.stop")
        command = argv[2]
        calls.append(command)
        target = argv[argv.index("--run") + 1]
        target.mkdir(exist_ok=True)
        assert target.name == ("nano-pilot" if phase == "pilot" else "nano-mtp-full")
        if command == "train-overlay":
            assert ("--pilot-check" in argv) == (phase == "pilot")
        if command == "export-overlay":
            (target / job.OVERLAY).write_bytes(b"overlay")
            (target / (job.OVERLAY + ".sha256")).write_text("fixture")
        result = argv[argv.index("--result") + 1]
        result.write_text(json.dumps({"tokens": tokens, "loss_before": 3.0, "loss_after": 2.0}))

    monkeypatch.setattr(subprocess, "run", run)
    job.main(phase, tokens)
    assert calls == (["packed"] if phase == "pilot" else []) + [
        "generate-traces",
        "train-overlay",
        "export-overlay",
        "verify-overlay",
    ]
    assert json.loads((tmp_path / "metrics.json").read_text())["tokens"] == tokens
    assert (tmp_path / "overlay-0.bin").read_bytes() == b"overlay"


def test_setup_pin_and_gpu_preflight(monkeypatch, tmp_path):
    import nano_job

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA RTX PRO 6000, 12.0, 89000\n")
    assert nano_job.gpu(True) == "packed"
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: commands.append(list(map(str, argv))))
    nano_job.setup("packed", tmp_path)
    flat = " ".join(arg for cmd in commands for arg in cmd)
    assert "torch==2.14.0" in flat and "mistral-common==2.0.0rc1" in flat
    assert "vllm" not in flat and "9cd610c3" in flat
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "A100, 8.0, 40100\n")
    with pytest.raises(RuntimeError, match="74 GiB"):
        nano_job.gpu(True)
    assert nano_job.gpu(False) == "train"


@pytest.mark.parametrize("cause", ["time", "units", "meter"])
def test_during_long_stage(fake, monkeypatch, cause):
    clock = [10.0]
    commands = []
    checks = []

    def usage():
        checks.append(clock[0])
        if len(checks) == 1:
            return 200, 10, 1
        if cause == "meter":
            raise RuntimeError("meter unavailable")
        return (160 if cause == "units" else 200), 10, 1

    class Process:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            commands.append("close")

        def communicate(self, code=None, timeout=None):
            if timeout == catcher.GRACE:
                commands.append("checkpoint")
                self.finished = True
                return
            clock[0] += catcher.POLL + 1
            raise subprocess.TimeoutExpired("exec", timeout)

        def poll(self):
            return 1 if getattr(self, "finished", False) else None

    def control(cmd, *args, **kw):
        assert args[:2] == ("--session", "mine") and args[-1] == "nano.stop"
        commands.append(cmd)

    monkeypatch.setattr(catcher, "usage", usage)
    monkeypatch.setattr(catcher, "control", control)
    monkeypatch.setattr(catcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: Process())
    deadline = catcher.RESERVE + 25 if cause == "time" else 3600
    with catcher.exclusive(), pytest.raises(RuntimeError):
        catcher.Session("mine", catcher.Meter(200, 40, deadline, 0)).run("exec", code="pass")
    assert len(checks) == 2 and commands == ["upload", "checkpoint", "close"]


def test_small_budget_and_exclusive(fake):
    with pytest.raises(RuntimeError, match="Insufficient"):
        catcher.main(["--max-units", "0.01"])
    assert not any(row[0] == "new" for row in calls(fake))
    with catcher.exclusive(), pytest.raises(RuntimeError, match="Another"):
        catcher.main(FULL)


def test_ambiguous_assignment_needs_stable_zero(fake, monkeypatch):
    checks = []
    stops = []
    monkeypatch.setattr(catcher.time, "sleep", lambda _: None)

    def control(cmd, *args, **kw):
        if cmd == "new":
            raise subprocess.TimeoutExpired(cmd, 130)
        if cmd == "stop":
            stops.append(args)
            return subprocess.CompletedProcess(args, 1)
        if cmd == "sessions":
            checks.append(cmd)
            # First poll after the timeout still shows the old state.
            output = catcher.IDLE if len(checks) <= 2 else "[?] unknown | Hardware: GPU"
            return subprocess.CompletedProcess(args, 0, output)
        return subprocess.CompletedProcess(args, 0, "Version: 0.8.1")

    monkeypatch.setattr(catcher, "control", control)
    monkeypatch.setattr(catcher, "usage", lambda: (200.0, 0.0, 0))
    with pytest.raises(RuntimeError, match="stop"):
        catcher.main(FULL)
    assert len(stops) >= 2 and all(s == stops[0] for s in stops)
    assert stops[0][0] == "--session" and stops[0][1].startswith("nano-")


def test_stop_requires_zero_rate(fake, monkeypatch):
    monkeypatch.setattr(catcher.time, "sleep", lambda _: None)
    monkeypatch.setattr(catcher, "usage", lambda: (200, 10, 0))
    with pytest.raises(RuntimeError, match="stop"):
        catcher.stop("nano-123")


def test_corrupt_rerun_preserves_results(fake, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "corrupt")
    pilot = fake / "out/pilot"
    pilot.mkdir(parents=True)
    files = [
        pilot / name
        for name in ("metrics.json", "draft_overlay.safetensors", "draft_overlay.safetensors.sha256")
    ]
    for path in files:
        path.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="SHA-256"):
        catcher.main(FULL)
    assert all(path.read_bytes() == b"previous" for path in files)
    stopped(fake)


def test_no_poll_after_wall_limit(fake, monkeypatch):
    now = [0]
    monkeypatch.setattr(catcher.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(catcher, "pause", lambda _: now.__setitem__(0, 900))
    monkeypatch.setattr(catcher, "usage", lambda: (200, 0, 0))
    checks = []
    monkeypatch.setattr(catcher, "idle", lambda: checks.append(now[0]) or True)
    monkeypatch.setattr(
        catcher,
        "control",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(
            [], int(cmd == "new"), "Version: 0.8.1", "HTTP 503"
        ),
    )
    with pytest.raises(RuntimeError):
        catcher.main([*FULL, "--max-wall-s", "900"])
    assert max(checks) < 900


def test_budget_includes_three_bounded_stop_attempts():
    assert catcher.RESERVE >= catcher.GRACE + catcher.POLL + 11 * catcher.CONTROL


def test_meter_bounds_even_with_lag():
    rng = random.Random(520)
    for _ in range(100):
        limit = rng.uniform(1, 100)
        rate = rng.uniform(0.1, 35)
        total = rng.uniform(300, 30000)
        meter = catcher.Meter(200, limit, total, 0)
        previous = float("inf")
        for elapsed in sorted(rng.sample(range(30000), 25)):
            left = meter.remaining(200, rate, elapsed)
            assert left <= previous
            assert left <= min(total, limit * 3600 / rate) - elapsed + 1e-6
            previous = left


def test_known_cli_banners_ignored_and_unknown_rejected(monkeypatch):
    banners = [
        (
            "[colab] A new version (0.8.2) is available.\n"
            "[colab] You can run 'colab update --install' to upgrade in place.\n"
            "[colab] Run 'uv tool install -U google-colab-cli' to update.\n"
            '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n'
        ),
        (
            "[colab] A new version (0.8.2) is available.\n"
            "[colab] Run 'colab update' to update.\n"
            '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n'
        ),
        (
            "[colab] Notice: maintenance window tomorrow.\n"
            '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n'
            "[colab] Pruned 2 stale local session(s).\n"
        ),
    ]
    for banner in banners:
        outputs = {
            "usage": banner
            + "Current balance: 199.50 compute units\nUsage rate: 10.00/hr\nActive assignments: 1\n",
            "sessions": banner + "[colab] No active sessions found on server.\n",
        }
        monkeypatch.setattr(
            catcher, "control", lambda cmd, *a, **kw: subprocess.CompletedProcess([], 0, outputs[cmd], "")
        )
        assert catcher.usage() == (199.5, 10.0, 1)
        assert catcher.idle() is True

    outputs = {
        "usage": banners[0]
        + "Unexpected extra line\n"
        + "Current balance: 199.50 compute units\nUsage rate: 10.00/hr\nActive assignments: 1\n",
        "sessions": banners[0] + "[nano-1] vm | Hardware: GPU\n",
    }
    monkeypatch.setattr(
        catcher, "control", lambda cmd, *a, **kw: subprocess.CompletedProcess([], 0, outputs[cmd], "")
    )
    assert catcher.idle() is False
    with pytest.raises(RuntimeError, match="balance"):
        catcher.usage()


def test_stop_sleeps_even_when_cancelled(monkeypatch):
    sleeps = []
    monkeypatch.setattr(catcher.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(catcher, "control", lambda *a, **kw: subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(catcher, "idle", lambda: True)
    monkeypatch.setattr(catcher, "usage", lambda: (200.0, 0.0, 0))
    catcher.CANCEL.set()
    try:
        catcher.stop("nano-cancel", uncertain=True)
    finally:
        catcher.CANCEL.clear()
    assert sleeps == [2]


def test_first_session_check_retries_startup_meter_lag(monkeypatch):
    readings = iter([(200.0, 0.0, 0), (200.0, 0.0, 1), (200.0, 10.0, 1)])
    waits = []
    monkeypatch.setattr(catcher, "usage", lambda: next(readings))
    monkeypatch.setattr(catcher, "pause", lambda s: waits.append(s))
    monkeypatch.setattr(catcher.time, "monotonic", lambda: 100.0)
    session = catcher.Session("nano-lag", catcher.Meter(200.0, 40.0, 3600.0, 100.0))
    session.check()
    assert waits == [2, 2] and session.metered is True

    # After initial metering succeeds, a drop to zero fails fast with no retry.
    monkeypatch.setattr(catcher, "usage", lambda: (199.0, 0.0, 0))
    monkeypatch.setattr(catcher.time, "monotonic", lambda: 200.0)
    with pytest.raises(RuntimeError, match="billing rate"):
        session.check()
    assert waits == [2, 2]


def test_skip_sleep_when_remaining_wall_window_too_small(fake, monkeypatch):
    now = [0.0]
    waits = []
    monkeypatch.setattr(catcher.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(catcher, "pause", lambda s: waits.append(s))
    monkeypatch.setattr(catcher, "usage", lambda: (200.0, 0.0, 0))
    monkeypatch.setattr(catcher, "idle", lambda: True)

    def fake_control(cmd, *a, **kw):
        if cmd == "new":
            now[0] += 40.0
            return subprocess.CompletedProcess([], 1, "", "HTTP 503")
        return subprocess.CompletedProcess([], 0, "Version: 0.8.1", "")

    monkeypatch.setattr(catcher, "control", fake_control)
    with pytest.raises(RuntimeError, match="wall time"):
        catcher.main([*FULL, "--max-wall-s", "700"])
    assert waits == []
