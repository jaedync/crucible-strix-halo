# SPDX-License-Identifier: Apache-2.0
"""Wait for one Colab GPU, run a gated Nano job and verify shutdown. Dry by default."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from nemochonk_mtp_distill import positive, rate

HERE = Path(__file__).resolve().parent
GPUS = ("G4", "A100:high-mem")
SCRIPTS = (
    "nano_job.py",
    "nano_mx.py",
    "nano_overlay.py",
    "nano_teacher.py",
    "nano_traces.py",
    "nano_train.py",
    "nemochonk_mtp_distill.py",
)
OVERLAY = "draft_overlay.safetensors"
PILOT = 8192
POLL = 20
CONTROL = 15
ASSIGN = 130
# Leave time for one meter read, a checkpoint request, Drive flush and named stop retries.
GRACE = 60
RESERVE = POLL + CONTROL * 2 + GRACE + 3 * (3 * CONTROL + 3)
IDLE = "[colab] No active sessions found on server."
NOTICE = re.compile(
    r"^\[colab\] (?:"
    r"A new version\b.*"
    r"|Notice:.*"
    r"|Pruned \d+ stale local session\(s\)\.?"
    r"|You can run 'colab update --install' to upgrade in place\."
    r"|Run '[^']+' to update\."
    r'|To silence this check, set "enable_update_check": false in ~/\.config/colab-cli/settings\.json'
    r")$"
)
ENV = {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "60"}
CANCEL = threading.Event()


def pause(seconds):
    CANCEL.wait(seconds)


def interrupted():
    if CANCEL.is_set():
        raise RuntimeError("Interrupted. Check the saved progress before you resume.")


@contextmanager
def exclusive():
    # Two local catchers must not pass the empty-account check together.
    folder = Path.home() / ".cache" / "nano-colab"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another local catcher is active.") from exc
        CANCEL.clear()
        old = {
            s: signal.signal(s, lambda *_: CANCEL.set())
            for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }
        try:
            yield
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


def control(*args, timeout=CONTROL, check=True):
    # Do not echo CLI diagnostics. Some errors contain authenticated proxy URLs.
    result = subprocess.run(
        ["colab", *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=timeout,
        env={**os.environ, **ENV},
        start_new_session=True,
    )
    if result.returncode and check:
        raise RuntimeError(f"colab {args[0]} failed. Check Colab access and session state.")
    return result


def clean_lines(output):
    return [line for raw in output.splitlines() if (line := raw.strip()) and not NOTICE.fullmatch(line)]


def usage():
    match = re.fullmatch(
        r"Current balance: (\d+\.\d+) compute units\nUsage rate: (\d+\.\d+)/hr\nActive assignments: (\d+)",
        "\n".join(clean_lines(control("usage").stdout)),
    )
    if not match:
        raise RuntimeError("Cannot verify the Colab balance and rate.")
    return float(match[1]), float(match[2]), int(match[3])


def idle():
    return clean_lines(control("sessions").stdout) == [IDLE]


def stop(name, uncertain=False):
    confirmations = 0
    for attempt in range(3):
        if attempt:
            time.sleep(2)
        try:
            # Even an interrupted assignment can have created the named session.
            control("stop", "--session", name, check=False)
            if idle() and usage()[1:] == (0, 0):
                # A timed-out assignment can appear after the first poll. Do
                # not assume an unrecognized endpoint belongs to this client.
                confirmations += 1
                if confirmations >= (2 if uncertain else 1):
                    print("Verified: Active assignments: 0", flush=True)
                    return
            else:
                confirmations = 0
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            confirmations = 0
            print("Cannot confirm shutdown. Retrying named stop.", file=sys.stderr)
    raise RuntimeError(f"Cannot verify stop for {name}. Check colab sessions and colab usage immediately.")


class Meter:
    def __init__(self, balance, units, deadline, start):
        self.balance = balance
        self.units = min(units, balance)
        self.deadline = deadline
        self.start = start
        self.peak_rate = 0.0

    def remaining(self, balance, hourly, now):
        # Both CLI figures have two decimals. Never extend the deadline for a
        # delayed debit, account top-up or a lower rate on a later reading.
        self.peak_rate = max(self.peak_rate, hourly + 0.01)
        spent = max(self.balance - balance, (now - self.start) * self.peak_rate / 3600)
        seconds = (min(balance, self.units - spent) - 0.02) * 3600 / self.peak_rate
        self.deadline = min(self.deadline, now + seconds)
        return self.deadline - now


class Session:
    def __init__(self, name, meter):
        self.name = name
        self.meter = meter
        self.next_check = -math.inf
        self.metered = False

    def check(self):
        interrupted()
        if time.monotonic() >= self.next_check:
            attempts = 1 if self.metered else 3
            for attempt in range(attempts):
                balance, hourly, count = usage()
                if count == 1 and hourly > 0:
                    self.metered = True
                    break
                if count > 1 or attempt + 1 >= attempts:
                    raise RuntimeError("Expected one assignment and a positive billing rate.")
                if self.meter.deadline - time.monotonic() <= RESERVE + 2 + CONTROL:
                    raise RuntimeError("Budget or time limit near. Stopping the session.")
                pause(2)
                interrupted()
            now = time.monotonic()
            self.meter.remaining(balance, hourly, now)
            self.next_check = now + POLL
        interrupted()
        if self.meter.deadline - time.monotonic() <= RESERVE:
            raise RuntimeError("Budget or time limit near. Stopping the session.")

    def checkpoint(self, process):
        try:
            control("upload", "--session", self.name, str(HERE / "nano_job.py"), "nano.stop")
            process.communicate(timeout=GRACE)
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            print("Checkpoint unconfirmed. Resume from the last complete save.", file=sys.stderr)

    def run(self, cmd, *args, code=None):
        self.check()
        interactive = cmd == "drivemount" and sys.stdin.isatty()
        io = (
            {}
            if interactive
            else {"stdin": subprocess.PIPE, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        )
        with subprocess.Popen(
            ["colab", cmd, "--session", self.name, *args],
            text=True,
            **io,
            start_new_session=True,
            env={**os.environ, **ENV},
        ) as process:
            try:
                while True:
                    try:
                        process.communicate(code, timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        code = None
                        self.check()
                self.check()
                if process.returncode:
                    raise RuntimeError(f"colab {cmd} failed. Check the stage and Drive permissions.")
            finally:
                if process.poll() is None:
                    if cmd == "exec":
                        self.checkpoint(process)
                    if process.poll() is None:
                        process.kill()
                        process.wait()

    def execute(self, phase, tokens):
        print(f"Running {phase}: {tokens} tokens", flush=True)
        # The contents API is relative to the notebook server root. The CLI
        # changes the kernel directory to /content before each execution.
        code = f"""import subprocess, sys
from pathlib import Path
job = next(d / 'nano_job.py' for d in (Path('/content'), Path('/'), Path.home()) if (d / 'nano_job.py').is_file())
run_job = [sys.executable, str(job), {phase!r}, '{tokens}']
try:
    subprocess.run(run_job, check=True)
finally:
    if {phase == "full"}:
        from google.colab import drive
        drive.flush_and_unmount()
"""
        # Child process output need not reach the notebook output channel.
        # Use the external wall and usage checks instead of a silence timeout.
        self.run("exec", "--timeout", "0", code=code)

    def download(self, phase, tokens, folder):
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as scratch:
            staging = Path(scratch)
            digest = self.receive(phase, tokens, staging)
            for name in (OVERLAY, OVERLAY + ".sha256", "metrics.json"):
                (staging / name).replace(folder / name)
        print(f"Verified {folder / OVERLAY}: {digest}", flush=True)

    def receive(self, phase, tokens, folder):
        metrics = folder / "metrics.json"
        self.run("download", "metrics.json", str(metrics))
        data = json.loads(metrics.read_text())
        if not (data["tokens"] >= tokens and 0 < data["delta_l2"] < math.inf and data["tensors"] == 18):
            raise RuntimeError("Incomplete run or invalid overlay metrics.")
        if phase == "pilot" and not 0 <= data["loss_after"] < data["loss_before"] < math.inf:
            raise RuntimeError("Pilot loss did not decrease on the same trace.")
        if not 1 <= data["chunks"] <= 32:
            raise RuntimeError("Invalid overlay chunk count.")
        sha = folder / (OVERLAY + ".sha256")
        self.run("download", OVERLAY + ".sha256", str(sha))
        partial = folder / OVERLAY
        with partial.open("wb") as out:
            for i in range(data["chunks"]):
                chunk = folder / "chunk.part"
                self.run("download", f"overlay-{i}.bin", str(chunk))
                out.write(chunk.read_bytes())
        with partial.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != data["sha256"] or sha.read_text().split() != [digest, OVERLAY]:
            raise RuntimeError("The downloaded overlay failed the SHA-256 check.")
        return digest

    def pipeline(self, args):
        for name in SCRIPTS:
            self.run("upload", str(HERE / name), name)
        self.execute("pilot", PILOT)
        self.download("pilot", PILOT, args.output / "pilot")
        if args.mode == "full":
            self.run("drivemount")
            self.execute("full", args.tokens)
            self.download("full", args.tokens, args.output / "full")


def attempt(args, gpu, deadline):
    interrupted()
    if deadline - time.monotonic() <= ASSIGN + RESERVE + 2 * CONTROL:
        raise RuntimeError("Insufficient wall time to check and start another assignment.")
    balance, hourly, count = usage()
    if not idle() or count or hourly:
        raise RuntimeError("Use an idle Colab account. Check colab sessions and colab usage.")
    start = time.monotonic()
    # Before the first active meter reading, reserve a conservative 60 CU/h.
    if min(deadline - start, (min(balance, args.max_units) - 0.02) * 60) <= ASSIGN + RESERVE:
        raise RuntimeError("Insufficient budget or time for safe assignment and shutdown.")
    interrupted()
    name = "nano-" + uuid.uuid4().hex[:16]
    options = ["--gpu", gpu.partition(":")[0]]
    if gpu.endswith(":high-mem"):
        options.append("--high-mem")
    print(f"Requesting {gpu} as {name}", flush=True)
    uncertain = True
    try:
        result = control("new", "--session", name, *options, timeout=ASSIGN, check=False)
        capacity = "HTTP 503" in result.stderr + result.stdout
        uncertain = bool(result.returncode and not capacity)
        interrupted()
        if result.returncode:
            if capacity:
                return False
            raise RuntimeError("Assignment failed. Check the CLI and account entitlement.")
        session = Session(name, Meter(balance, args.max_units, deadline, start))
        session.pipeline(args)
        return True
    finally:
        stop(name, uncertain)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", choices=GPUS, nargs="+", default=GPUS, help="Priority order")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument(
        "--tokens", type=positive, default=5_000_000, help="Full run target including saved traces"
    )
    parser.add_argument(
        "--interval-s", type=positive, default=300, help="Seconds between rounds, plus or minus 10 percent"
    )
    parser.add_argument(
        "--max-wall-s", type=positive, default=21600, help="Total seconds, including capacity waits"
    )
    parser.add_argument("--max-units", type=rate, help="Enable live allocation with this compute unit limit")
    parser.add_argument("--output", type=Path, default=Path("nano-results"))
    args = parser.parse_args(argv)
    if args.interval_s < 60 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Use at least 60 seconds between rounds and list each GPU once.")
    if args.max_units is None:
        print(
            f"Dry run: {', '.join(args.gpus)}; {args.mode}; {args.max_wall_s} s. Supply --max-units to allocate."
        )
        return
    if not all((HERE / name).is_file() for name in SCRIPTS):
        raise RuntimeError("Use the complete tools/colab folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive():
        deadline = time.monotonic() + args.max_wall_s
        version = re.fullmatch(
            r"Version: (\d+)\.(\d+)\.(\d+)", "\n".join(clean_lines(control("version").stdout))
        )
        if not version or tuple(map(int, version.groups())) < (0, 8, 1):
            raise RuntimeError("Install google-colab-cli 0.8.1 or later.")
        while True:
            for gpu in args.gpus:
                if attempt(args, gpu, deadline):
                    return
            interrupted()
            left = deadline - time.monotonic()
            min_window = ASSIGN + RESERVE + 2 * CONTROL
            delay = args.interval_s * random.uniform(0.9, 1.1)
            if left - delay <= min_window:
                raise RuntimeError("Insufficient wall time to check and start another assignment.")
            pause(delay)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
        sys.exit(str(exc))
