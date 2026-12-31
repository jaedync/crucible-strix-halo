"""Own one fresh loopback server at a time. Keep it inside the caller's process group."""
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from tools.qualification.wire import Client, WIRE_ERRORS, require, wait_for
from tools.release_perf_canary import MODELS, sanitize_text

TEXT_ONLY = {"inkling2"}
NO_DISK_STATE = {"inkling2", "muse_glimmer"}
NO_THINKING_CLOSE_IDS = {"inkling2", "muse_glimmer"}
ARCH = {"qwen4": "qwen4_moe", "flashnext": "qwen4_exp", "glm5next": "glm5_next",
        "deepseekv41": "deepseek_v41", "inkling2": "inkling2_loop"}
CACHE = "cache_restart"
EXACT = "concurrency_exact"
CLIFF = "length_cliffs"
VISION = "vision_fuzz"
SOAK = "warm_cancel_soak"
GUARD = "guards_protocol"
SYNTH = "synthetic_plugins"
PERF = "detailed_perf"
KLD_GT = "kld_reference"
DEFAULT_BATTERIES = (CACHE, EXACT, CLIFF, VISION, SOAK, GUARD, SYNTH, PERF)
BATTERIES = (*DEFAULT_BATTERIES, KLD_GT)


def sidecars(pack):
    hashes = {}
    for key in ("drafter", "trunk"):
        if key not in pack:
            continue
        root = pack[key]
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".safetensors", ".json", ".bin"))
        require(any(p.suffix != ".json" for p in files), f"Missing {key} weights")
        digest = hashlib.sha256()
        for path in files:
            digest.update(os.fsencode(path.relative_to(root)) + b"\0")
            with path.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
        hashes[key] = digest.hexdigest()
    return hashes


def environment(folder, **flags):
    # A model override from the caller could change the weights behind a baseline.
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRUCIBLE_")}
    return dict(env, TMPDIR=str(folder), XDG_CACHE_HOME=str(folder), CRUCIBLE_NO_UPDATE_CHECK="1", **flags)


def spec_limit(family, drafter):
    if family == "muse_glimmer":
        return 15 if drafter else 0
    if family == "nemochonk":
        return 15 if drafter else 5
    return 7


def stop(proc):
    if proc.poll() is not None:
        raise ValueError(f"Server exited early with status {proc.returncode}")
    proc.terminate()
    try:
        status = proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise TimeoutError("The server did not stop after SIGTERM")
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise
    require(status == 0, f"Server stop returned {status}")


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Run:
    def __init__(self, args, family, pack, folder, row, save):
        self.args, self.family, self.pack, self.folder = args, family, pack, folder
        self.row, self.save = row, save
        self.model = MODELS[family]
        self.row["config"]["sidecars"] = sidecars(pack)
        self.spec = spec_limit(family, pack.get("drafter"))
        # Measure the default kernels outside full mode. The Nano trunk cannot run in exact mode.
        self.separate_exact = args.mode != "full" or bool(pack.get("trunk"))
        self.deep = 65536 if args.mode == "full" else 16384
        self.ctx = self.deep + 2048
        self.disk = family not in NO_DISK_STATE and CACHE in args.batteries
        self.state = folder / "state"
        self.state.mkdir(mode=0o700)
        self.metrics = row["metrics"]
        self.results = row["batteries"]
        self.solo, self.guard = {}, {}
        self.pid = self.client = None

    def selected(self, *keys):
        return [key for key in keys if key in self.results]

    def fail(self, key, reason):
        result = self.results[key]
        result["verdict"] = "FAIL"
        result["errors"].append(sanitize_text(reason))

    def note(self, key, message, *, skip=False):
        result = self.results[key]
        if skip and result["verdict"] != "FAIL":
            result["verdict"] = "N/A"
        result["notes"].append(message)

    @contextmanager
    def test(self, label, *keys):
        previous = self.row.get("active_check")
        self.row["active_check"] = label
        self.save()
        print(f"{self.family}: {label}", file=sys.stderr, flush=True)
        try:
            yield
        except (*WIRE_ERRORS, threading.BrokenBarrierError, subprocess.SubprocessError, ArithmeticError) as exc:
            for key in keys:
                self.fail(key, f"{label}: {exc}")
        else:
            for key in keys:
                result = self.results[key]
                result["checks"].append(label)
                if result["verdict"] == "PENDING":
                    result["verdict"] = "PASS"
        self.row["active_check"] = previous
        self.save()

    def command(self, name, streams, guard, port, disk, vision):
        args = self.args
        cmd = [args.bin_dir / "crucible", "serve", self.pack["checkpoint"], "--offline", "--no-update-check",
               "--host", "127.0.0.1", "--port", port, "--streams", streams, "--ctx", self.ctx,
               "--model-id", self.model, "--thinking-loop-guard", guard, "--conversation-cache-mib", 1024]
        if self.family != "hy4flash":
            cmd.extend(["--lookup", 0])
        if disk:
            budget = 0 if name == "solo" and args.mode == "full" else args.state_disk_gib * 2
            cmd.extend(["--state-dir", self.state, "--state-disk-gib", args.state_disk_gib,
                        "--state-disk-write-gib-per-day", budget, "--session-replay", 1])
        else:
            cmd.append("--no-state-dir")
        if vision:
            cmd.extend(["--vision", "--vision-max-images", args.max_images])
        else:
            cmd.append("--no-vision")
        if self.pack.get("trunk") and name != "exact":
            cmd.extend(["--trunk", self.pack["trunk"]])
        if self.pack.get("drafter"):
            cmd.extend(["--dflash", self.pack["drafter"]])
        if name == "tenant":
            adapter = self.folder / "tenant"
            shutil.copyfile(Path(__file__).with_name("tenant.py"), adapter)
            adapter.chmod(0o700)
            plugin = f"libcrucible_{self.family}.so"
            (self.folder / plugin).symlink_to(self.args.plugin_dir / plugin)
            cmd.extend(["--engine", adapter])
        return list(map(str, cmd))

    def ready(self, process, log):
        def probe():
            if process.poll() is not None:
                raise ValueError(f"Startup failed ({process.returncode}): {self.tail(log)}")
            try:
                health = self.client.json("/health")
            except (ConnectionError, TimeoutError):
                return None
            return health if health.get("status") == "ok" else None
        return wait_for(probe, self.args.startup_timeout, "Server startup timed out")

    @staticmethod
    def tail(path):
        with path.open("rb") as log:
            log.seek(max(0, path.stat().st_size - 1300))
            return sanitize_text(log.read().decode(errors="replace"))

    def identify(self, name, health, streams, exact, guard, vision):
        server = self.client.json("/v1/identity")
        flags = server["effective_runtime_flags"]
        require(flags["crucible_exact"] is exact, "The exact mode differs")
        require(flags["thinking_loop_guard"] is (guard == "on"), "The thinking guard differs")
        # A server with a paged KV pool has no fixed session count, so /health leaves the field out.
        sessions = health.get("sessions")
        paged = sessions is None and server["model"].get("kv_pool") is True
        require((paged or sessions == streams) and health["context"] >= self.ctx, "The fitted layout differs")
        require(server["model"]["id"] == self.model, "The model ID differs")
        require(server["model"].get("arch") == ARCH.get(self.family, self.family), "The architecture differs")
        require(not flags.get("lookup"), "Turn off prompt lookup")
        require(flags.get("dflash_enabled") is bool(self.pack.get("drafter")), "The active drafter differs")
        trunk = bool(self.pack.get("trunk")) and name != "exact"
        require(flags.get("crucible_nemo_trunk_enabled") is trunk, "The active trunk differs")
        self.structured = server["model"]["constraint_ready"]
        self.vision = self.client.json("/v1/models")["data"][0]["capabilities"]["vision"]
        require(not vision or self.vision, "The server did not enable vision")
        info = {k: server[k] for k in ("version", "commit", "model")}
        info["manifest"] = (server.get("weights") or {}).get("manifest_sha256")
        info["effective"] = {k: flags.get(k) for k in ("crucible_moe_top_k", "crucible_moe_alpha_norm",
                              "crucible_kv_cache_dtype", "crucible_ple_host", "mtp_window", "dflash_tree", "lookup")}
        self.row["servers"].append(dict(info, phase=name, streams=streams, exact=exact, vision=self.vision,
                                        guard=guard, context=health["context"], draft=flags["dflash_enabled"], trunk=trunk))

    @contextmanager
    def server(self, name, streams=1, *, exact=None, guard="off", disk=False, vision=False, plugin=None):
        if exact is None:
            exact = not self.separate_exact
        port = port_number()
        cmd = self.command(name, streams, guard, port, disk, vision)
        env = environment(self.folder, CRUCIBLE_EXACT=str(int(exact)), CRUCIBLE_PLUGIN_DIR=str(self.args.plugin_dir))
        if plugin:
            cmd.extend(["--engine", str(plugin)])
        if self.family == "flashnext":
            env["CRUCIBLE_PLE_HOST"] = "1"
        self.log = self.folder / f"{name}.log"
        with self.log.open("wb") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)
            self.pid, self.client = proc.pid, Client(port, self.model, self.args.timeout)
            try:
                health = self.ready(proc, self.log)
                self.identify(name, health, streams, exact, guard, vision)
                yield self.client
            finally:
                primary = sys.exception()
                if proc.poll() is None:
                    try:
                        stop(proc)
                    except (ValueError, OSError, subprocess.SubprocessError) as cleanup:
                        # Lease preemption must not become a recoverable battery failure.
                        if primary is None:
                            raise
                        primary.add_note(sanitize_text(f"Server cleanup: {cleanup}"))
                elif primary is None:
                    raise ValueError(f"Server stopped: {self.tail(self.log)}")

    def disk_bytes(self):
        used = sum(p.stat().st_size for p in self.state.rglob("*") if p.is_file())
        self.metrics["disk.peak_observed_bytes"] = max(used, self.metrics.get("disk.peak_observed_bytes", 0))
        require(used <= self.args.state_disk_gib << 30, f"Disk budget exceeded: {used} bytes")
        return used
