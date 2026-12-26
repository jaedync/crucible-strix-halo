"""Fakes for the tests of ./crucible setup and doctor: a fake machine (/proc, /sys, ROCm), a fake runner,
a fake HTTP client and a fake prompt. No GPU, no network, no real disk beyond a temporary folder."""
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from crucible_cli import host as hostmod  # noqa: E402

GTT_OK = 133_000_000_000


def hub_of(env):
    """The Hugging Face cache folder that crucible pull uses with this environment."""
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"])
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]) / "hub"
    return Path(env["HOME"]) / ".cache/huggingface/hub"


def make_snapshot(hub, alias, partial=False):
    """The folder that crucible pull ALIAS makes in HUB, with small files."""
    from crucible_cli import packs
    entry = packs.CATALOG_BY_ALIAS[alias]
    root = Path(hub) / ("models--" + entry.repo.replace("/", "--"))
    commit = entry.revision if len(entry.revision) == 40 else "c" * 40
    snap = root / "snapshots" / commit
    snap.mkdir(parents=True, exist_ok=True)
    if commit != entry.revision:
        ref = root / "refs" / entry.revision
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(commit)
    if entry.family == "nemochonk":
        shards = [f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
        for name in ("params.json", "tekken.json", *shards[:1 if partial else 4]):
            (snap / name).write_text("{}")
        (snap / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {n: n for n in shards}}))
        return snap
    for name in ("config.json", "tokenizer.json"):
        (snap / name).write_text("{}")
    if entry.family == "hy4flash":
        (snap / "config.json").write_bytes((ROOT / "tests/hy4flash/config.json").read_bytes())
    if entry.family in ("flashnext", "hy4flash"):
        (snap / "ngram_embedding.safetensors").write_text("x")
    if not partial:
        (snap / "model-00001-of-00001.safetensors").write_text("x")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
    return snap


def add_engine(repo, *families):
    """The server and the plugins of a release install (or of tools/build_release_plugins.sh)."""
    lib = Path(repo) / "build/lib"
    lib.mkdir(parents=True, exist_ok=True)
    (Path(repo) / "build/crucible").write_text("#!/bin/sh\n")
    for family in families:
        (lib / f"libcrucible_{family}.so").write_text("x")


class FakeProc:
    def __init__(self, pid):
        self.pid = pid
        self.dead = False

    def poll(self):
        return 1 if self.dead else None


class FakeRunner:
    """Records every command. Knows enough of venv, pip, hf, make, rocminfo and the server to run setup."""

    def __init__(self, fail=()):
        self.calls = []
        self.spawned = []
        self.execed = []
        self.exec_rc = 0
        self.terminated = []
        self.fail = set(fail)  # names: "download", "make", "pip", "venv"
        self.gfx = "gfx1151"
        self.make_output = ""
        self.live = set()
        self.server_dies = False
        self.pulls = []        # (alias, environment) of each crucible pull
        self.pull_partial = False  # the snapshot misses a weight file
        self.root_calls = []   # the commands that setup ran as root (without sudo), see run_root
        self.root_sources = []
        self.root_fail = set()  # names of root commands that fail, for example "grub-mkconfig"

    def run(self, argv, cwd=None, env=None, log=None, echo=False):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        name = Path(argv[0]).name
        if name == "rocminfo":
            return hostmod.Result(0, f"  Name:                    {self.gfx}\n")
        if len(argv) > 2 and argv[1:3] == ["-m", "venv"]:
            if "venv" in self.fail:
                return hostmod.Result(1, "ensurepip is not available")
            py = Path(argv[3]) / "bin" / "python"
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("#!/bin/sh\n")
            py.chmod(0o755)
            (py.parent / "hf").write_text("#!/bin/sh\n")
            return hostmod.Result(0, "")
        if len(argv) > 2 and argv[1:3] == ["-m", "pip"]:
            return hostmod.Result(1 if "pip" in self.fail else 0, "")
        if len(argv) > 1 and argv[1] == "-c":  # the import check in the venv
            return hostmod.Result(0 if (Path(argv[0]).exists() and "pip" not in self.fail) else 1, "")
        if name == "crucible" and argv[1:2] == ["pull"]:
            self.pulls.append((argv[2], dict(env or {})))
            if "download" in self.fail:
                self.fail.discard("download")  # one failure, then success (a stopped download)
                return hostmod.Result(1, "network error")
            snap = make_snapshot(hub_of(env or {}), argv[2], partial=self.pull_partial)
            return hostmod.Result(0, f"license: see the repository\npulling {argv[2]} ...\n{snap}\n")
        if name == "hf":
            if "download" in self.fail:
                self.fail.discard("download")  # one failure, then success (a stopped download)
                return hostmod.Result(1, "network error")
            ckpt = Path(argv[argv.index("--local-dir") + 1])
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "config.json").write_text("{}")
            (ckpt / "tokenizer.json").write_text("{}")
            (ckpt / "ngram_embedding.safetensors").write_text("x")
            (ckpt / "model-00001-of-00001.safetensors").write_text("x")
            (ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
            return hostmod.Result(0, "")
        if name == "make":
            if "make" in self.fail:
                return hostmod.Result(2, self.make_output or "error")
            if self.make_output and "SPLIT=0" not in argv:
                return hostmod.Result(2, self.make_output)
            (Path(cwd) / "build").mkdir(exist_ok=True)
            if "engine" in argv:
                exe = Path(cwd) / "build" / "engine" / "crucible"
                exe.parent.mkdir(parents=True, exist_ok=True)
                exe.write_text("#!/bin/sh\n")
                exe.chmod(0o755)
            if "crucible" in argv:
                srv = Path(cwd) / "build" / "crucible"
                srv.write_text("#!/bin/sh\n")
                srv.chmod(0o755)
            for arg in argv:
                if arg.startswith("build/lib/libcrucible_") and arg.endswith(".so"):
                    so = Path(cwd) / arg
                    so.parent.mkdir(parents=True, exist_ok=True)
                    so.write_text("x")
            return hostmod.Result(0, "")
        return hostmod.Result(0, "")

    def run_root(self, argv, sources=()):
        """A root command on fake files: cp -p and install copy a file, the others succeed. Nothing is a real sudo."""
        argv = [str(a) for a in argv]
        self.root_calls.append(argv)
        self.root_sources.append(tuple(str(x) for x in sources))
        name = argv[0]
        if name in self.root_fail:
            return hostmod.Result(1, f"{name}: failed")
        if name == "cp" and argv[1] == "-p":
            shutil.copy2(argv[2], argv[3])
        elif name == "install":
            shutil.copyfile(argv[3], argv[4])
            os.chmod(argv[4], int(argv[2], 8))
        return hostmod.Result(0, "")

    def spawn(self, argv, cwd=None, env=None, log=None):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        self.spawned.append({"argv": argv, "env": dict(env or {}), "cwd": str(cwd)})
        proc = FakeProc(40000 + len(self.spawned))
        proc.dead = self.server_dies
        if not self.server_dies:
            self.live.add(proc.pid)
        return proc

    def exec(self, argv, env=None):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        self.execed.append({"argv": argv, "env": dict(env or {})})
        return self.exec_rc

    def alive(self, pid):
        return pid in self.live

    def terminate(self, pid):
        self.terminated.append(pid)
        self.live.discard(pid)
        return True


class FakeHttp:
    def __init__(self, ready_after=0):
        self.gets = []
        self.posts = []
        self.key_files = []  # the key_file argument of each get and chat_stream call
        self.ready_after = ready_after

    def get(self, url, timeout=5, key_file=None):
        self.gets.append(url)
        self.key_files.append(key_file)
        if len(self.gets) > self.ready_after:
            return 200, '{"data":[{"id":"crucible"}]}'
        return 0, ""

    def chat_stream(self, url, body, timeout=600, key_file=None):
        self.posts.append((url, body))
        self.key_files.append(key_file)
        return {"ok": True, "first_token_s": 0.42, "total_s": 1.5, "text": "Hello!", "tokens": 3}


class FakePrompt:
    def __init__(self, answers=()):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, question, default=""):
        self.asked.append(question)
        if self.answers:
            return self.answers.pop(0)
        return default


class ModesNo(FakePrompt):
    """A FakePrompt that gives the default to the optional-mode questions of setup (the 16-bit n-gram table, the
    abliterated mode and the trunk of nemochonk). Setup asks them only while the config does not hold an answer, so a list answer would shift."""
    MODES = ("Build the 16-bit n-gram table now?", "Turn on the abliterated mode", "Trunk weights")

    def __call__(self, question, default=""):
        if question.startswith(self.MODES):
            self.asked.append(question)
            return default
        return super().__call__(question, default)


class NoPrompt:
    def __call__(self, question, default=""):
        raise AssertionError(f"prompted with --yes: {question}")


# /proc/self/cgroup of a command in a user shell (cgroup v2), and of the update timer's unit
SHELL_CGROUP = "0::/user.slice/user-1000.slice/app.slice/app-term-1234.scope\n"
TIMER_CGROUP = "0::/user.slice/user-1000.slice/app.slice/crucible-update.service\n"


def state_disk(host, disk="pci0000:00/0000:01:00.0/nvme/nvme0/nvme0n1", partition="nvme0n1p2", *,
               device=(259, 2), fs="ext4", rotational="0"):
    """Map each existing folder to a synthetic Linux device. Keep real errors for absent folders."""
    host.path_stat = lambda path: SimpleNamespace(st_mode=path.stat().st_mode, st_dev=os.makedev(*device))
    number = f"{device[0]}:{device[1]}"
    drive = host.sysfs / "devices" / disk
    volume = drive / partition
    volume.mkdir(parents=True, exist_ok=True)
    if partition:
        (volume / "partition").write_text("2\n")
    for link, target in ((host.sysfs / "dev/block" / number, volume), (host.sysfs / "block" / drive.name, drive)):
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(target)
    (drive / "queue").mkdir(exist_ok=True)
    (drive / "queue/rotational").write_text(rotational + "\n")
    (host.proc / "self/mountinfo").write_text(f"25 1 {number} / / rw - {fs} /dev/{volume.name} rw\n")


def make_machine(tmp, *, gtt=GTT_OK, gtt_used=2_000_000, vram_used=600_000_000, version="10.2.0", rocm=True,
                 hipcc=True, mem_total_kb=130_000_000, cmdline="root=/dev/nvme0n1p2 rw", py=(3, 14, 0),
                 free=2_000_000_000_000, busy_ports=(), deny=(), tools=("make", "cmake", "g++", "git", "sudo"),
                 groups=("video", "render"), platform="linux", libs=(), kfd_gfx=None, rocminfo=True, env=None,
                 cgroup=SHELL_CGROUP):
    """Build a healthy fake machine under tmp/machine. Arguments break one thing at a time.
    libs: file names to make in rocm/lib (for example "libamdhip64.so.7.16.26385"). kfd_gfx: a gfx_target_version number
    for the kfd topology (110501 is gfx1151). rocminfo=False: no rocminfo tool. env: more environment words.
    cgroup: the text of /proc/self/cgroup (default: a shell of a user session); None: the file cannot be read."""
    m = Path(tmp) / "machine"
    (m / "proc/self").mkdir(parents=True, exist_ok=True)
    if cgroup is None:
        (m / "proc/self/cgroup").unlink(missing_ok=True)
    else:
        (m / "proc/self/cgroup").write_text(cgroup)
    (m / "proc/meminfo").write_text(f"MemTotal:       {mem_total_kb} kB\nMemAvailable:   {mem_total_kb - 5_000_000} kB\n")
    (m / "proc/cmdline").write_text(cmdline + "\n")
    dev = m / "sys/class/drm/card0/device"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "mem_info_gtt_total").write_text(f"{gtt}\n")
    (dev / "mem_info_gtt_used").write_text(f"{gtt_used}\n")
    (dev / "mem_info_vram_total").write_text("536870912\n")
    (dev / "mem_info_vram_used").write_text(f"{vram_used}\n")
    (m / "dev/dri").mkdir(parents=True, exist_ok=True)
    (m / "dev/kfd").write_text("")
    (m / "dev/dri/renderD128").write_text("")
    r = m / "rocm"
    (r / ".info").mkdir(parents=True, exist_ok=True)
    (r / "bin").mkdir(parents=True, exist_ok=True)
    if rocm:
        (r / ".info/version").write_text(version + "\n")
        if rocminfo:
            (r / "bin/rocminfo").write_text("")
    (r / "lib").mkdir(parents=True, exist_ok=True)
    for name in libs:
        (r / "lib" / name).write_text("")
    if kfd_gfx is not None:
        node = m / "sys/class/kfd/kfd/topology/nodes/1"
        node.mkdir(parents=True, exist_ok=True)
        (node / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {kfd_gfx}\n")
    if hipcc:
        (r / "bin/hipcc").write_text("")
    for d in ("etc", "boot", "efi", "run"):
        (m / d).mkdir(exist_ok=True)
    home = Path(tmp) / "home"
    home.mkdir(exist_ok=True)
    bins = {t: f"/usr/bin/{t}" for t in tools}
    denied = {str(m / d) for d in deny}
    host = hostmod.Host(
        proc=m / "proc", sysfs=m / "sys", dev=m / "dev", rocm=r, etc=m / "etc", run_dir=m / "run", boot_dirs=(m / "boot", m / "efi"), home=home, env={"HOME": str(home), **(env or {})},
        py_version=py, platform=platform, which=lambda n: bins.get(n),
        disk_free=lambda p: free, port_free=lambda h, p: p not in busy_ports, port_in_use=lambda h, p: p in busy_ports,
        groups=lambda: list(groups), can_access=lambda p, mode: str(p) not in denied,
        disk_measure=lambda p, n: {"write_mbps": 3000, "read_mbps": 5000, "bytes": n},
        runner=None, http=None, prompt=NoPrompt(), clock=lambda: 1000.0, sleep=lambda s: None, out=lambda s: None,
        is_tty=False)
    state_disk(host)
    return host


def wire(tmp, runner=None, http=None, prompt=None, **machine):
    host = make_machine(tmp, **machine)
    host.runner = runner or FakeRunner()
    host.http = http or FakeHttp()
    if prompt is not None:
        host.prompt = prompt
    host.lines = []
    host.out = host.lines.append
    return host


def make_repo(tmp):
    """A fake checkout: the files that setup reads."""
    repo = Path(tmp) / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "requirements-cpu.txt").write_text("numpy\n")
    (repo / "VERSION").write_text("0.31.0\n")
    return repo


def flash_next(argv, repo, host):
    """The words of a setup command, with the Flash-Next pack of this machine when a --yes run names no model. The tests of
    the packs, the state folder, the service and the key use it: Flash-Next has every step and option of setup."""
    from crucible_cli import machine, settings
    argv = list(argv)
    if "--yes" in argv and not {"--pack", "--model"} & set(argv) and settings.saved_model(repo) is None:
        argv += ["--pack", machine.of_host(host).pack]
    return argv


def flash_build(repo, host, **kw):
    """settings.build with the Flash-Next pack of this machine when nothing names a model."""
    from crucible_cli import machine, settings
    if not {"pack", "model"} & set(kw) and settings.saved_model(repo) is None:
        kw["pack"] = machine.of_host(host).pack
    return settings.build(repo, host, **kw)


def shown(text, repo, host=None):
    """TEXT as ./crucible prints it for REPO: each ./crucible names the real launcher path (commands.output_text)."""
    from crucible_cli.commands import output_text
    return output_text(repo, text)
