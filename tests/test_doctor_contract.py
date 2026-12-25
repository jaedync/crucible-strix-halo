"""The contract of crucible_cli.doctor: its names, its patch points and the exact results of whole doctor runs.

The golden file holds the results of fake machines that reach each check group: order, status, detail, fix and blocks.
After an intended change of a check, write the file again and read the diff:
    UPDATE_DOCTOR_GOLDEN=1 python3 -m pytest -q tests/test_doctor_contract.py
No GPU, no network, no sudo, no real /proc or /sys.
"""
import hashlib
import inspect
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from crucible_cli_fakes import FakeRunner, add_engine, make_repo, make_snapshot, hub_of, wire
from crucible_cli import cli, doctor, host as hostmod, settings as settings_mod

GOLDEN = Path(__file__).parent / "data/doctor_contract.json"
GIB = 1024 ** 3
MIB = 1024 ** 2
REL = {"format": 2, "tag": "v0.34.0", "commit": "a" * 40, "arch": "gfx1151", "rocm_series": "10.2",
       "asset": "crucible-v0.34.0-linux-x86_64-gfx1151.tar.gz"}
DISTROS = {
    "arch": 'ID=arch\nNAME="Arch Linux"\n',
    "fedora": 'ID=fedora\nNAME="Fedora Linux"\nVERSION_ID=43\n',
    "ubuntu": 'ID=ubuntu\nNAME="Ubuntu"\nVERSION_ID="26.04"\n',
}


def put(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class SmartRunner(FakeRunner):
    """A FakeRunner with a fixed reply of one SMART tool."""

    def __init__(self, tool, data):
        super().__init__()
        self.tool, self.data = tool, data

    def run(self, argv, **kw):
        if Path(str(argv[0])).name == self.tool:
            return hostmod.Result(0, json.dumps(self.data))
        return super().run(argv, **kw)


class Machine:
    """One scenario: a fake repo and host under T, the settings words and the run_checks words."""

    def __init__(self, t, **machine):
        self.t = t
        self.repo = make_repo(t)
        self.host = wire(t, **machine)
        os.chmod(self.host.home, 0o700)
        self.settings = {"model": "flash-next"}
        self.checks = {}
        self.release = None

    def distro(self, name, ostree=False):
        put(self.host.etc / "os-release", DISTROS[name])
        if ostree:
            put(self.host.run_dir / "ostree-booted", "")

    def config_saved(self):
        put(self.repo / ".crucible/config.json", "{}")

    def run(self):
        s = settings_mod.build(self.repo, self.host, **self.settings)
        # The disk-speed line shows a local date: UTC gives the same date in each time zone.
        with mock.patch.object(doctor, "release_engine", lambda repo: self.release), \
                mock.patch.object(time, "localtime", time.gmtime):
            checks = doctor.run_checks(self.host, s, **self.checks)
            fails = doctor.start_failures(self.host, s)
            record = self.t / "check.json"
            code = doctor.for_start(self.host, s, check_file=record)
        return {"checks": [r.as_dict() for r in checks], "start_failures": [r.as_dict() for r in fails],
                "for_start": {"code": code, "record": json.loads(record.read_text()), "out": self.host.lines[:]},
                "text": doctor.format_text(checks)}


def healthy(t):
    m = Machine(t)
    make_snapshot(hub_of(m.host.env), "flash-next")
    (m.host.home / ".cache").chmod(0o700)   # a umask of 0000 must not change the verdict of the state folder
    add_engine(m.repo, "flashnext")
    put(m.repo / ".venv/bin/python", "#!/bin/sh\n")
    put(m.host.proc / "sys/vm/max_map_count", "1048576\n")
    m.host.fs_usage = lambda p: {"total": 60 * GIB, "used": GIB, "avail": 59 * GIB}
    put(m.host.proc / "mounts", "/dev/nvme0n1p2 / ext4 rw 0 0\n")
    put(m.host.sysfs / "firmware/acpi/platform_profile", "performance\n")
    m.checks = {"measure": True}
    m.host.nvme_read_measure = lambda dirs: {"read_mbps": 6400, "bytes": 128 * MIB, "path": "a.safetensors", "direct": True}
    return m


def paged_model_with_release(t):
    m = Machine(t, tools=("sudo",), hipcc=False)
    m.settings = {"model": "qwen4", "api_key": True, "state_dir": str(m.host.home / "states")}
    m.release = REL
    return m


def no_model(t):
    m = Machine(t, rocminfo=False, kfd_gfx=110501)
    m.settings = {"model": "none"}
    return m


def bare_linux(t):
    m = Machine(t, rocm=False, hipcc=False, tools=(), py=(3, 11, 2), mem_total_kb=60_000_000, gtt=30_000_000_000,
                gtt_used=20_000_000_000, busy_ports=(8790,), deny=("dev/kfd",), groups=("wheel",), free=1_000_000_000,
                env={"TMPDIR": str(t / "gone"), "TEMP": "1.0"})
    m.config_saved()
    put(m.host.proc / "sys/vm/max_map_count", "65530\n")
    return m


def other_system(t):
    m = Machine(t, platform="darwin", kfd_gfx=100300, rocminfo=False)
    (m.host.proc / "meminfo").unlink()
    (m.host.dev / "kfd").unlink()
    return m


def distro_fixes(name, ostree=False):
    def make(t):
        m = Machine(t, version="6.4.1", tools=(), py=(3, 10, 0), gtt=60_000_000_000, deny=("dev/dri/renderD128",),
                    groups=("video",))
        m.distro(name, ostree)
        put(m.host.proc / "meminfo", "MemTotal: 130000000 kB\nMemAvailable: 20000000 kB\nCmaFree: 12000000 kB\n")
        put(m.host.proc / "sys/vm/max_map_count", "65530\n")
        return m
    return make


def host_traps(t):
    m = Machine(t, cgroup="0::/docker/abc\n")
    models = t / "pool/models"
    models.mkdir(parents=True)
    m.settings = {"model": "flash-next", "models_dir": str(models)}
    put(m.host.proc / "spl/kstat/zfs/arcstats", f"name type data\nc_max 4 {32 * GIB}\nsize 4 {18 * GIB}\n")
    put(m.host.proc / "mounts", f"/dev/sda1 / ext4 rw 0 0\ntank/m {(t / 'pool').resolve()} zfs rw 0 0\ntmpfs /tmp tmpfs rw 0 0\n")
    usage = {"/tmp": {"total": 20 * GIB, "used": 6 * GIB, "avail": 14 * GIB}}
    m.host.fs_usage = lambda p: usage.get(str(p), {"total": 64 * MIB, "used": 0, "avail": 64 * MIB})
    put(m.host.sysfs / "class/drm/card0/device/mem_info_vram_total", f"{32 * GIB}\n")
    put(m.host.sysfs / "class/drm/card0/device/mem_info_gtt_total", f"{47 * GIB}\n")
    put(m.host.sysfs / "firmware/acpi/platform_profile", "balanced\n")
    return m


def nvme_faults(tool, data):
    def make(t):
        m = Machine(t, runner=SmartRunner(tool, data), tools=("make", "cmake", "g++", "git", tool))
        put(m.host.proc / "mounts", "/dev/mapper/root / btrfs rw 0 0\n")
        block = m.host.sysfs / "class/block/dm-0"
        put(block / "dm/name", "root\n")
        (block / "slaves/nvme0n1p2").mkdir(parents=True)
        put(m.host.dev / "nvme0", "")
        nvme = m.host.sysfs / "class/nvme/nvme0"
        put(nvme / "model", "Test NVMe 4TB\n")
        put(nvme / "hwmon0/temp1_input", "72500\n")
        m.host.nvme_read_measure = lambda dirs: {"read_mbps": 320, "bytes": 128 * MIB, "path": "a.safetensors"}
        m.host.disk_measure = lambda p, n: {"write_mbps": 200, "read_mbps": 450, "bytes": n}
        m.checks = {"measure": True, "nvme_read_check": True}
        return m
    return make


def server_runs(t):
    m = Machine(t, gtt_used=90_000_000_000, busy_ports=(8790,), version="10.9.0")
    m.host.runner.live.add(4242)
    put(m.repo / ".crucible/server.pid", "4242\n")
    put(m.host.proc / "meminfo", "MemTotal: 130000000 kB\nMemAvailable: 4000000 kB\n")
    m.checks = {"measure": True}
    return m


def saved_modes_missing(t):
    m = Machine(t, free=20_000_000_000)
    m.config_saved()
    (m.host.home / "states").mkdir(mode=0o700)
    put(m.host.home / "states/notes.txt", "x")
    m.settings = {"model": "flash-next", "ngram16": True, "abliterated": True, "api_key": True,
                  "state_dir": str(m.host.home / "states")}
    return m


def trunk_and_open_key(t):
    m = Machine(t)
    m.config_saved()
    key = m.host.home / ".config/crucible/api-key"
    put(key, "crucible-" + "A" * 43 + "\n")
    key.chmod(0o644)
    m.settings = {"model": "nemochonk", "nemo_trunk": "full-k54", "api_key": True, "no_state_dir": True}
    return m


def engram_disk(t):
    m = Machine(t)
    m.settings = {"model": "deepseek", "no_state_dir": True}
    m.host.disk_measure = lambda p, n: {"write_mbps": 200, "read_mbps": 450, "bytes": n}
    m.checks = {"measure": True}
    return m


def damaged_release(t):
    m = Machine(t)
    put(m.repo / "build/engine/release.json", "{not json")
    m.settings = {"model": "qwen4"}
    return m


SCENARIOS = {
    "healthy": healthy,
    "paged_model_with_release": paged_model_with_release,
    "no_model": no_model,
    "bare_linux": bare_linux,
    "other_system": other_system,
    "arch": distro_fixes("arch"),
    "fedora": distro_fixes("fedora"),
    "ubuntu": distro_fixes("ubuntu"),
    "fedora_ostree": distro_fixes("fedora", ostree=True),
    "host_traps": host_traps,
    "nvme_cli": nvme_faults("nvme", {"temperature": 318, "percent_used": 93, "media_errors": 3, "warning_temp_time": 14,
                                     "critical_comp_time": 2, "critical_warning": 1}),
    "smartctl": nvme_faults("smartctl", {"smart_status": {"passed": False}, "nvme_smart_health_information_log": {
        "temperature": 41, "temperature_sensors": [41, 55], "percentage_used": 5, "media_errors": 0}}),
    "server_runs": server_runs,
    "saved_modes_missing": saved_modes_missing,
    "trunk_and_open_key": trunk_and_open_key,
    "engram_disk": engram_disk,
    "damaged_release": damaged_release,
}


def short(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def run_scenario(make, fixes):
    """The result of one scenario with <T> for the temporary folder and <HOME> for the home folder in it. FIXES collects
    each fix text once."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp).resolve()
        os.chmod(t, 0o700)
        text = json.dumps(make(t).run())
        result = json.loads(text.replace(f"{t}/home", "<HOME>").replace(str(t), "<T>"))

    def fold(row):
        """One line for each row, so that a diff of the golden file is easy to read."""
        fix = row.pop("fix")
        if fix:
            fixes[short(fix)] = fix
        return json.dumps({**row, "fix": short(fix) if fix else ""})
    for rows in (result["checks"], result["start_failures"], result["for_start"]["record"]["failed"]):
        rows[:] = map(fold, rows)
    # The rendered texts repeat the rows above, so their digest is enough.
    result["for_start"]["out"] = short("\n".join(result["for_start"]["out"]))
    result["text"] = short(result["text"])
    return result


def describe(name):
    value = getattr(doctor, name)
    if inspect.isclass(value):
        return "class" + str(inspect.signature(value))
    if inspect.isfunction(value):
        return "def" + str(inspect.signature(value))
    text = repr(sorted(value) if isinstance(value, frozenset) else value)
    return text if len(text) <= 120 else "sha256:" + short(text)


class DoctorContractTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN.read_text())
        if os.environ.get("UPDATE_DOCTOR_GOLDEN"):
            gone = [name for name in cls.golden["api"] if not hasattr(doctor, name)]
            if gone:
                raise AssertionError(f"doctor lost {', '.join(gone)}: put them back, or remove them from {GOLDEN.name} by hand")
            fixes = {}
            scenarios = {name: run_scenario(make, fixes) for name, make in SCENARIOS.items()}
            api = {name: describe(name) for name in cls.golden["api"]}
            cls.golden = {"api": api, "fixes": dict(sorted(fixes.items())), "scenarios": scenarios}
            GOLDEN.write_text(json.dumps(cls.golden, indent=1) + "\n")

    def test_each_name_keeps_its_signature_or_value(self):
        for name, want in self.golden["api"].items():
            with self.subTest(name=name):
                self.assertTrue(hasattr(doctor, name), f"doctor.{name} is gone")
                self.assertEqual(describe(name), want)

    def test_each_scenario_gives_the_same_results(self):
        self.assertEqual(set(SCENARIOS), set(self.golden["scenarios"]))
        fixes = {}
        for name, make in SCENARIOS.items():
            with self.subTest(scenario=name):
                self.assertEqual(run_scenario(make, fixes), self.golden["scenarios"][name])
        self.assertEqual(fixes, self.golden["fixes"])

    def test_the_scenarios_reach_each_check(self):
        rows = [json.loads(r) for s in self.golden["scenarios"].values() for r in s["checks"]]
        reached = {}
        for r in rows:
            reached.setdefault(r["id"], set()).add(r["status"])
        flat = {i for i, statuses in reached.items() if statuses <= {"skip"}}
        self.assertEqual(flat, set(), "checks that no scenario reaches past a skip")


class DoctorPatchPointTest(unittest.TestCase):
    """The tests and the service wrapper replace these names on the module: each caller must see the replacement."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name)
        self.repo = make_repo(self.t)
        self.host = wire(self.t)
        self.s = settings_mod.build(self.repo, self.host, model="none")
        self.row = doctor.CheckResult("port", "Port", "fail", "busy", "Stop it.", ("start",))

    def test_release_engine(self):
        self.assertFalse(doctor.engine_ready(self.s))
        with mock.patch.object(doctor, "release_engine", return_value=REL):
            self.assertTrue(doctor.engine_ready(self.s))
            self.assertIn(REL["tag"], doctor.engine_results(self.s)[0].detail)
            rows = {r.id: r for r in doctor.run_checks(self.host, self.s)}
        self.assertIn(REL["tag"], rows["engine"].detail)

    def test_run_checks(self):
        with mock.patch.object(doctor, "run_checks", return_value=[self.row]):
            self.assertIn(self.row, doctor.start_failures(self.host, self.s))
            self.assertEqual(doctor.main(self.host, self.s), 1)
            self.assertEqual(cli.main(["doctor"], host=self.host, repo=self.repo), 1)
        self.assertIn("Port: busy", "\n".join(self.host.lines))

    def test_start_failures_and_the_wait_limits(self):
        now, naps = [0.0], []
        self.host.clock = lambda: now[0]

        def sleep(seconds):
            naps.append(seconds)
            now[0] += seconds
        self.host.sleep = sleep
        with mock.patch.multiple(doctor, start_failures=lambda host, s: [self.row], START_WAIT_SECONDS=6.0,
                                 START_WAIT_INTERVAL=2.0):
            code = doctor.for_start(self.host, self.s, quiet=True, check_file=self.t / "check.json")
        self.assertEqual((code, naps), (doctor.EX_TEMPFAIL, [2.0, 2.0, 2.0]))


    def test_nemochonk_defaults_to_full_k54_trunk_in_doctor(self):
        s = settings_mod.build(self.repo, self.host, model="nemochonk")
        self.assertEqual(s.nemo_trunk, "full-k54")
        self.assertTrue(s.full_trunk)
        rows = {r.id: r for r in doctor.run_checks(self.host, s)}
        self.assertEqual(rows["nemo-trunk"].status, "skip")
        put(self.repo / ".crucible/config.json", "{}")
        rows = {r.id: r for r in doctor.run_checks(self.host, s)}
        self.assertEqual(rows["nemo-trunk"].status, "fail")
        self.assertIn("--nemo-trunk stock", rows["nemo-trunk"].fix)


if __name__ == "__main__":
    unittest.main()
