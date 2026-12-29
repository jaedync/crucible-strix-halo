"""Mocked unit tests for read-only NVMe SMART health and read-rate checks in ./crucible doctor.

No GPU, no sudo, no disk writes outside TemporaryDirectory, and no real /proc, /sys, or /dev reads.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crucible_cli_fakes import FakeRunner, make_repo, wire
from crucible_cli import cli, doctor, files, settings as settings_mod


class NvmeSmartRunner(FakeRunner):
    """FakeRunner returning configurable JSON payloads for read-only nvme and smartctl probes."""

    def __init__(self, *, nvme_out=None, nvme_rc=0, smartctl_out=None, smartctl_rc=0):
        super().__init__()
        self.nvme_out = nvme_out
        self.nvme_rc = nvme_rc
        self.smartctl_out = smartctl_out
        self.smartctl_rc = smartctl_rc

    def run(self, argv, cwd=None, env=None, log=None, echo=False):
        argv = [str(a) for a in argv]
        name = Path(argv[0]).name
        if name == "nvme" and self.nvme_out is not None:
            self.calls.append(argv)
            from crucible_cli import host as hostmod
            return hostmod.Result(self.nvme_rc, self.nvme_out)
        if name == "smartctl" and self.smartctl_out is not None:
            self.calls.append(argv)
            from crucible_cli import host as hostmod
            return hostmod.Result(self.smartctl_rc, self.smartctl_out)
        return super().run(argv, cwd=cwd, env=env, log=log, echo=echo)


class DoctorNvmeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Path(self._tmp.name)
        os.chmod(self.t, 0o700)
        self.repo = make_repo(self.t)

    def tearDown(self):
        self._tmp.cleanup()

    def _add_sysfs_nvme(self, host, ctrl="nvme0", temps=(("Composite", 45850),), model="Test NVMe 4TB"):
        nvme = host.sysfs / "class/nvme" / ctrl
        hwmon = nvme / "hwmon0"
        hwmon.mkdir(parents=True, exist_ok=True)
        (nvme / "model").write_text(model + "\n")
        (hwmon / "name").write_text("nvme\n")
        for idx, (label, millic) in enumerate(temps, 1):
            (hwmon / f"temp{idx}_label").write_text(label + "\n")
            (hwmon / f"temp{idx}_input").write_text(f"{millic}\n")
        return nvme

    def _run(self, host, *, measure=False, nvme_read_check=False, **setting_kw):
        s = settings_mod.build(self.repo, host, **setting_kw)
        return {r.id: r for r in doctor.run_checks(host, s, measure=measure, nvme_read_check=nvme_read_check)}

    def test_hy4flash_doctor_measures_engram_and_reports_uma(self):
        host = wire(self.t)
        s = settings_mod.build(self.repo, host)
        pack = self.t / "hy41"
        pack.mkdir()
        s.model_path = str(pack)
        config = Path(__file__).parent / "hy4flash/config.json"
        (pack / "config.json").write_bytes(config.read_bytes())
        table = pack / "ngram_embedding.safetensors"
        table.write_bytes(b"A" * (4096 * 128))
        with mock.patch("crucible_cli.doctor_storage.measure_engram_reads", return_value=200000) as probe:
            skipped = {r.id: r for r in doctor.run_checks(host, s)}
            self.assertEqual(skipped["engram-reads"].status, "skip")
            probe.assert_not_called()
            checks = {r.id: r for r in doctor.run_checks(host, s, measure=True)}
            probe.assert_called_once_with([table])
        self.assertIn("Q=16", checks["engram-reads"].detail)
        self.assertIn("200,000 IOPS", checks["engram-reads"].detail)
        self.assertIn("0 B", checks["memory"].detail)
        self.assertIn("headroom", checks["memory"].detail)

    def test_hy4flash_screen_memory_boundary(self):
        host = wire(self.t)
        s = settings_mod.build(self.repo, host)
        pack = self.t / "hy41"
        pack.mkdir()
        s.model_path = str(pack)
        (pack / "config.json").write_bytes((Path(__file__).parent / "hy4flash/config.json").read_bytes())
        # PlanArena, 4.07 bpw, 32 screen rows. MemTotal can only represent whole KiB.
        for embedded, needed in [(False, 108_721_418_120), (True, 107_523_347_334)]:
            if embedded:
                (pack / "mtp.safetensors").touch()
            for total, status in [(needed // 1024, "warn"), ((needed + 1023) // 1024, "pass")]:
                with self.subTest(embedded=embedded, total=total):
                    (host.proc / "meminfo").write_text(f"MemTotal: {total} kB\n")
                    checks = {r.id: r for r in doctor.run_checks(host, s)}
                    self.assertEqual(checks["memory"].status, status)
                    self.assertIn(f"{needed / (1 << 30):.3f} GiB UMA", checks["memory"].detail)

    def test_hy4flash_cli_direct_pack_and_external_engram(self):
        host = wire(self.t)
        pack = self.t / "pack"
        folder = pack / "external_engram"
        folder.mkdir(parents=True)
        (pack / "config.json").write_bytes((Path(__file__).parent / "hy4flash/config.json").read_bytes())
        weights = {f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight": f"shard{i}.safetensors"
                   for i in (1, 11, 21, 31)}
        (pack / "external_engram.json").write_text(json.dumps({"weight_map": weights}))
        with mock.patch("crucible_cli.doctor_storage.measure_engram_reads", return_value=170000) as probe:
            cli.main(["doctor", "--json", "--no-disk-check", "--nvme-read-check", "--models-dir", str(pack)],
                     host=host, repo=self.repo)
            probe.assert_called_once_with([folder / name for name in weights.values()])
        checks = {r["id"]: r for r in json.loads("\n".join(host.lines))["checks"]}
        self.assertIn("BF16", checks["engram-reads"]["detail"])
        self.assertIn("0 B GPU Engram", checks["memory"]["detail"])

    def test_hy4flash_engram_random_reads_are_read_only(self):
        from crucible_cli.doctor_storage import measure_engram_reads
        table = self.t / "table.safetensors"
        payload = bytes(range(256)) * 4096
        table.write_bytes(payload)
        self.assertGreater(measure_engram_reads([table], reads=128), 0)
        self.assertEqual(table.read_bytes(), payload)
        self.assertIsNone(measure_engram_reads([self.t / "missing"]))

    def test_nvme_health_skips_when_no_mounts_or_non_nvme_backing(self):
        host = wire(self.t)
        self.assertEqual(self._run(host)["nvme-health"].status, "skip")

        (host.proc / "mounts").write_text("/dev/sda1 / ext4 rw 0 0\n")
        self.assertEqual(self._run(host)["nvme-health"].status, "skip")

        # Mount lists NVMe, but sysfs/nvme is absent and no readable SMART device exists -> graceful SKIP.
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self.assertEqual(self._run(host)["nvme-health"].status, "skip")

    def test_nvme_health_passes_from_sysfs_hwmon_only(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 45850), ("Sensor 2", 58200)))
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "pass")
        self.assertIn("nvme0", res.detail)
        self.assertIn("58.2 C", res.detail)
        self.assertNotIn("\u2014", res.detail + res.fix)

    def test_nvme_health_resolves_dm_crypt_mapper_slave_to_nvme(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("/dev/mapper/root / ext4 rw 0 0\n")
        dm = host.sysfs / "class/block/dm-0"
        (dm / "dm").mkdir(parents=True, exist_ok=True)
        (dm / "dm/name").write_text("root\n")
        (dm / "slaves/nvme0n1p2").mkdir(parents=True, exist_ok=True)
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 51000),))
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "pass")
        self.assertIn("nvme0", res.detail)
        self.assertIn("51.0 C", res.detail)

    def test_nvme_health_warns_when_sysfs_sensor_reaches_70c(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 54000), ("Sensor 2", 72500)))
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "warn")
        self.assertIn("72.5 C", res.detail)
        self.assertIn("Sensor 2", res.detail)
        self.assertTrue(res.fix)

    def test_nvme_health_uses_readonly_nvme_cli_when_device_readable_and_warns_on_smart_faults(self):
        smart_cases = [
            ("healthy", {"temperature": 318, "percent_used": 12, "media_errors": 0,
                         "warning_temp_time": 0, "critical_comp_time": 0, "critical_warning": 0}, "pass", "44.9 C"),
            ("hot", {"temperature": 345, "percent_used": 12, "media_errors": 0,
                     "warning_temp_time": 0, "critical_comp_time": 0, "critical_warning": 0}, "warn", "71.9 C"),
            ("warn_temp_time", {"temperature": 315, "percent_used": 10, "media_errors": 0,
                                "warning_temp_time": 14, "critical_comp_time": 0, "critical_warning": 0}, "warn", "warning temp"),
            ("crit_temp_time", {"temperature": 315, "percent_used": 10, "media_errors": 0,
                                "warning_temp_time": 0, "critical_comp_time": 2, "critical_warning": 0}, "warn", "critical temp"),
            ("media_errors", {"temperature": 315, "percent_used": 10, "media_errors": 3,
                              "warning_temp_time": 0, "critical_comp_time": 0, "critical_warning": 0}, "warn", "media errors"),
            ("wear_90", {"temperature": 315, "percent_used": 90, "media_errors": 0,
                         "warning_temp_time": 0, "critical_comp_time": 0, "critical_warning": 0}, "warn", "90%"),
            ("sensor2_hot", {"temperature": 318, "temperature_sensor_2": 346, "percent_used": 10, "media_errors": 0,
                             "warning_temp_time": 0, "critical_comp_time": 0, "critical_warning": 0}, "warn", "Sensor 2"),
        ]
        for label, payload, want_status, want_substr in smart_cases:
            with self.subTest(case=label):
                runner = NvmeSmartRunner(nvme_out=json.dumps(payload))
                host = wire(self.t, runner=runner, tools=("make", "g++", "git", "nvme"))
                (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
                self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 44000),))
                (host.dev / "nvme0").write_text("")
                res = self._run(host)["nvme-health"]
                self.assertEqual(res.status, want_status, res.detail)
                self.assertIn(want_substr, res.detail)
                for call in runner.calls:
                    self.assertNotIn(Path(call[0]).name, files.FORBIDDEN_COMMANDS)
                self.assertTrue(any(Path(c[0]).name == "nvme" and "smart-log" in c for c in runner.calls))

    def test_nvme_health_skips_smart_tools_when_device_not_readable(self):
        runner = NvmeSmartRunner(nvme_out=json.dumps({"temperature": 360, "media_errors": 9}))
        host = wire(self.t, runner=runner, tools=("make", "g++", "git", "nvme", "smartctl"), deny=("dev/nvme0", "dev/nvme0n1"))
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 44000),))
        (host.dev / "nvme0").write_text("")
        (host.dev / "nvme0n1").write_text("")
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "pass")
        self.assertEqual([c for c in runner.calls if Path(c[0]).name in ("nvme", "smartctl")], [])

    def test_nvme_health_falls_back_to_smartctl_json(self):
        payload = {
            "nvme_smart_health_information_log": {
                "temperature": 48,
                "temperature_sensors": [48, 55],
                "percentage_used": 93,
                "media_errors": 1,
                "warning_temp_time": 0,
                "critical_comp_time": 0,
                "critical_warning": 0,
            }
        }
        runner = NvmeSmartRunner(smartctl_out=json.dumps(payload), smartctl_rc=0)
        host = wire(self.t, runner=runner, tools=("make", "g++", "git", "smartctl"))
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 48000),))
        (host.dev / "nvme0").write_text("")
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "warn")
        self.assertIn("93%", res.detail)
        self.assertIn("media errors 1", res.detail)
        self.assertTrue(any(Path(c[0]).name == "smartctl" and "-j" in c for c in runner.calls))

    def test_nvme_read_rate_skips_passes_and_warns_below_floor(self):
        host = wire(self.t)
        # Default run_checks(measure=False, nvme_read_check=False) skips cleanly.
        self.assertEqual(self._run(host)["nvme-read-rate"].status, "skip")

        # When requested but no probe or no readable file exists -> graceful SKIP.
        self.assertEqual(self._run(host, nvme_read_check=True)["nvme-read-rate"].status, "skip")
        host.nvme_read_measure = lambda dirs: None
        self.assertEqual(self._run(host, nvme_read_check=True)["nvme-read-rate"].status, "skip")

        # Healthy NVMe sequential read rate (5.8 GB/s) passes.
        host.nvme_read_measure = lambda dirs: {"read_mbps": 5800, "bytes": 128 * 1024 * 1024, "path": "model.safetensors", "direct": True}
        ok = self._run(host, nvme_read_check=True)["nvme-read-rate"]
        self.assertEqual(ok.status, "pass")
        self.assertIn("5,800 MB/s", ok.detail)

        # Throttled NVMe sequential read rate (280 MB/s < 1,000 MB/s floor) warns.
        host.nvme_read_measure = lambda dirs: {"read_mbps": 280, "bytes": 128 * 1024 * 1024, "path": "model.safetensors", "direct": True}
        slow = self._run(host, nvme_read_check=True)["nvme-read-rate"]
        self.assertEqual(slow.status, "warn")
        self.assertIn("280 MB/s", slow.detail)
        self.assertIn("1,000 MB/s", slow.detail)
        self.assertTrue(slow.fix)

    def test_cli_nvme_read_check_flag_runs_without_disk_write_benchmark(self):
        host = wire(self.t)
        os.chmod(host.home, 0o700)
        host.nvme_read_measure = lambda dirs: {"read_mbps": 320, "bytes": 128 * 1024 * 1024, "path": "shard.safetensors", "direct": True}
        code = cli.main(["doctor", "--json", "--no-disk-check", "--nvme-read-check", "--model", "flash-next"], host=host, repo=self.repo)
        self.assertEqual(code, 0)
        data = json.loads("\n".join(host.lines))
        by_id = {c["id"]: c for c in data["checks"]}
        self.assertEqual(by_id["disk-speed"]["status"], "skip")
        self.assertEqual(by_id["nvme-read-rate"]["status"], "warn")
        self.assertEqual(data["checks"][-1]["id"], "key-file")

    def test_measure_nvme_read_rate_helper_is_strictly_readonly_and_skips_when_empty(self):
        empty_dir = self.t / "empty_models"
        empty_dir.mkdir()
        self.assertIsNone(doctor.measure_nvme_read_rate([empty_dir], min_file_bytes=4096))

        sample = empty_dir / "model-00001-of-00001.safetensors"
        payload = b"A" * (64 * 1024)
        sample.write_bytes(payload)
        before_entries = set(empty_dir.iterdir())
        before_stat = sample.stat()

        # Advance a deterministic monotonic clock so busy CI runners never round 32 KiB / elapsed to 0 MB/s.
        now = 100.0

        def fake_monotonic():
            nonlocal now
            now += 0.001
            return now

        with mock.patch.object(doctor.time, "monotonic", side_effect=fake_monotonic):
            res = doctor.measure_nvme_read_rate(
                [empty_dir], sample_bytes=32 * 1024, min_file_bytes=4096, chunk_bytes=16 * 1024
            )
        self.assertIsNotNone(res)
        self.assertEqual(res["bytes"], 32 * 1024)
        self.assertEqual(res["read_mbps"], 33)
        self.assertEqual(res["path"], sample.name)
        self.assertEqual(set(empty_dir.iterdir()), before_entries)
        self.assertEqual(sample.stat().st_mtime_ns, before_stat.st_mtime_ns)
        self.assertEqual(sample.read_bytes(), payload)

    def test_nvme_health_empty_smart_json_skips_and_bad_temps_ignored(self):
        self.assertIsNone(doctor._kelvin_or_celsius(True))
        self.assertIsNone(doctor._kelvin_or_celsius(float("nan")))
        self.assertIsNone(doctor._kelvin_or_celsius(float("inf")))
        self.assertIsNone(doctor._kelvin_or_celsius(10**400))
        self.assertIsNone(doctor._safe_nonneg_int(float("inf")))
        self.assertIsNone(doctor._safe_nonneg_int(float("-inf")))
        self.assertIsNone(doctor._safe_nonneg_int(float("nan")))
        self.assertIsNone(doctor._safe_nonneg_int(-1))
        self.assertIsNone(doctor._safe_nonneg_int(True))
        self.assertEqual(doctor._safe_nonneg_int(0), 0)
        self.assertEqual(doctor._safe_nonneg_int("7"), 7)

        runner = NvmeSmartRunner(nvme_out="{}", nvme_rc=0)
        host = wire(self.t, runner=runner, tools=("make", "g++", "git", "nvme"))
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        (host.dev / "nvme0").write_text("")
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "skip")

    def test_nvme_health_strips_control_chars_from_sysfs_model_and_labels(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self._add_sysfs_nvme(
            host,
            "nvme0",
            temps=(("Comp\x1b\x00osite\x07", 49000), ("\x1b\x07\x00", 51000)),
            model="Evil\x1b\x07\x00NVMe\rModel",
        )
        model, temps = doctor._nvme_sysfs_temps(host, "nvme0")
        self.assertEqual(model, "EvilNVMeModel")
        self.assertEqual(temps, [("Composite", 49.0), ("temp2", 51.0)])
        res = self._run(host)["nvme-health"]
        self.assertEqual(res.status, "pass")
        self.assertTrue(all(ch.isprintable() for ch in res.detail), repr(res.detail))
        self.assertIn("EvilNVMeModel", res.detail)
        self.assertIn("temp2", res.detail)

    def test_nvme_health_fix_names_the_warned_controller_on_multi_nvme(self):
        host = wire(self.t)
        state_dir = self.t / "state_nvme1"
        state_dir.mkdir()
        (host.proc / "mounts").write_text(
            f"/dev/nvme0n1p2 / ext4 rw 0 0\n"
            f"/dev/nvme1n1p1 {state_dir} ext4 rw 0 0\n"
        )
        self._add_sysfs_nvme(host, "nvme0", temps=(("Composite", 42000),))
        self._add_sysfs_nvme(host, "nvme1", temps=(("Composite", 78000),))
        res = self._run(host, state_dir=state_dir)["nvme-health"]
        self.assertEqual(res.status, "warn")
        self.assertIn("nvme1", res.detail)
        self.assertIn("/dev/nvme1", res.fix)
        self.assertNotIn("/dev/nvme0", res.fix)


if __name__ == "__main__":
    unittest.main()
