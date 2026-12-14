"""Mocked unit tests for the 6 Strix Halo host-trap preflight checks in ./crucible doctor.

No GPU, no sudo, no real /proc, /sys, /tmp, or /dev/shm reads.
"""
import tempfile
import unittest
from pathlib import Path

from crucible_cli_fakes import make_repo, wire
from crucible_cli import doctor, settings as settings_mod

GIB = 1024 ** 3
MIB = 1024 ** 2


class StrixHaloHostTrapsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Path(self._tmp.name)
        self.repo = make_repo(self.t)

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, host, **setting_kw):
        s = settings_mod.build(self.repo, host, **setting_kw)
        return {r.id: r for r in doctor.run_checks(host, s)}

    # 1. ZFS ARC c_max > 8 GiB
    def test_zfs_arc_skips_when_zfs_absent(self):
        host = wire(self.t)
        res = self._run(host)["zfs-arc"]
        self.assertEqual(res.status, "skip")

    def test_zfs_arc_warns_when_arcstats_c_max_exceeds_8_gib(self):
        host = wire(self.t)
        arcstats = host.proc / "spl/kstat/zfs/arcstats"
        arcstats.parent.mkdir(parents=True, exist_ok=True)
        arcstats.write_text(
            "name                            type data\n"
            f"c_max                           4    {32 * GIB}\n"
            f"size                            4    {18 * GIB}\n"
        )
        res = self._run(host)["zfs-arc"]
        self.assertEqual(res.status, "warn")
        self.assertIn("32.0 GiB", res.detail)
        self.assertIn("zfs_arc_max=8589934592", res.fix)

    def test_zfs_arc_warns_when_sysfs_param_is_zero_unlimited_on_large_ram(self):
        host = wire(self.t)
        param = host.sysfs / "module/zfs/parameters/zfs_arc_max"
        param.parent.mkdir(parents=True, exist_ok=True)
        param.write_text("0\n")
        res = self._run(host)["zfs-arc"]
        self.assertEqual(res.status, "warn")
        self.assertIn("zfs_arc_max", res.fix)

    def test_zfs_arc_passes_at_exact_8_gib_cap(self):
        host = wire(self.t)
        param = host.sysfs / "module/zfs/parameters/zfs_arc_max"
        param.parent.mkdir(parents=True, exist_ok=True)
        param.write_text(f"{8 * GIB}\n")
        res = self._run(host)["zfs-arc"]
        self.assertEqual(res.status, "pass")
        self.assertIn("8.0 GiB", res.detail)

    # 2. PLE weight files on a ZFS mount
    def test_ple_zfs_skips_without_proc_mounts(self):
        host = wire(self.t)
        res = self._run(host)["ple-zfs"]
        self.assertEqual(res.status, "skip")

    def test_ple_zfs_warns_when_models_dir_is_on_zfs_mount(self):
        host = wire(self.t)
        models = self.t / "zfs_pool/models"
        models.mkdir(parents=True, exist_ok=True)
        mount_root = str((self.t / "zfs_pool").resolve())
        (host.proc / "mounts").write_text(
            "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
            f"tank/models {mount_root} zfs rw,noatime 0 0\n"
        )
        res = self._run(host, models_dir=str(models))["ple-zfs"]
        self.assertEqual(res.status, "warn")
        self.assertIn("zfs", res.detail.lower())
        self.assertIn("primarycache=metadata", res.fix)

    def test_ple_zfs_passes_on_ext4_mount(self):
        host = wire(self.t)
        models = self.t / "nvme/models"
        models.mkdir(parents=True, exist_ok=True)
        (host.proc / "mounts").write_text(
            "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
            "tank/archive /mnt/archive zfs rw,noatime 0 0\n"
        )
        res = self._run(host, models_dir=str(models))["ple-zfs"]
        self.assertEqual(res.status, "pass")
        self.assertIn("ext4", res.detail)

    # 3. /tmp tmpfs consuming > 4 GiB RAM
    def test_tmpfs_tmp_skips_when_mounts_and_usage_unavailable(self):
        host = wire(self.t)
        res = self._run(host)["tmpfs-tmp"]
        self.assertEqual(res.status, "skip")

    def test_tmpfs_tmp_warns_when_used_exceeds_4_gib(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text(
            "/dev/nvme0n1p2 / ext4 rw 0 0\n"
            "tmpfs /tmp tmpfs rw,nosuid,nodev 0 0\n"
        )
        host.fs_usage = lambda p: {"total": 20 * GIB, "used": 6 * GIB, "avail": 14 * GIB} if str(p) == "/tmp" else None
        res = self._run(host)["tmpfs-tmp"]
        self.assertEqual(res.status, "warn")
        self.assertIn("6.0 GiB", res.detail)
        self.assertIn("/tmp", res.fix)

    def test_tmpfs_tmp_passes_at_or_below_4_gib(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("tmpfs /tmp tmpfs rw 0 0\n")
        host.fs_usage = lambda p: {"total": 20 * GIB, "used": 4 * GIB, "avail": 16 * GIB} if str(p) == "/tmp" else None
        res = self._run(host)["tmpfs-tmp"]
        self.assertEqual(res.status, "pass")
        self.assertIn("4.0 GiB", res.detail)

    def test_tmpfs_tmp_passes_when_tmp_is_on_disk(self):
        host = wire(self.t)
        (host.proc / "mounts").write_text("/dev/nvme0n1p2 / ext4 rw 0 0\n")
        res = self._run(host)["tmpfs-tmp"]
        self.assertEqual(res.status, "pass")
        self.assertIn("not a tmpfs", res.detail)

    # 4. BIOS UMA > 1024 MiB or unset amdgpu.gttsize / ttm.pages_limit
    def test_uma_gtt_warns_when_bios_uma_exceeds_1024_mib(self):
        host = wire(self.t, cmdline="root=/dev/nvme0n1p2 amdgpu.gttsize=126976 ttm.pages_limit=32505856")
        (host.sysfs / "class/drm/card0/device/mem_info_vram_total").write_text(f"{16 * GIB}\n")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "warn")
        self.assertIn("16384 MiB", res.detail)
        self.assertIn("UMA", res.fix)

    def test_uma_gtt_warns_when_kernel_params_missing_and_gtt_low(self):
        host = wire(self.t, gtt=64 * GIB, cmdline="root=/dev/nvme0n1p2 rw")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "warn")
        self.assertIn("amdgpu.gttsize", res.detail)
        self.assertIn("ttm.pages_limit", res.detail)
        self.assertIn("amdgpu.gttsize=", res.fix)

    def test_uma_gtt_passes_on_healthy_modprobe_or_dynamic_gtt_host(self):
        # Healthy machine with 133 GB GTT via modprobe.d / dynamic GTT and 512 MiB UMA must pass.
        host = wire(self.t, cmdline="root=/dev/nvme0n1p2 rw")
        (host.sysfs / "class/drm/card0/device/mem_info_vram_total").write_text(f"{512 * MIB}\n")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "pass")
        self.assertIn("512 MiB", res.detail)

    def test_uma_gtt_warns_when_params_set_but_gtt_too_small(self):
        host = wire(self.t, gtt=512 * MIB, cmdline="root=/dev/nvme0n1p2 amdgpu.gttsize=512 ttm.pages_limit=131072")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "warn")
        self.assertIn("insufficient", res.detail)

    def test_ple_zfs_and_tmpfs_respect_stacked_mounts_and_unreadable_proc_mounts(self):
        # Stacked rootfs + zfs on / must pick the topmost zfs mount (last matching entry).
        host_zfs = wire(self.t)
        (host_zfs.proc / "mounts").write_text(
            "rootfs / rootfs rw 0 0\n"
            "zroot/ROOT/default / zfs rw,noatime 0 0\n"
        )
        res_zfs = self._run(host_zfs)["ple-zfs"]
        self.assertEqual(res_zfs.status, "warn")
        self.assertIn("zroot/ROOT/default", res_zfs.detail)

        # Stacked ext4 + tmpfs on /tmp must pick the topmost tmpfs mount (last matching entry).
        host_tmp = wire(self.t)
        (host_tmp.proc / "mounts").write_text(
            "/dev/nvme0n1p2 / ext4 rw 0 0\n"
            "/dev/nvme0n1p3 /tmp ext4 rw 0 0\n"
            "tmpfs /tmp tmpfs rw,nosuid,nodev 0 0\n"
        )
        host_tmp.fs_usage = lambda p: {"total": 20 * GIB, "used": 6 * GIB, "avail": 14 * GIB} if str(p) == "/tmp" else None
        res_tmp = self._run(host_tmp)["tmpfs-tmp"]
        self.assertEqual(res_tmp.status, "warn")
        self.assertIn("6.0 GiB", res_tmp.detail)

        # Unreadable /proc/mounts must skip tmpfs-tmp even when host.fs_usage is present.
        host2 = wire(self.t)
        (host2.proc / "mounts").unlink(missing_ok=True)
        host2.fs_usage = lambda p: {"total": 100 * GIB, "used": 20 * GIB, "avail": 80 * GIB} if str(p) == "/tmp" else None
        self.assertEqual(self._run(host2)["tmpfs-tmp"].status, "skip")

    def test_uma_gtt_passes_with_small_uma_and_both_params(self):
        host = wire(self.t, cmdline="root=/dev/nvme0n1p2 amdgpu.gttsize=126976 ttm.pages_limit=32505856")
        (host.sysfs / "class/drm/card0/device/mem_info_vram_total").write_text(f"{512 * MIB}\n")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "pass")
        self.assertIn("512 MiB", res.detail)

    def test_uma_gtt_accepts_amdttm_pages_limit_dkms_param(self):
        host = wire(self.t, cmdline="root=/dev/nvme0n1p2 amdgpu.gttsize=126976 amdttm.pages_limit=32505856")
        (host.sysfs / "class/drm/card0/device/mem_info_vram_total").write_text(f"{1024 * MIB}\n")
        res = self._run(host)["uma-gtt"]
        self.assertEqual(res.status, "pass")

    # 5. Small container /dev/shm (< 2 GiB)
    def test_dev_shm_skips_when_fs_usage_absent(self):
        host = wire(self.t)
        res = self._run(host)["dev-shm"]
        self.assertEqual(res.status, "skip")

    def test_dev_shm_warns_when_smaller_than_2_gib_in_container(self):
        host = wire(self.t, cgroup="0::/docker/deadbeef\n")
        shm_path = str(host.dev / "shm")
        host.fs_usage = lambda p: {"total": 64 * MIB, "used": 4 * MIB, "avail": 60 * MIB} if str(p) == shm_path else None
        res = self._run(host)["dev-shm"]
        self.assertEqual(res.status, "warn")
        self.assertIn("64 MiB", res.detail)
        self.assertIn("container", res.detail)
        self.assertIn("--shm-size=4g", res.fix)

    def test_dev_shm_passes_at_or_above_2_gib(self):
        host = wire(self.t)
        shm_path = str(host.dev / "shm")
        host.fs_usage = lambda p: {"total": 4 * GIB, "used": 10 * MIB, "avail": 4 * GIB - 10 * MIB} if str(p) == shm_path else None
        res = self._run(host)["dev-shm"]
        self.assertEqual(res.status, "pass")
        self.assertIn("4.0 GiB", res.detail)

    # 6. Non-performance ACPI platform profile
    def test_acpi_profile_skips_when_sysfs_absent(self):
        host = wire(self.t)
        res = self._run(host)["acpi-profile"]
        self.assertEqual(res.status, "skip")

    def test_acpi_profile_warns_when_not_performance(self):
        host = wire(self.t)
        p = host.sysfs / "firmware/acpi/platform_profile"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("balanced\n")
        res = self._run(host)["acpi-profile"]
        self.assertEqual(res.status, "warn")
        self.assertIn("balanced", res.detail)
        self.assertIn("platform_profile", res.fix)

    def test_acpi_profile_passes_when_performance(self):
        host = wire(self.t)
        p = host.sysfs / "firmware/acpi/platform_profile"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("performance\n")
        res = self._run(host)["acpi-profile"]
        self.assertEqual(res.status, "pass")
        self.assertEqual(res.detail, "performance")


if __name__ == "__main__":
    unittest.main()
