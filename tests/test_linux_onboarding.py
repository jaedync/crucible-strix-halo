"""Linux newcomer onboarding tests across Arch, Ubuntu, Debian, Fedora, and Bazzite/OSTree.

Covers:
1. Injectable /etc/os-release and /run/ostree-booted distro detection.
2. Clean steering to the pinned private ROCm runtime when system ROCm is missing or unsupported.
3. All 5 up-front host blockers before download/build/start:
   - Missing render/video group (gpu-access)
   - Low vm.max_map_count (max-map-count)
   - GTT / unified memory / CMA limits (gtt, memory-cma, kernelparams)
   - Python < 3.12 (python)
   - Missing prebuilt engine binary (engine, start)
4. docs/WHY_CRUCIBLE.md and README.md linkage and ASD-STE100 hygiene.
No GPU, no network, no sudo. Synthetic machines only.
"""
import io
import json
import re
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from crucible_cli_fakes import FakeHttp, FakePrompt, FakeRunner, ModesNo, ROOT, add_engine, flash_build, flash_next, make_repo, wire

import make_runtime_pin  # noqa: E402
import test_install_sh as install_sh  # noqa: E402
from crucible_cli import cli, doctor, hostcheck, kernelparams, rocm, runtime  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402

OS_RELEASES = {
    "arch": 'NAME="Arch Linux"\nPRETTY_NAME="Arch Linux"\nID=arch\n',
    "ubuntu": 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 26.04 LTS"\nID=ubuntu\nID_LIKE=debian\nVERSION_ID="26.04"\n',
    "debian": 'NAME="Debian GNU/Linux"\nPRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\nID=debian\nVERSION_ID="12"\n',
    "fedora": 'NAME="Fedora Linux"\nPRETTY_NAME="Fedora Linux 42 (Workstation Edition)"\nID=fedora\nVERSION_ID=42\n',
    "bazzite": 'NAME="Bazzite"\nPRETTY_NAME="Bazzite 42 (FROM Fedora Kinoite)"\nID=bazzite\nID_LIKE="fedora"\nVARIANT_ID=bazzite\nVERSION_ID=42\n',
    "silverblue": 'NAME="Fedora Linux"\nPRETTY_NAME="Fedora Linux 42 (Silverblue)"\nID=fedora\nVARIANT_ID=silverblue\nVERSION_ID=42\n',
}

URL = "https://example.invalid/whl/rocm_sdk_core-10.2.0-py3-none-linux_x86_64.whl"
HIP = "_rocm_sdk_core/lib/libamdhip64.so.7"
WHEEL_FILES = {
    HIP: b"HIPLIB" * 4000,
    "_rocm_sdk_core/lib/libhsa-runtime64.so.1": b"HSA" * 2000,
    "_rocm_sdk_core/share/doc/rocr/LICENSE.md": b"ROCm license.\n",
}
WANT = [(n, n.replace("_rocm_sdk_core/", "", 1)) for n in list(WHEEL_FILES)[:2]]
LICENSES = [("_rocm_sdk_core/share/doc/rocr/LICENSE.md", "licenses/rocr-LICENSE.md")]
REL = {"format": 2, "tag": "v0.41.0", "commit": "a" * 40, "arch": "gfx1151", "rocm_series": "10.2",
       "asset": "crucible-v0.41.0-linux-x86_64-gfx1151.tar.gz"}


def _make_wheel():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in WHEEL_FILES.items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


WHEEL = _make_wheel()


class FakeRangeHttp(FakeHttp):
    def __init__(self, data=WHEEL):
        super().__init__()
        self.data = data
        self.downloads = []

    def download(self, url, out, start=None, end=None, timeout=600):
        self.downloads.append((url, start, end))
        body = self.data[start:end + 1]
        out.write(body)
        return 206, len(body)


def _set_distro(host, kind, ostree=False):
    if kind in OS_RELEASES:
        (host.etc / "os-release").write_text(OS_RELEASES[kind])
    if ostree or kind in ("bazzite", "silverblue"):
        host.run_dir.mkdir(parents=True, exist_ok=True)
        (host.run_dir / "ostree-booted").write_text("")


def _set_max_map_count(host, value):
    p = host.proc / "sys/vm"
    p.mkdir(parents=True, exist_ok=True)
    (p / "max_map_count").write_text(f"{value}\n")


class OnboardingBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.repo = make_repo(self.t)
        self.pin = make_runtime_pin.build_pin(
            make_runtime_pin.BytesSource(WHEEL), URL, rocm="10.2", hip="7.17.26434", want=WANT, licenses=LICENSES
        )
        self.pin_file = self.t / "pin.json"
        self.pin_file.write_text(json.dumps(self.pin))
        old_pin = runtime.PIN_FILE
        runtime.PIN_FILE = self.pin_file
        self.addCleanup(setattr, runtime, "PIN_FILE", old_pin)

    def fresh_repo(self, name):
        d = self.t / name
        d.mkdir(parents=True, exist_ok=True)
        return make_repo(d)

    def checks(self, distro=None, ostree=False, max_map_count=None, **machine):
        host = wire(self.t, **machine)
        if distro is not None:
            _set_distro(host, distro, ostree=ostree)
        if max_map_count is not None:
            _set_max_map_count(host, max_map_count)
        return {r.id: r for r in doctor.run_checks(host, flash_build(self.repo, host))}, host


class DistroDetectionTest(OnboardingBase):
    def test_detects_all_five_distros_plus_ostree_and_generic_linux(self):
        cases = (
            ("arch", False, "arch", False),
            ("ubuntu", False, "ubuntu", False),
            ("debian", False, "debian", False),
            ("fedora", False, "fedora", False),
            ("bazzite", False, "bazzite", True),
            ("silverblue", True, "ostree", True),
        )
        for kind, ostree, want_id, want_imm in cases:
            with self.subTest(kind=kind):
                d = hostcheck.parse_os_release(OS_RELEASES[kind], ostree_booted=ostree)
                self.assertEqual(d.id, want_id)
                self.assertEqual(d.immutable, want_imm)
        generic = hostcheck.parse_os_release("", ostree_booted=False)
        self.assertEqual((generic.id, generic.immutable), ("linux", False))

    def test_detect_distro_reads_injected_host_files_only(self):
        host = wire(self.t)
        self.assertEqual(hostcheck.detect_distro(host).id, "linux")
        _set_distro(host, "fedora", ostree=True)
        d = hostcheck.detect_distro(host)
        self.assertEqual(d.id, "ostree")
        self.assertTrue(d.immutable)


class PrivateRocmSteeringTest(OnboardingBase):
    def test_doctor_steers_missing_rocm_to_private_runtime_command(self):
        res, _ = self.checks(distro="ubuntu", rocm=False, hipcc=False)
        r = res["rocm-version"]
        self.assertEqual(r.status, "fail")
        self.assertIn("--private-runtime yes", r.fix)
        self.assertIn("rocm-runtime", r.fix)

    def test_doctor_steers_unsupported_system_rocm_6x_7x_and_unknown_to_private_runtime(self):
        for kwargs in (dict(version="6.4.0"), dict(version="7.2.4"), dict(rocm=False, libs=("libamdhip64.so.7.99.1",), hipcc=False)):
            with self.subTest(kwargs=kwargs):
                res, _ = self.checks(distro="arch", **kwargs)
                r = res["rocm-version"]
                self.assertEqual(r.status, "warn")
                self.assertIn("--private-runtime yes", r.fix)
                self.assertIn("rocm-runtime", r.fix)
                self.assertNotIn("—", r.detail + r.fix)

    def test_installed_private_runtime_wins_over_unsupported_system_rocm(self):
        host = wire(self.t, http=FakeRangeHttp(), version="7.2.4")
        s = flash_build(self.repo, host)
        runtime.install(host, s, self.pin)
        rt = rocm.detect(host, s.work)
        self.assertEqual((rt.source, rt.version, rt.state), ("private", "10.2", "current"))
        s2 = flash_build(self.repo, host)
        self.assertEqual(s2.runtime_lib, s.work / "rocm-runtime/lib")
        res = {r.id: r for r in doctor.run_checks(host, s2)}
        self.assertEqual(res["rocm-version"].status, "pass")
        self.assertIn("private", res["rocm-version"].detail)

    def test_interactive_setup_steers_unsupported_rocm_6x_to_private_runtime_by_default(self):
        old_rel = doctor.release_engine
        doctor.release_engine = lambda repo: REL
        self.addCleanup(setattr, doctor, "release_engine", old_rel)
        host = wire(self.t, http=FakeRangeHttp(), prompt=ModesNo(), version="6.4.0", hipcc=False)
        host.is_tty = True
        add_engine(self.repo)
        code = cli.main(
            [
                "setup",
                "--pack", "4.05",
                "--models-dir", str(self.repo / "models"),
                "--state-dir", str(self.t / "home/states"),
                "--port", "8790",
                "--bind", "127.0.0.1",
                "--service", "no",
            ],
            host=host,
            repo=self.repo,
        )
        out = "\n".join(host.lines)
        self.assertEqual(code, 0, out)
        self.assertTrue(host.http.downloads)
        self.assertIn("6.4.0", out)
        self.assertTrue(any("private ROCm runtime" in q for q in host.prompt.asked), host.prompt.asked)
        self.assertEqual(host.runner.spawned[0]["env"]["LD_LIBRARY_PATH"], str(self.repo / ".crucible/rocm-runtime/lib"))


class FiveHostBlockersAcrossDistrosTest(OnboardingBase):
    def test_blocker1_missing_render_or_video_group_gives_distro_fix_and_blocks_download(self):
        for distro in ("arch", "ubuntu", "debian", "fedora", "bazzite"):
            with self.subTest(distro=distro):
                res, host = self.checks(distro=distro, deny=("dev/kfd",), groups=("users",))
                r = res["gpu-access"]
                self.assertEqual(r.status, "fail")
                self.assertEqual(r.blocks, ("start",))
                self.assertIn("usermod -aG render,video", r.fix)
                if distro == "bazzite":
                    self.assertIn("/usr/lib/group", r.fix)
                # setup stops before download
                repo = self.fresh_repo(f"repo-grp-{distro}")
                code = cli.main(["setup", *flash_next(["--yes"], repo, host)], host=host, repo=repo)
                self.assertEqual(code, 1)
                self.assertFalse(host.runner.pulls)

    def test_blocker2_low_vm_max_map_count_fails_and_blocks_download_across_distros(self):
        for distro in ("arch", "ubuntu", "debian", "fedora", "bazzite"):
            with self.subTest(distro=distro):
                res, host = self.checks(distro=distro, max_map_count=65530)
                r = res["max-map-count"]
                self.assertEqual(r.status, "fail")
                self.assertEqual(r.blocks, ("start",))
                self.assertIn("65,530", r.detail)
                self.assertIn("/etc/sysctl.d/99-crucible.conf", r.fix)
                self.assertIn("sudo sysctl --system", r.fix)
                self.assertIn("1048576", r.fix)
                repo = self.fresh_repo(f"repo-mmap-{distro}")
                code = cli.main(["setup", *flash_next(["--yes"], repo, host)], host=host, repo=repo)
                self.assertEqual(code, 1)
                self.assertFalse(host.runner.pulls)
        # High enough passes
        res_ok, _ = self.checks(distro="arch", max_map_count=1048576)
        self.assertEqual(res_ok["max-map-count"].status, "pass")

    def test_blocker3_gtt_and_cma_give_distro_specific_bootloader_and_rpm_ostree_guidance(self):
        expected = {
            "arch": ("grub-mkconfig", "mkinitcpio", "amdttm.pages_limit"),
            "ubuntu": ("update-grub", "/etc/default/grub", "amdttm.pages_limit"),
            "debian": ("update-grub", "/etc/default/grub", "amdttm.pages_limit"),
            "fedora": ("grubby", "grub2-mkconfig", "amdttm.pages_limit"),
            "bazzite": ("rpm-ostree kargs", "--append-if-missing=", "amdttm.pages_limit"),
        }
        for distro, tokens in expected.items():
            with self.subTest(distro=distro):
                res, host = self.checks(distro=distro, gtt=60_000_000_000)
                r = res["gtt"]
                self.assertEqual(r.status, "fail")
                self.assertEqual(r.blocks, ("start",))
                for tok in tokens:
                    self.assertIn(tok, r.fix, f"{distro}: missing {tok}")
                # Check CMA kho=off guidance per distro
                (host.proc / "meminfo").write_text(
                    "MemTotal: 127098440 kB\nMemAvailable: 100000000 kB\nCmaTotal: 0 kB\nCmaFree: 13771364 kB\n"
                )
                res_cma = {x.id: x for x in doctor.run_checks(host, flash_build(self.repo, host))}
                cma = res_cma["memory-cma"]
                self.assertEqual(cma.status, "warn")
                self.assertIn("kho=off", cma.fix)
                if distro == "bazzite":
                    self.assertIn("rpm-ostree kargs", cma.fix)
                elif distro == "fedora":
                    self.assertIn("grubby", cma.fix)
                elif distro in ("ubuntu", "debian"):
                    self.assertIn("update-grub", cma.fix)

    def test_blocker3_amdttm_pages_limit_is_recognized_and_bazzite_kernelparams_uses_rpm_ostree(self):
        host = wire(
            self.t,
            gtt=60_000_000_000,
            cmdline="root=/dev/nvme0n1p2 amdgpu.gttsize=126976 amdttm.pages_limit=32505856",
        )
        res = {r.id: r for r in doctor.run_checks(host, flash_build(self.repo, host))}
        self.assertIn("on the command line already", res["gtt"].detail)

        # Immutable Bazzite must NOT attempt direct /etc/default/grub editing
        host_baz = wire(self.t, gtt=60_000_000_000, cmdline="BOOT_IMAGE=/vmlinuz root=/dev/x")
        _set_distro(host_baz, "bazzite", ostree=True)
        (host_baz.etc / "default").mkdir(parents=True, exist_ok=True)
        (host_baz.etc / "default/grub").write_text('GRUB_CMDLINE_LINUX_DEFAULT="quiet"\n')
        (host_baz.boot_dirs[0] / "grub").mkdir(parents=True, exist_ok=True)
        (host_baz.boot_dirs[0] / "grub/grub.cfg").write_text("# grub\n")
        p = kernelparams.plan(host_baz)
        self.assertEqual(p.method, "rpm-ostree")
        self.assertFalse(p.can_apply)
        desc = "\n".join(kernelparams.describe(p, host_baz))
        self.assertIn("rpm-ostree kargs", desc)
        self.assertIn("--append-if-missing=amdgpu.gttsize=126976", desc)

    def test_blocker4_old_python_gives_distro_and_uv_guidance_and_blocks_all(self):
        for distro in ("arch", "ubuntu", "debian", "fedora", "bazzite"):
            with self.subTest(distro=distro):
                res, host = self.checks(distro=distro, py=(3, 10, 12))
                r = res["python"]
                self.assertEqual(r.status, "fail")
                self.assertEqual(r.blocks, doctor.STEPS_ALL)
                self.assertIn("3.12", r.fix)
                self.assertIn("uv", r.fix)
                repo = self.fresh_repo(f"repo-py-{distro}")
                code = cli.main(["setup", *flash_next(["--yes"], repo, host)], host=host, repo=repo)
                self.assertEqual(code, 1)
                self.assertFalse(host.runner.pulls)

    def test_blocker5_missing_engine_binary_gives_clear_guidance_and_never_raises_file_not_found(self):
        # Before setup: skip with clear guidance
        res, _ = self.checks(distro="ubuntu")
        self.assertEqual(res["engine"].status, "skip")
        self.assertIn("install.sh", res["engine"].detail + res["engine"].fix)

        # After config.json exists without build/engine/crucible: fail in doctor & start cleanly
        (self.repo / ".crucible").mkdir(parents=True, exist_ok=True)
        (self.repo / ".crucible/config.json").write_text(json.dumps({"pack": "4.05"}))
        host = wire(self.t)
        _set_distro(host, "fedora")
        res2 = {r.id: r for r in doctor.run_checks(host, flash_build(self.repo, host))}
        self.assertEqual(res2["engine"].status, "fail")
        self.assertIn("start", res2["engine"].blocks)
        self.assertIn("install.sh", res2["engine"].fix)
        self.assertIn("--private-runtime yes", res2["engine"].fix)

        # ./crucible start must report the missing binary clearly and exit 1 (never spawn/FileNotFoundError)
        code = cli.main(["start"], host=host, repo=self.repo)
        out = "\n".join(host.lines)
        self.assertEqual(code, 1)
        self.assertEqual(host.runner.spawned, [])
        self.assertIn("install.sh", out)

    def test_doctor_json_schema_stays_backwards_compatible(self):
        host = wire(self.t)
        _set_distro(host, "bazzite", ostree=True)
        _set_max_map_count(host, 1048576)
        code = cli.main(["doctor", "--json", "--no-disk-check"], host=host, repo=self.repo)
        self.assertEqual(code, 0)
        data = json.loads("\n".join(host.lines))
        self.assertIn("ok", data)
        self.assertIn("checks", data)
        ids = {c["id"] for c in data["checks"]}
        for required_id in ("os", "python", "rocm-version", "hipcc", "gpu-arch", "gpu-kfd", "gpu-access",
                            "memory", "memory-available", "gtt", "gpu-free", "max-map-count", "engine"):
            self.assertIn(required_id, ids)
        for c in data["checks"]:
            self.assertEqual(set(c.keys()), {"id", "title", "status", "detail", "fix", "blocks"})
            self.assertNotIn("\u2014", c["detail"] + c["fix"])


class InstallerOnOstreeTest(unittest.TestCase):
    """An OSTree system has a read-only /usr, so install.sh gives the steps and runs no package manager."""

    def install(self, os_release, booted):
        w = install_sh.Env(self)
        w.make_release(needs=["libnuma.so.1"])
        w.ld_hide.write_text("libnuma.so.1\n")
        w.os_release.write_text(os_release)
        if booted:
            (w.run_dir / "ostree-booted").touch()
        r = w.install("--yes", answers="y\n")
        return w, r, r.stdout + r.stderr

    def test_an_ostree_system_gets_the_steps_and_no_dnf_command(self):
        # Either sign is enough, as in hostcheck.parse_os_release: the file ostree-booted, or the variant in os-release.
        for name, booted in (("bazzite", True), ("bazzite", False), ("silverblue", False), ("fedora", True)):
            with self.subTest(name=name, booted=booted):
                w, r, out = self.install(OS_RELEASES[name], booted)
                self.assertEqual(r.returncode, 3, out)
                self.assertEqual(w.calls("sudo") + w.calls("dnf"), [])
                self.assertNotIn("dnf install", out)
                self.assertIn("sudo rpm-ostree install --idempotent numactl-libs", out)
                self.assertIn("systemctl reboot", out)
                self.assertIn("distrobox", out)
                self.assertIn("docs/DOCKER.md", out)
                self.assertFalse((w.dir / "build/crucible").exists())

    def test_a_fedora_system_with_a_writable_usr_still_gets_dnf(self):
        _, _, out = self.install(OS_RELEASES["fedora"], False)
        self.assertIn("sudo dnf install -y numactl-libs", out)
        self.assertNotIn("rpm-ostree", out)

    def test_the_installer_and_the_doctor_agree_on_each_system(self):
        source = (ROOT / "install.sh").read_text()
        function = re.search(r"^os_family\(\) \{\n.*?^\}\n", source, re.M | re.S)[0]
        variants = {v: f"ID=fedora\nVARIANT_ID={v}\n" for v in sorted(hostcheck._IMMUTABLE_VARIANTS | {"workstation"})}
        with tempfile.TemporaryDirectory() as folder:
            release, run_dir = Path(folder) / "os-release", Path(folder) / "run"
            run_dir.mkdir()
            env = {"PATH": "/usr/bin:/bin", "CRUCIBLE_OS_RELEASE": str(release), "CRUCIBLE_RUN": str(run_dir)}
            for booted in (False, True):
                if booted:
                    (run_dir / "ostree-booted").touch()
                for name, text in {**OS_RELEASES, **variants}.items():
                    with self.subTest(name=name, booted=booted):
                        release.write_text(text)
                        family = subprocess.run(["bash", "-c", function + "os_family"], env=env, capture_output=True, text=True,
                                                check=True).stdout.strip()
                        distro = hostcheck.parse_os_release(text, ostree_booted=booted)
                        self.assertEqual(family == "ostree", distro.immutable, family)


class WhyCrucibleDocTest(unittest.TestCase):
    def test_why_crucible_exists_covers_five_decisions_and_is_linked_from_readme(self):
        doc = ROOT / "docs/WHY_CRUCIBLE.md"
        self.assertTrue(doc.is_file(), "docs/WHY_CRUCIBLE.md must exist")
        text = doc.read_text()
        self.assertNotIn("\u2014", text, "ASD-STE100 forbids em dashes")
        for topic in ("EXL3", "GGUF", "212 GB/s", "Gate 1", "Gate 2", "Gate 3", "KL",
                      "rocm-runtime", "GTT", "vm.max_map_count", "kho=off", "CMA",
                      "abliterat", "T=2..8", "tenant"):
            self.assertRegex(text, re.escape(topic), f"missing topic {topic} in docs/WHY_CRUCIBLE.md")
        readme = (ROOT / "README.md").read_text()
        self.assertIn("docs/WHY_CRUCIBLE.md", readme)


if __name__ == "__main__":
    unittest.main()
