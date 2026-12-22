"""Tests of ./crucible setup and ./crucible doctor. No GPU, no network, no sudo, no real /proc or /sys."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from crucible_cli_fakes import (FakePrompt, FakeRunner, FakeHttp, NoPrompt, ROOT, flash_build, flash_next, make_repo, state_disk, wire)  # noqa: E402

from crucible_cli import cli, doctor, files, launch, measured, packs  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402

GTT_LINE = "amdgpu.gttsize=126976 ttm.pages_limit=32505856"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.repo = make_repo(self.t)

    def settings(self, host, **kw):
        return flash_build(self.repo, host, **kw)

    def fresh_repo(self, name):
        (self.t / name).mkdir(parents=True, exist_ok=True)
        return make_repo(self.t / name)

    def checks(self, **machine):
        host = wire(self.t, **machine)
        results = doctor.run_checks(host, self.settings(host))
        return {r.id: r for r in results}

    def setup(self, argv, host=None, **machine):
        host = host or wire(self.t, **machine)
        code = cli.main(["setup", *flash_next(argv, self.repo, host)], host=host, repo=self.repo)
        return code, host, "\n".join(host.lines)


class DoctorTest(Base):
    def test_healthy_machine_has_no_failure(self):
        res = self.checks()
        self.assertEqual([r.id for r in res.values() if r.status == "fail"], [])
        self.assertEqual(res["gtt"].status, "pass")
        self.assertEqual(res["rocm-version"].status, "pass")

    def test_every_result_has_a_status_and_a_fix_when_it_fails(self):
        res = self.checks(gtt=60_000_000_000, version="6.4.0", py=(3, 9, 0))
        for r in res.values():
            self.assertIn(r.status, {"pass", "fail", "warn", "skip"})
            if r.status == "fail":
                self.assertTrue(r.fix, r.id)

    def test_old_python_fails_with_the_fix(self):
        r = self.checks(py=(3, 11, 4))["python"]
        self.assertEqual(r.status, "fail")
        self.assertIn("3.12", r.fix)

    def test_not_linux_fails(self):
        self.assertEqual(self.checks(platform="darwin")["os"].status, "fail")

    def test_no_rocm_fails_and_names_each_distribution(self):
        res = self.checks(rocm=False, hipcc=False)
        self.assertEqual(res["rocm-version"].status, "fail")
        self.assertEqual(res["hipcc"].status, "fail")
        for word in ("Arch", "Ubuntu", "Fedora"):
            self.assertIn(word, res["hipcc"].fix)
        self.assertIn("10.2", res["hipcc"].fix)  # the current ROCm is the one to install

    def test_other_rocm_version_is_a_warning_not_a_failure(self):
        r = self.checks(version="7.2.4")["rocm-version"]
        self.assertEqual(r.status, "warn")
        self.assertIn("10.2+", r.detail)
        self.assertIn("--private-runtime yes", r.fix)

    def test_wrong_gpu_architecture_fails(self):
        host = wire(self.t)
        host.runner.gfx = "gfx1100"
        res = {r.id: r for r in doctor.run_checks(host, self.settings(host))}
        self.assertEqual(res["gpu-arch"].status, "fail")
        self.assertIn("gfx1151", res["gpu-arch"].detail)

    def test_small_gtt_prints_the_exact_kernel_line_and_why(self):
        r = self.checks(gtt=60_000_000_000)["gtt"]
        self.assertEqual(r.status, "fail")
        self.assertIn(GTT_LINE, r.fix)
        self.assertIn("never restarts", r.fix)  # setup applies the line only after yes, and never restarts
        self.assertIn("memory", r.detail)

    def test_gtt_fix_covers_each_boot_method_and_does_not_apply_any(self):
        r = self.checks(gtt=60_000_000_000)["gtt"]
        for word in ("/boot/loader/entries/", "GRUB_CMDLINE_LINUX_DEFAULT", "/etc/kernel/cmdline", "cat /proc/cmdline"):
            self.assertIn(word, r.fix)
        self.assertEqual(r.blocks, ("start",))

    def test_gpu_memory_in_use_by_another_program_fails(self):
        # Stage 1 keeps the levels (fail, blocks the start); the fix names the holders and the advice (memfit).
        r = self.checks(gtt_used=90_000_000_000)["gpu-free"]
        self.assertEqual(r.status, "fail")
        self.assertEqual(r.blocks, ("start",))
        self.assertIn("another program", r.fix)
        self.assertIn("Crucible does not stop other programs.", r.fix)
        self.assertIn("Programs that hold the most memory", r.fix)

    def test_low_total_memory_fails(self):
        r = self.checks(mem_total_kb=32_000_000)["memory"]
        self.assertEqual(r.status, "fail")
        self.assertEqual(r.blocks, ("start",))
        self.assertIn("64 GB, 96 GB or 128 GB machine", r.fix)

    def test_missing_build_tools_fail_one_by_one(self):
        res = self.checks(tools=("git",))
        self.assertEqual(res["tool-make"].status, "fail")
        self.assertEqual(res["tool-cxx"].status, "warn")  # the engine builds with hipcc
        self.assertEqual(res["tool-git"].status, "pass")

    def test_gpu_device_access_fails_without_group_and_prints_text_only_fix(self):
        res = self.checks(deny=("dev/kfd",), groups=("users",))
        self.assertEqual(res["gpu-access"].status, "fail")
        self.assertIn("render", res["gpu-access"].fix)

    def test_small_disk_fails_for_the_pack(self):
        r = self.checks(free=50_000_000_000)["disk-models"]
        self.assertEqual(r.status, "fail")
        self.assertIn("GB", r.detail)

    def test_3_05_needs_less_disk_than_4_05(self):
        host = wire(self.t, free=100_000_000_000)
        r405 = {x.id: x for x in doctor.run_checks(host, self.settings(host, pack="4.05"))}["disk-models"]
        r305 = {x.id: x for x in doctor.run_checks(host, self.settings(host, pack="3.05"))}["disk-models"]
        self.assertEqual((r405.status, r305.status), ("fail", "pass"))

    def test_4_18_needs_more_disk_than_4_05(self):
        host = wire(self.t, free=115_000_000_000)
        r405 = {x.id: x for x in doctor.run_checks(host, self.settings(host, pack="4.05"))}["disk-models"]
        r418 = {x.id: x for x in doctor.run_checks(host, self.settings(host, pack="4.18"))}["disk-models"]
        self.assertEqual((r405.status, r418.status), ("pass", "fail"))
        self.assertIn("4.18", r418.detail)

    def test_busy_port_fails(self):
        r = self.checks(busy_ports=(8790,))["port"]
        self.assertEqual(r.status, "fail")
        self.assertIn("--port", r.fix)

    def test_state_dir_outside_home_passes_when_only_the_user_can_change_it(self):
        # The state folder may be on another disk. The engine rule needs no HOME.
        host = wire(self.t)
        (self.t / "fast").mkdir()
        s = self.settings(host, state_dir=self.t / "fast" / "states")
        r = {x.id: x for x in doctor.run_checks(host, s)}["state-dir"]
        self.assertEqual(r.status, "pass", r.detail)

    def test_state_dir_in_a_system_folder_fails(self):
        host = wire(self.t)
        s = self.settings(host, state_dir=Path("/usr/crucible-states"))
        r = {x.id: x for x in doctor.run_checks(host, s)}["state-dir"]
        self.assertEqual(r.status, "fail")
        self.assertIn("system folder", r.detail)

    def test_pack_not_downloaded_is_a_skip_and_incomplete_pack_is_a_failure(self):
        host = wire(self.t)
        s = self.settings(host)
        self.assertEqual({x.id: x for x in doctor.run_checks(host, s)}["pack"].status, "skip")
        s.ckpt.mkdir(parents=True)
        (s.ckpt / "config.json").write_text("{}")
        r = {x.id: x for x in doctor.run_checks(host, s)}["pack"]
        self.assertEqual(r.status, "fail")
        self.assertIn("ngram_embedding.safetensors", r.detail)

    def test_pack_with_a_missing_shard_fails_and_a_partial_file_fails(self):
        host = wire(self.t)
        s = self.settings(host)
        s.ckpt.mkdir(parents=True)
        for n in ("config.json", "tokenizer.json", "ngram_embedding.safetensors"):
            (s.ckpt / n).write_text("x")
        (s.ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "m-1.safetensors"}}))
        r = {x.id: x for x in doctor.run_checks(host, s)}["pack"]
        self.assertEqual(r.status, "fail")
        self.assertIn("m-1.safetensors", r.detail)
        (s.ckpt / "m-1.safetensors").write_text("x")
        (s.ckpt / ".cache/huggingface/download").mkdir(parents=True)
        (s.ckpt / ".cache/huggingface/download/m-2.safetensors.incomplete").write_text("x")
        r = {x.id: x for x in doctor.run_checks(host, s)}["pack"]
        self.assertEqual(r.status, "fail")
        self.assertIn("incomplete", r.detail)

    def test_text_report_one_line_per_check_with_fix_lines(self):
        host = wire(self.t, gtt=60_000_000_000)
        code = cli.main(["doctor"], host=host, repo=self.repo)
        text = "\n".join(host.lines)
        self.assertEqual(code, 1)
        self.assertRegex(text, r"(?m)^FAIL +gtt")
        self.assertRegex(text, r"(?m)^PASS +python")
        self.assertIn("fix:", text)

    def test_doctor_exit_zero_on_a_healthy_machine_and_json_works(self):
        host = wire(self.t)
        self.assertEqual(cli.main(["doctor", "--json"], host=host, repo=self.repo), 0)
        data = json.loads("\n".join(host.lines))
        self.assertTrue(all({"id", "status", "detail", "fix"} <= set(x) for x in data["checks"]))

    def test_doctor_never_runs_a_command_that_needs_root(self):
        host = wire(self.t, gtt=1)
        cli.main(["doctor"], host=host, repo=self.repo)
        for argv in host.runner.calls:
            self.assertNotIn(Path(argv[0]).name, files.FORBIDDEN_COMMANDS)


class KeyedPrompt(FakePrompt):
    """Answers by a word of the question; every other question gets its default."""

    def __init__(self, keyed):
        super().__init__()
        self.keyed = keyed

    def __call__(self, question, default=""):
        self.asked.append(question)
        return next((a for k, a in self.keyed.items() if k in question), default)


class SetupTest(Base):
    def test_yes_runs_the_whole_chain_without_a_prompt(self):
        code, host, out = self.setup(["--yes", "--state-dir", str(self.t / "home/states")])
        self.assertEqual(code, 0, out)
        names = [Path(c[0]).name for c in host.runner.calls]
        self.assertIn("make", names)
        self.assertEqual([p[0] for p in host.runner.pulls], ["flash-next"])
        self.assertNotIn("hf", names)
        self.assertFalse((self.repo / ".venv").exists(), "the download and the start need no Python packages")
        self.assertEqual(len(host.runner.spawned), 1)
        self.assertEqual(len(host.http.posts), 1)
        self.assertIn("http://127.0.0.1:8790/v1", out)
        self.assertIn("model", out)

    def test_a_link_that_comes_after_the_check_stops_setup_with_the_reason(self):
        # Review cache-folder-r4 L-A (host copy): a missing parent of the state folder that becomes a link after the
        # check stops setup, and the other folder keeps its mode (tests/test_private_dir.py has the cases).
        from unittest import mock
        from crucible_cli import private_dir
        sd, other = self.t / "home/x/states", self.t / "other"
        (other / "states").mkdir(parents=True)
        os.chmod(other / "states", 0o755)
        real = private_dir.make_private_dir

        def swap_then_make(path, **kw):
            (self.t / "home/x").symlink_to(other)
            return real(path, **kw)
        with mock.patch.object(private_dir, "make_private_dir", swap_then_make):
            code, host, out = self.setup(["--yes", "--state-dir", str(sd)])
        self.assertNotEqual(code, 0, out)
        self.assertIn("the state folder is not accepted: ", out)
        # The path comes from self.t: a literal home path in this file becomes ~ in the public export (rule home-path).
        self.assertIn(f"{self.t / 'home/x'} is a link, and Crucible does not follow a link", out)
        self.assertEqual(os.stat(other / "states").st_mode & 0o7777, 0o755)

    def test_without_yes_and_without_a_terminal_setup_refuses(self):
        code, host, out = self.setup([])
        self.assertEqual(code, 2)
        self.assertIn("--yes", out)
        self.assertEqual(host.runner.spawned, [])

    def test_interactive_run_asks_and_takes_the_defaults(self):
        host = wire(self.t, prompt=FakePrompt(["flash-next"]))
        host.is_tty = True
        code, host, out = self.setup([], host=host)
        self.assertEqual(code, 0, out)
        self.assertTrue(host.prompt.asked)

    def test_interactive_answer_selects_the_3_05_pack(self):
        host = wire(self.t, prompt=FakePrompt(["3.05"]))
        host.is_tty = True
        code, host, out = self.setup([], host=host)
        self.assertEqual(code, 0, out)
        self.assertEqual(host.runner.pulls[0][0], "flash-next-96g")

    def test_default_pack_is_4_05_with_the_daily_layout(self):
        code, host, out = self.setup(["--yes"])
        spawn = host.runner.spawned[0]
        argv = spawn["argv"]
        self.assertEqual(host.runner.pulls[0][0], "flash-next")
        self.assertIn("models--turboderp--Qwen3.8-Flash-Next-exl3/snapshots/", argv[2])
        self.assertEqual(spawn["env"]["CRUCIBLE_PLE_HOST"], "1")
        self.assertEqual(spawn["env"]["CRUCIBLE_PF_LAUNCH_ROWS"], "16384+128")   # README words: tests/test_service_config.py
        self.assertEqual(argv[argv.index("--streams") + 1], "4")
        self.assertEqual(argv[argv.index("--ctx") + 1], "262144")
        self.assertEqual(argv[argv.index("--conversation-cache-mib") + 1], "9700")
        self.assertEqual(argv[argv.index("--host-reserve-mib") + 1], "11264")
        self.assertEqual(argv[argv.index("--state-disk-gib") + 1], "200")
        self.assertIn("--state-dir", argv)
        for flag in ("--vision", "--clamp-max-tokens"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--default-thinking") + 1], "on")
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(spawn["cwd"], str(self.repo))

    def test_pack_3_05_gets_the_same_launch_rows_as_the_4_05_pack(self):
        code, host, out = self.setup(["--yes", "--pack", "3.05"])
        spawn = host.runner.spawned[0]
        self.assertEqual(spawn["env"]["CRUCIBLE_PF_LAUNCH_ROWS"], "16384+128")
        self.assertEqual(spawn["env"]["CRUCIBLE_PLE_HOST"], "1")
        self.assertEqual(host.runner.pulls[0][0], "flash-next-96g")
        self.assertIn("3.05bpw_h5_ng5", out)

    def test_pack_4_18_downloads_its_own_revision_with_the_daily_launch(self):
        # The 4.18 pack is a supported pack, with the same checks as 4.05 and 3.05.
        code, host, out = self.setup(["--yes", "--pack", "4.18"])
        self.assertEqual(code, 0, out)
        self.assertIn("about 122 GB", out)
        self.assertEqual(host.runner.pulls[0][0], "flash-next-4.18")
        self.assertIn("4.18bpw_h6_ng8", out)
        spawn = host.runner.spawned[0]
        self.assertEqual(spawn["env"]["CRUCIBLE_PF_LAUNCH_ROWS"], "16384+128")
        self.assertEqual(spawn["env"]["CRUCIBLE_PLE_HOST"], "1")
        self.assertIn("--vision", spawn["argv"])   # the 4.18 pack keeps the EXL3 tower in shard 9 (q_proj.trellis), as 3.05 does

    def test_interactive_answer_selects_the_4_18_pack(self):
        host = wire(self.t, prompt=FakePrompt(["4.18"]))
        host.is_tty = True
        code, host, out = self.setup([], host=host)
        self.assertEqual(code, 0, out)
        self.assertEqual(host.runner.pulls[0][0], "flash-next-4.18")
        self.assertTrue(any("122 GB" in q for q in host.prompt.asked), host.prompt.asked)

    def test_pack_option_rejects_other_values(self):
        with self.assertRaises(SystemExit) as cm:
            cli.main(["setup", *flash_next(["--yes", "--pack", "6.05"], self.repo, wire(self.t))], host=wire(self.t), repo=self.repo)
        self.assertEqual(cm.exception.code, 2)

    def test_state_dir_in_a_system_folder_is_refused(self):
        code, host, out = self.setup(["--yes", "--state-dir", "/usr/crucible-states"])
        self.assertEqual(code, 2)
        self.assertIn("system folder", out)
        self.assertEqual(host.runner.calls, [])

    def test_state_dir_that_other_users_can_swap_is_refused(self):
        (self.t / "shared").mkdir()
        os.chmod(self.t / "shared", 0o777)
        self.addCleanup(os.chmod, self.t / "shared", 0o700)
        code, host, out = self.setup(["--yes", "--state-dir", str(self.t / "shared/states")])
        self.assertEqual(code, 2)
        self.assertIn("other users can write", out)
        self.assertEqual(host.runner.calls, [])
        self.assertFalse((self.t / "shared/states").exists())

    def test_state_dir_outside_home_is_made_with_mode_0700(self):
        # A state folder on another disk.
        (self.t / "fast").mkdir()
        sd = self.t / "fast/crucible-states"
        code, host, out = self.setup(["--yes", "--state-dir", str(sd)])
        self.assertEqual(code, 0, out)
        self.assertEqual(sd.stat().st_mode & 0o777, 0o700)
        self.assertIn(str(sd), host.runner.spawned[0]["argv"])

    def test_no_state_dir_leaves_out_the_disk_tier(self):
        code, host, out = self.setup(["--yes", "--no-state-dir"])
        argv = host.runner.spawned[0]["argv"]
        self.assertNotIn("--state-dir", argv)
        self.assertNotIn("--state-disk-gib", argv)

    def test_state_folder_is_made_with_mode_0700(self):
        sd = self.t / "home/crucible-states"
        self.setup(["--yes", "--state-dir", str(sd)])
        self.assertEqual(sd.stat().st_mode & 0o777, 0o700)

    def test_config_and_serve_script_are_written_in_the_work_folder(self):
        self.setup(["--yes"])
        cfg = json.loads((self.repo / ".crucible/config.json").read_text())
        self.assertEqual(cfg["pack"], "4.05")
        serve = (self.repo / ".crucible/serve.sh").read_text()
        self.assertIn("CRUCIBLE_PLE_HOST=1", serve)
        self.assertIn("build/crucible serve", serve)
        self.assertTrue(os.access(self.repo / ".crucible/serve.sh", os.X_OK))

    def test_the_optional_modes_get_a_venv_with_the_requirements_and_the_download_client(self):
        code, host, out = self.setup(["--yes", "--ngram16", "yes"])
        pips = [c for c in host.runner.calls if c[1:3] == ["-m", "pip"]]
        self.assertIn(str(self.repo / "requirements-cpu.txt"), sum(pips, []))
        self.assertIn("huggingface_hub", sum(pips, []))

    def test_build_line_names_the_jobs_the_time_and_the_memory_rule(self):
        for argv, words in (([], ("1 compile job", "ROCm 10.2+ compiler")), (["--jobs", "8"], ("8 compile jobs", "memory"))):
            with self.subTest(argv=argv):
                self.repo = self.fresh_repo(f"jobs{len(argv)}")
                code, host, out = self.setup(["--yes", *argv])
                self.assertEqual(code, 0, out)
                for w in words:
                    self.assertIn(w, out)
                self.assertIn("Building with", out)   # a test tool finds a source build by this text

    def test_make_drift_error_retries_with_split_check_off(self):
        host = wire(self.t)
        host.runner.make_output = "error: argument facts drift\n"
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 0, out)
        makes = [c for c in host.runner.calls if Path(c[0]).name == "make"]
        self.assertEqual(len(makes), 2)
        self.assertIn("SPLIT=0", makes[1])

    def test_other_build_error_stops_with_the_log_path(self):
        host = wire(self.t, runner=FakeRunner(fail=("make",)))
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 1)
        self.assertIn("build.log", out)
        self.assertEqual(host.runner.spawned, [])

    def test_resume_after_a_stopped_download_skips_the_done_steps(self):
        host = wire(self.t, runner=FakeRunner(fail=("download",)))
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 1)
        self.assertIn("download", out)
        state = json.loads((self.repo / ".crucible/setup-state.json").read_text())
        self.assertEqual(state["steps"]["build"]["status"], "done")
        self.assertNotEqual(state["steps"]["download"]["status"], "done")
        host.runner.calls.clear()
        host.runner.pulls.clear()
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 0, out)
        self.assertFalse([c for c in host.runner.calls if Path(c[0]).name == "make"])
        self.assertTrue(host.runner.pulls)
        self.assertIn("Resuming", out)

    def test_second_run_with_everything_done_only_checks_and_starts(self):
        self.setup(["--yes", "--smoke"])
        host = wire(self.t)
        host.runner.calls.clear()
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 0, out)
        self.assertFalse(host.runner.pulls)
        self.assertFalse([c for c in host.runner.calls if c[1:3] == ["-m", "venv"]])

    def test_small_gtt_stops_before_the_download_and_still_builds(self):
        # item 10: a machine check that the pack does not need runs BEFORE the 107 GB download, and a failure stops it
        code, host, out = self.setup(["--yes"], gtt=60_000_000_000)
        self.assertEqual(code, 1)
        self.assertIn(GTT_LINE, out)
        self.assertFalse(host.runner.pulls, out)
        self.assertTrue([c for c in host.runner.calls if Path(c[0]).name == "make"])
        self.assertEqual(host.runner.spawned, [])
        self.assertIn("never restarts", out)
        self.assertIn("--download-anyway", out)

    def test_download_anyway_downloads_on_a_machine_that_fails_a_check(self):
        code, host, out = self.setup(["--yes", "--download-anyway"], gtt=60_000_000_000)
        self.assertEqual(code, 1)
        self.assertTrue(host.runner.pulls, out)
        self.assertEqual(host.runner.spawned, [])

    def test_missing_rocm_blocks_the_build_and_the_download(self):
        code, host, out = self.setup(["--yes"], rocm=False, hipcc=False)
        self.assertEqual(code, 1)
        self.assertFalse(host.runner.pulls)
        self.assertFalse([c for c in host.runner.calls if Path(c[0]).name == "make"])
        self.assertIn("10.2+", out)

    def test_each_machine_check_that_cannot_wait_stops_the_download(self):
        host = wire(self.t)
        host.runner.gfx = "gfx1100"
        # memory is not here: since v0.37.3 (rel-0373, "warn about memory pressure") a small memory is a warning, not a stop
        cases = {"gpu-arch": dict(host=host),
                 "gpu-access": dict(deny=("dev/kfd",), groups=("users",)), "python": dict(py=(3, 11, 0))}
        for check, machine in cases.items():
            with self.subTest(check=check):
                repo = self.repo
                self.repo = self.fresh_repo(check)
                try:
                    code, h, out = self.setup(["--yes"], **machine)
                finally:
                    self.repo = repo
                self.assertEqual(code, 1, out)
                self.assertFalse(h.runner.pulls, out)
                self.assertIn(check, out)

    def test_a_busy_gpu_or_port_does_not_stop_the_download(self):
        # these pass when the other program stops: the download may go on, the start waits (stage 1 keeps the gpu-free fail)
        for machine in (dict(gtt_used=90_000_000_000), dict(busy_ports=(8790,))):
            with self.subTest(machine=machine):
                repo = self.repo
                self.repo = self.fresh_repo(next(iter(machine)))
                try:
                    # its own Hugging Face cache: the first case downloads the pack
                    code, h, out = self.setup(["--yes"], env={"HF_HUB_CACHE": str(self.t / next(iter(machine)) / "hub")}, **machine)
                finally:
                    self.repo = repo
                self.assertTrue(h.runner.pulls, out)
                self.assertEqual(h.runner.spawned, [], out)

    def test_interactive_run_asks_before_the_download_when_a_check_fails(self):
        for answer, downloads in (("", False), ("n", False), ("y", True)):
            with self.subTest(answer=answer):
                repo = self.repo
                self.repo = self.fresh_repo(f"ask-{answer or 'enter'}")
                prompt = KeyedPrompt({"anyway": answer, "Apply this change": "no"})
                host = wire(self.t, prompt=prompt, gtt=60_000_000_000)
                host.is_tty = True
                try:
                    code, h, out = self.setup(["--pack", "4.05", "--service", "no"], host=host)
                finally:
                    self.repo = repo
                self.assertTrue(any("anyway" in q for q in prompt.asked), prompt.asked)
                self.assertEqual(bool(h.runner.pulls), downloads, out)

    def test_dry_run_says_that_setup_stops_before_the_download(self):
        code, host, out = self.setup(["--yes", "--dry-run"], gtt=60_000_000_000)
        self.assertEqual(code, 0)
        self.assertIn("stops before the download", out)
        code, host, out = self.setup(["--yes", "--dry-run"])
        self.assertNotIn("stops before the download", out)

    def test_no_question_and_no_stop_when_the_pack_is_on_the_disk(self):
        code, host, out = self.setup(["--yes"])
        self.assertEqual(code, 0, out)
        code, host, out = self.setup(["--yes"], gtt=60_000_000_000)
        self.assertEqual(code, 1)
        self.assertNotIn("--download-anyway", out)

    def test_small_disk_blocks_the_download(self):
        code, host, out = self.setup(["--yes"], free=20_000_000_000)
        self.assertEqual(code, 1)
        self.assertFalse(host.runner.pulls)

    def test_busy_gpu_stops_before_the_start(self):
        code, host, out = self.setup(["--yes"], gtt_used=90_000_000_000)
        self.assertEqual(code, 1)
        self.assertEqual(host.runner.spawned, [])
        self.assertIn("another program", out)
        self.assertIn("Crucible does not stop other programs.", out)

    def test_dry_run_prints_the_plan_and_runs_nothing(self):
        code, host, out = self.setup(["--yes", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(host.runner.spawned, [])
        self.assertEqual([c for c in host.runner.calls if Path(c[0]).name in ("crucible", "make")], [])
        self.assertFalse((self.repo / ".venv").exists())
        for step in ("build", "download", "config", "start", "test"):
            self.assertIn(step, out)

    def test_smoke_stops_the_server_after_the_test_request(self):
        code, host, out = self.setup(["--yes", "--smoke"])
        self.assertEqual(code, 0, out)
        self.assertEqual(len(host.runner.terminated), 1)
        self.assertEqual(host.runner.live, set())
        self.assertIn("first token", out)

    def test_server_that_dies_at_start_is_reported_with_the_log_tail(self):
        host = wire(self.t)
        host.runner.server_dies = True
        code, host, out = self.setup(["--yes"], host=host)
        self.assertEqual(code, 1)
        self.assertIn("server.log", out)

    def test_timeline_records_each_step(self):
        self.setup(["--yes"])
        state = json.loads((self.repo / ".crucible/setup-state.json").read_text())
        for step in ("check", "build", "download", "config", "start", "test"):
            self.assertIn("seconds", state["steps"][step], step)

    def test_start_does_not_start_a_second_server(self):
        self.setup(["--yes"])
        host = wire(self.t)
        host.runner.live = {40001}
        code = cli.main(["start"], host=host, repo=self.repo)
        self.assertEqual(code, 0)
        self.assertEqual(host.runner.spawned, [])

    def test_stop_ends_only_the_recorded_process(self):
        self.setup(["--yes"])
        host = wire(self.t)
        host.runner.live = {40001}
        self.assertEqual(cli.main(["stop"], host=host, repo=self.repo), 0)
        self.assertEqual(host.runner.terminated, [40001])


class SafetyTest(Base):
    def test_no_command_in_a_full_run_uses_root_tools(self):
        for argv in (["--yes"], ["--yes", "--pack", "3.05"], ["--yes", "--smoke"]):
            code, host, out = self.setup(argv)
            for call in host.runner.calls:
                self.assertNotIn(Path(call[0]).name, files.FORBIDDEN_COMMANDS)

    def test_the_real_runner_refuses_sudo(self):
        from crucible_cli import runner
        for name in ("sudo", "/usr/bin/sudo", "doas", "pkexec", "su"):
            with self.assertRaises(runner.Forbidden):
                runner.Runner().run([name, "true"])
            with self.assertRaises(runner.Forbidden):
                runner.Runner().spawn([name, "true"])

    def test_the_real_runner_refuses_a_shell_string_and_a_shell(self):
        from crucible_cli import runner
        with self.assertRaises(runner.Forbidden):
            runner.Runner().run("make")
        with self.assertRaises(runner.Forbidden):
            runner.Runner().run(["sh", "-c", "sudo true"])

    def test_the_sandbox_refuses_boot_files_and_paths_outside_its_roots(self):
        box = files.Sandbox([self.t / "a", self.t / "b"])
        box.write_text(self.t / "a/x.txt", "ok")
        for bad in ("/boot/loader/entries/arch.conf", "/etc/default/grub", "/etc/kernel/cmdline",
                    str(self.t / "c/x.txt"), str(self.t / "a/../c/x.txt")):
            with self.assertRaises(files.OutsideRoots, msg=bad):
                box.write_text(Path(bad), "x")

    def test_the_sandbox_refuses_a_symlink_that_leaves_its_roots(self):
        (self.t / "a").mkdir()
        (self.t / "out").mkdir()
        (self.t / "a/link").symlink_to(self.t / "out")
        box = files.Sandbox([self.t / "a"])
        with self.assertRaises(files.OutsideRoots):
            box.write_text(self.t / "a/link/x.txt", "x")

    def test_a_full_run_writes_only_inside_the_repo_and_the_state_dir(self):
        host = wire(self.t)
        before = {p for p in self.t.rglob("*")}
        machine = self.t / "machine"
        sd = self.t / "home/states"
        hub = self.t / "home/.cache/huggingface/hub"  # crucible pull writes here
        self.setup(["--yes", "--state-dir", str(sd)], host=host)
        new = {p for p in self.t.rglob("*")} - before
        for p in new:
            if machine in p.parents:
                continue
            ok = any(root == p or root in p.parents for root in (self.repo, sd)) or hub == p or hub in p.parents or p in hub.parents
            self.assertTrue(ok, f"wrote outside the repo, the state folder and the Hugging Face cache: {p}")

    def test_source_never_calls_sudo_or_names_a_boot_file_for_writing(self):
        src = ROOT / "tools/crucible_cli"
        for path in list(src.glob("*.py")) + [ROOT / "crucible"]:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                    if path.name != "runner.py":
                        self.assertNotIn(name, {"system", "popen", "Popen", "call", "check_call", "check_output",
                                                "run_command", "execv", "execvp", "spawnl"}, f"{path.name}:{node.lineno}")
                    recv = getattr(f, "value", None) if isinstance(f, ast.Attribute) else None
                    via_box = (getattr(recv, "id", "") == "box") or (getattr(recv, "attr", "") == "box")
                    # box = a files.Sandbox. keyfile.py makes the API key file with O_EXCL and O_NOFOLLOW (a Sandbox
                    # cannot do that); steps.step_config calls box.check on the path first. diskmeasure.py makes its one
                    # measure file with O_EXCL next to the state folder and removes only that file. private_dir.py (the
                    # walk of Sandbox.mkdir_private, after box.check) changes the mode only of a folder of this user that
                    # it opened: fchmod of its fd, or chmod of /proc/self/fd/N when the folder has no read bit.
                    if path.name not in ("files.py", "keyfile.py", "diskmeasure.py", "private_dir.py") and not via_box:
                        self.assertNotIn(name, {"write_text", "write_bytes", "unlink", "rmtree", "rename",
                                                "chmod", "symlink_to", "copyfile", "copy2", "move", "truncate"},
                                         f"{path.name}:{node.lineno} writes outside the sandbox helper")
                        if name == "replace" and isinstance(f, ast.Attribute) and getattr(f.value, "id", "") == "os":
                            self.fail(f"{path.name}:{node.lineno} os.replace outside the sandbox helper")
                        if name == "open" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                            self.assertNotRegex(str(node.args[1].value), "[wax+]", f"{path.name}:{node.lineno}")

    def test_source_uses_only_the_standard_library(self):
        std = set(sys.stdlib_module_names)
        local = {p.stem for p in (ROOT / "tools/crucible_cli").glob("*.py")} | {"crucible_cli"}
        for path in list((ROOT / "tools/crucible_cli").glob("*.py")) + [ROOT / "crucible"]:
            for node in ast.walk(ast.parse(path.read_text())):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    mods = [node.module]
                for mod in mods:
                    top = mod.split(".")[0]
                    self.assertTrue(top in std or top in local, f"{path.name} imports {mod}")

    def test_the_launcher_runs_help_and_is_executable(self):
        launcher = ROOT / "crucible"
        self.assertTrue(os.access(launcher, os.X_OK))
        proc = subprocess.run([sys.executable, str(launcher), "--help"], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for word in ("setup", "doctor", "start", "stop"):
            self.assertIn(word, proc.stdout)

    def test_launcher_doctor_runs_against_the_real_host_without_a_traceback(self):
        proc = subprocess.run([sys.executable, str(ROOT / "crucible"), "doctor", "--no-disk-check"], capture_output=True, text=True,
                              timeout=120, env={**os.environ, "HOME": str(self.t)})
        self.assertIn(proc.returncode, (0, 1), proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertRegex(proc.stdout, r"(?m)^(PASS|FAIL|WARN|SKIP) +python")


class OwnHeadHookTest(Base):
    """Part 5 hook: the server command uses the user's own draft head only when its record exists and sits outside the repo."""

    def _settings(self):
        host = wire(self.t)
        s = self.settings(host)
        return s

    def test_default_has_no_sidecar_variable_and_the_dir_is_outside_the_repo(self):
        s = self._settings()
        self.assertNotIn("CRUCIBLE_MTP_SIDECAR", launch.server_command(s, "py")[0])
        self.assertEqual(s.own_head_dir, self.t / "home/.local/share/crucible/own-head")

    def test_xdg_data_home_moves_the_dir(self):
        host = wire(self.t)
        host.env = {**host.env, "XDG_DATA_HOME": str(self.t / "xdg")}
        self.assertEqual(self.settings(host).own_head_dir, self.t / "xdg/crucible/own-head")

    def _install(self, s, name="head-abc123def456.safetensors", **extra):
        (s.own_head_dir / "heads").mkdir(parents=True, exist_ok=True)
        side = s.own_head_dir / "heads" / name
        side.write_text("x")
        (s.own_head_dir / "head.json").write_text(json.dumps({"active": name, "previous": [], **extra}))
        return side

    def test_active_head_sets_the_sidecar(self):
        s = self._settings()
        side = self._install(s)
        self.assertEqual(launch.server_command(s, "py")[0]["CRUCIBLE_MTP_SIDECAR"], str(side))

    def test_null_missing_odd_or_git_tree_heads_are_ignored(self):
        s = self._settings()
        s.own_head_dir.mkdir(parents=True)
        rec = s.own_head_dir / "head.json"
        self.assertEqual(launch.own_head_env(s), {})   # no record: the parent variable is left alone
        for text in (json.dumps({"active": None, "previous": []}), json.dumps({"active": "head-1.safetensors"}),
                     json.dumps({"active": "../x"}), json.dumps({"active": "/etc/passwd"}), "not json",
                     json.dumps({"sidecar": "/tmp/x"})):
            rec.write_text(text)
            self.assertIsNone(launch.server_command(s, "py")[0]["CRUCIBLE_MTP_SIDECAR"], text)   # None = unset
        s.own_head_dir = self.repo / "own-head"   # a folder inside a git tree
        (self.repo / ".git").mkdir(exist_ok=True)
        self._install(s)
        self.assertIsNone(launch.server_command(s, "py")[0]["CRUCIBLE_MTP_SIDECAR"])

    def test_stock_record_removes_an_inherited_variable_and_no_record_keeps_it(self):
        s = self._settings()
        parent = {"PATH": "/bin", "CRUCIBLE_MTP_SIDECAR": "/profile/head"}
        self.assertEqual(launch.process_env(parent, launch.server_command(s, "py")[0])["CRUCIBLE_MTP_SIDECAR"], "/profile/head")
        s.own_head_dir.mkdir(parents=True)
        (s.own_head_dir / "head.json").write_text(json.dumps({"active": None, "previous": []}))
        self.assertNotIn("CRUCIBLE_MTP_SIDECAR", launch.process_env(parent, launch.server_command(s, "py")[0]))

    def test_serve_script_reads_the_head_at_each_start(self):
        host = wire(self.t)
        self.setup(["--yes"], host=host)
        script = self.repo / ".crucible/serve.sh"
        text = script.read_text()
        self.assertNotIn("CRUCIBLE_MTP_SIDECAR=/", text)
        self.assertIn("head_word", text)
        s = self.settings(host)
        head_part = text.split("exec env")[0].split("\n", 3)[3]   # the lines after "cd"
        head_part = head_part.replace(str(self.repo / ".venv/bin/python"), sys.executable).replace(str(self.repo / "tools"), str(ROOT / "tools"))

        def run(parent):
            out = subprocess.run(["sh", "-c", head_part + 'echo "${CRUCIBLE_MTP_SIDECAR-unset}"'], capture_output=True,
                                 text=True, env={"PATH": os.environ["PATH"], **parent})
            return out.stdout.strip(), out.stderr

        profile = {"CRUCIBLE_MTP_SIDECAR": "/profile/head"}
        self.assertEqual(run(profile)[0], "/profile/head")            # no record: a profile value stays
        side = self._install(s)                                      # installed after setup
        self.assertEqual(run(profile), (str(side), ""))
        (s.own_head_dir / "head.json").write_text(json.dumps({"active": None, "previous": [str(side.name)]}))
        self.assertEqual(run(profile)[0], "unset")                   # explicit stock removes it

    def test_yes_never_turns_on_capture_or_training(self):
        code, host, out = self.setup(["--yes"])
        argv = host.runner.spawned[0]["argv"]
        self.assertNotIn("--draft-capture", argv)
        self.assertFalse((self.t / "home/.local/share/crucible").exists())


class RealServicesTest(Base):
    """The real Runner and Http against local stand-ins: a tiny HTTP server and short child processes."""

    def test_http_get_and_streaming_chat_against_a_local_server(self):
        import http.server
        import threading
        from crucible_cli.http import Http

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ({"reasoning_content": "hm"}, {"content": "Hel"}, {"content": "lo"}):
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": piece}]}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        self.assertEqual(Http().get(base + "/health")[0], 200)
        self.assertEqual(Http().get(base + "/nope")[0], 404)
        res = Http().chat_stream(base + "/v1/chat/completions", {"stream": True})
        self.assertTrue(res["ok"])
        self.assertEqual((res["text"], res["tokens"]), ("Hello", 3))
        self.assertIsNotNone(res["first_token_s"])
        self.assertEqual(Http().get("http://127.0.0.1:9/health")[0], 0)

    def test_runner_runs_a_program_logs_its_output_and_returns_the_code(self):
        from crucible_cli import runner
        box = files.Sandbox([self.t / "w"])
        with box.open_log(self.t / "w/x.log") as log:
            res = runner.Runner().run([sys.executable, "-c", "print('a'); import sys; print('b', file=sys.stderr); sys.exit(3)"], log=log)
        self.assertEqual(res.rc, 3)
        self.assertEqual(sorted(res.out.split()), ["a", "b"])
        self.assertEqual(sorted((self.t / "w/x.log").read_text().split()), ["a", "b"])
        self.assertEqual(runner.Runner().run(["/no/such/program"]).rc, 127)

    def test_runner_stops_only_a_crucible_server_process(self):
        from crucible_cli import runner
        r = runner.Runner()
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(other.kill)
        self.assertFalse(r.alive(other.pid))          # not a server: never signalled
        self.assertFalse(r.terminate(other.pid, wait_s=1))
        self.assertIsNone(other.poll())
        srv = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "server"])
        self.addCleanup(srv.kill)
        for _ in range(50):  # the command line shows up a moment after the fork
            if r.alive(srv.pid):
                break
            time.sleep(0.1)
        self.assertTrue(r.alive(srv.pid))
        self.assertTrue(r.terminate(srv.pid, wait_s=10))
        srv.wait(timeout=10)
        self.assertFalse(r.alive(srv.pid))


class RealServerFlagsTest(Base):
    def test_the_real_server_accepts_every_flag_that_setup_writes(self):
        """The server parses its options and checks the state folder before it loads a model.
        A missing checkpoint then stops it. A bad flag would stop it earlier, with exit code 2."""
        home = self.t / "home"
        home.mkdir(exist_ok=True)
        for pack in ("4.05", "3.05"):
            s = settings_mod.Settings(repo=ROOT, pack=pack, models_dir=self.t / "none", state_dir=home / "states")
            env, argv = launch.server_command(s, sys.executable)
            proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=120,
                                  env={**launch.process_env(os.environ, env), "HOME": str(home), "CRUCIBLE_NO_UPDATE_CHECK": "1"})
            self.assertNotEqual(proc.returncode, 2, proc.stderr[-400:])
            self.assertNotIn("unrecognized arguments", proc.stderr)
            self.assertNotIn("must be inside", proc.stderr)


class PackTest(unittest.TestCase):
    def test_pack_table_matches_the_quick_start(self):
        self.assertEqual(packs.PACKS["4.05"].revision, "4.05bpw_h6_ng6")
        self.assertEqual(packs.PACKS["3.05"].revision, "3.05bpw_h5_ng5")
        self.assertEqual(packs.PACKS["4.18"].revision, "4.18bpw_h6_ng8")
        self.assertEqual(packs.PACKS["4.18"].folder, "Qwen3.8-Flash-Next-exl3-4.18bpw_h6_ng8")
        # HF tree of 4.18bpw_h6_ng8 at 9796a106f998afbeb1cfd9adca0cdf057c7eae00 (Nov 14, 2026): 26 files, 122.0 GB.
        self.assertEqual(packs.PACKS["4.18"].download_gb, 122)
        self.assertGreater(packs.PACKS["4.18"].disk_gb, packs.PACKS["4.18"].download_gb)
        self.assertEqual(packs.DEFAULT, "4.05")
        text = (ROOT / "docs/QUICKSTART.md").read_text()
        for p in packs.PACKS.values():
            self.assertIn(p.revision, text)
        self.assertIn(packs.REPO, text)

    def test_launch_flags_match_the_quickstart_guide_words(self):
        env, argv = launch.server_command(settings_mod.Settings(
            repo=Path("/r"), pack="4.05", models_dir=Path("/m"), state_dir=Path("/h/s")), "py")
        self.assertEqual(env, dict(measured.ENV))   # the pinned words are in tests/test_service_config.py
        self.assertEqual(argv[:2], ["/r/build/crucible", "serve"])


class SetupStorageTest(Base):
    def setUp(self):
        super().setUp()
        self.host = wire(self.t)
        self.folder = self.host.home / ".cache/crucible/states"

    def test_new_folder_uses_the_nearest_existing_parent_and_the_partition_queue(self):
        self.folder.parent.mkdir(parents=True)
        stat = self.host.path_stat
        probes = []

        def path_stat(path):
            probes.append(path)
            return stat(path)

        self.host.path_stat = path_stat
        self.assertEqual(self.settings(self.host).state_dir, self.folder)
        self.assertEqual(probes, [self.folder, self.folder.parent])
        self.assertFalse(self.folder.exists())

    def test_existing_state_mount_overrides_the_home_disk(self):
        self.folder.mkdir(parents=True)
        stat = self.host.path_stat
        state_disk(self.host, "pci0000:00/ata1/host1/block/sda", "", device=(8, 0), rotational="1")
        with (self.host.proc / "self/mountinfo").open("a") as f:
            f.write("26 1 259:2 / / rw - ext4 /dev/nvme0n1p2 rw\n")
        hdd = self.host.path_stat
        self.host.path_stat = lambda path: hdd(path) if path == self.folder else stat(path)
        self.assertIsNone(self.settings(self.host).state_dir)

    def test_local_unpartitioned_sata_ssd_is_eligible(self):
        state_disk(self.host, "pci0000:00/ata1/host1/block/sda", "", device=(8, 0), fs="xfs")
        self.assertEqual(self.settings(self.host).state_dir, self.folder)

    def test_btrfs_anonymous_device_and_nvme_multipath_ssd_are_eligible(self):
        # Btrfs subvolumes use anonymous st_dev (0:25) with backing /dev/nvme0n1p2 in mountinfo.
        state_disk(self.host, fs="btrfs", device=(0, 25))
        (self.host.sysfs / "dev/block/0:25").unlink()
        cls = self.host.sysfs / "class/block"
        cls.mkdir(parents=True, exist_ok=True)
        part = self.host.sysfs / "devices/pci0000:00/0000:01:00.0/nvme/nvme0/nvme0n1/nvme0n1p2"
        (cls / "nvme0n1p2").symlink_to(part)
        self.assertEqual(self.settings(self.host).state_dir, self.folder)
        (self.host.sysfs / "block/nvme0n1/queue/rotational").write_text("1\n")
        self.assertIsNone(self.settings(self.host).state_dir)

        # Native Linux NVMe multipath (devices/virtual/nvme-subsystem/nvme-subsys0/nvme0n1) backed by PCIe controller.
        state_disk(self.host, "virtual/nvme-subsystem/nvme-subsys0/nvme0n1", "", device=(259, 5))
        ctrl = self.host.sysfs / "devices/pci0000:00/0000:02:00.0/nvme/nvme0"
        ctrl.mkdir(parents=True, exist_ok=True)
        (self.host.sysfs / "devices/virtual/nvme-subsystem/nvme-subsys0/nvme0").symlink_to(ctrl)
        self.assertEqual(self.settings(self.host).state_dir, self.folder)

        # NVMe multipath backed by nvme-fabrics must be rejected.
        state_disk(self.host, "virtual/nvme-subsystem/nvme-subsys1/nvme1n1", "", device=(259, 6))
        fab = self.host.sysfs / "devices/virtual/nvme-fabrics/ctl/nvme1"
        fab.mkdir(parents=True, exist_ok=True)
        (self.host.sysfs / "devices/virtual/nvme-subsystem/nvme-subsys1/nvme1").symlink_to(fab)
        self.assertIsNone(self.settings(self.host).state_dir)

    def test_network_memory_virtual_and_unknown_filesystems_are_not_eligible(self):
        for fs in ("nfs", "nfs4", "cifs", "smb3", "tmpfs", "overlay", "fuse.sshfs", "unknown"):
            with self.subTest(fs=fs):
                state_disk(self.host, fs=fs)
                self.assertIsNone(self.settings(self.host).state_dir)

    def test_a_nonrotating_virtual_or_unknown_block_device_is_not_an_ssd(self):
        for disk in ("virtual/block/loop0", "virtual/block/dm-0", "virtual/block/nbd0", "virtual/block/zram0",
                     "virtual/nvme-fabrics/ctl/nvme0/nvme0n1", "pci0000:00/virtio0/block/vda", "pci0000:00/unknown"):
            with self.subTest(disk=disk):
                state_disk(self.host, disk, "")
                self.assertIsNone(self.settings(self.host).state_dir)

    def test_an_unknown_disk_never_gets_the_default(self):
        queue = self.host.sysfs / "block/nvme0n1/queue/rotational"
        for value in ("1", "", "00", "unknown"):
            with self.subTest(value=value):
                queue.write_text(value)
                self.assertIsNone(self.settings(self.host).state_dir)
        for path in (queue, self.host.sysfs / "dev/block/259:2", self.host.proc / "self/mountinfo"):
            with self.subTest(missing=path):
                state_disk(self.host)
                path.unlink()
                self.assertIsNone(self.settings(self.host).state_dir)
        state_disk(self.host)
        self.host.platform = "darwin"
        self.assertIsNone(self.settings(self.host).state_dir)

    def test_a_stat_error_does_not_fall_back_to_the_parent_disk(self):
        stat = self.host.path_stat

        def denied(path):
            if path == self.folder:
                raise PermissionError
            return stat(path)

        self.host.path_stat = denied
        self.assertIsNone(self.settings(self.host).state_dir)

    def test_setup_describes_the_default_and_the_reason_for_memory_only(self):
        import contextlib
        import io
        help_text = io.StringIO()
        with contextlib.redirect_stdout(help_text), self.assertRaises(SystemExit):
            cli.parser().parse_args(["setup", "--help"])
        self.assertIn("local SSD", " ".join(help_text.getvalue().split()))
        state_disk(self.host, rotational="1")
        code, host, out = self.setup(["--yes", "--dry-run"], host=self.host)
        self.assertEqual(code, 0, out)
        self.assertIn("no local SSD detected for the default folder", out)
        self.assertNotIn("state writes:", out)

    def test_an_invalid_explicit_folder_does_not_recommend_an_unchecked_default(self):
        state_disk(self.host, rotational="1")
        code, _, out = self.setup(["--yes", "--state-dir", "/usr/crucible-states"], host=self.host)
        self.assertEqual(code, 2, out)
        self.assertNotIn("~/.cache/crucible/states", out)
        self.assertIn("--no-state-dir", out)

    def test_setup_yes_keeps_states_in_memory_without_measuring_an_hdd(self):
        state_disk(self.host, rotational="1")
        self.host.disk_measure = lambda *_: self.fail("setup measured an HDD")
        code, host, out = self.setup(["--yes"], host=self.host)
        self.assertEqual(code, 0, out)
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertNotIn("state writes:", out)
        self.assertFalse(self.folder.exists())
        self.assertIsNone(settings_mod.load_saved(self.repo)["state_dir"])
        # A later run on an SSD keeps the saved choice. It must not report a new, failed disk check.
        code, _, out = self.setup(["--yes", "--dry-run"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("no local SSD detected", out)
        self.assertNotIn("state writes:", out)

    def test_interactive_setup_offers_none_but_keeps_an_explicit_folder(self):
        state_disk(self.host, fs="tmpfs")
        defaults = []

        def prompt(question, default):
            if question.startswith("Folder for the conversation cache"):
                defaults.append(default)
                return str(self.folder)
            return default

        self.host.prompt = prompt
        self.host.is_tty = True
        code, host, out = self.setup(["--pack", "4.05"], host=self.host)
        self.assertEqual(code, 0, out)
        self.assertEqual(defaults, ["none"])
        self.assertIn(str(self.folder), host.runner.spawned[0]["argv"])
        self.assertEqual(self.settings(self.host).state_dir, self.folder)

    def test_explicit_state_flags_win_without_device_information(self):
        (self.host.proc / "self/mountinfo").unlink()
        self.assertEqual(self.settings(self.host, state_dir=self.folder).state_dir, self.folder)
        self.assertIsNone(self.settings(self.host, no_state_dir=True).state_dir)


class YarnStateDirTest(Base):
    """Issue 17: a context above 262,144 tokens (YaRN) keeps the conversation states in memory in this version. Setup
    refuses an explicit --state-dir with it, and says why a saved or default state folder is off."""

    REASON = "conversation cache: in memory only (no state folder: contexts above 262,144 tokens keep states in memory)"

    def test_an_explicit_state_dir_with_a_yarn_context_is_refused_before_any_change(self):
        sd = self.t / "home/states"
        for argv in (["--streams", "1", "--ctx", "524288"], ["--layout", "long"], ["--layout", "two-long"]):
            with self.subTest(argv=argv):
                host = wire(self.t)
                with self.assertRaises(SystemExit) as stop:
                    self.setup(["--yes", "--state-dir", str(sd), *argv], host=host)
                out = "\n".join(host.lines)
                self.assertEqual(stop.exception.code, 2, out)
                self.assertIn(settings_mod.STATE_DIR_YARN_REFUSAL, host.lines)
                self.assertEqual(host.runner.calls, [])
                self.assertEqual(host.runner.spawned, [])
                self.assertFalse(sd.exists())
                self.assertFalse((self.repo / ".crucible/config.json").exists())

    def test_an_explicit_state_dir_with_a_plain_context_is_kept(self):
        sd = self.t / "home/states"
        code, host, out = self.setup(["--yes", "--state-dir", str(sd), "--streams", "1", "--ctx", "262144"])
        self.assertEqual(code, 0, out)
        argv = host.runner.spawned[0]["argv"]
        self.assertEqual(argv[argv.index("--state-dir") + 1], str(sd))

    def test_a_default_state_folder_with_a_yarn_layout_is_off_and_setup_and_status_say_why(self):
        code, host, out = self.setup(["--yes", "--layout", "long"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertIn(self.REASON, out)
        host = wire(self.t)
        self.assertEqual(cli.main(["status"], host=host, repo=self.repo), 0)
        self.assertIn(self.REASON, host.lines)
        s = self.settings(wire(self.t))
        self.assertIn("(no state folder: contexts above 262,144 tokens keep states in memory)", settings_mod.stop_note(s))
        row = {r.id: r for r in doctor.run_checks(wire(self.t), s)}["state-dir"]
        self.assertEqual(row.detail, "the conversation cache stays in memory (contexts above 262,144 tokens keep states in memory)")

    def test_the_dry_run_of_setup_with_a_yarn_layout_says_why(self):
        code, host, out = self.setup(["--yes", "--dry-run", "--layout", "long"])
        self.assertIn(self.REASON, out)

    def test_a_saved_state_folder_with_a_yarn_context_is_off_and_setup_says_why(self):
        sd = self.t / "home/states"
        self.assertEqual(self.setup(["--yes", "--state-dir", str(sd)])[0], 0)
        code, host, out = self.setup(["--yes", "--streams", "1", "--ctx", "524288"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertIn(self.REASON, out)

    def test_interactive_setup_with_a_yarn_layout_does_not_ask_for_a_state_folder(self):
        host = wire(self.t, prompt=FakePrompt())
        host.is_tty = True
        code, host, out = self.setup(["--layout", "long"], host=host)
        self.assertEqual(code, 0, out)
        self.assertNotIn("Folder for the conversation cache on the disk (type none to keep it in memory)", host.prompt.asked)
        self.assertIn(self.REASON, out)

    def test_interactive_setup_after_a_saved_no_state_dir_offers_none_as_the_default(self):
        # Issue 17 review L2: the folder question showed the text "None" as its default. The default is now "none",
        # the word that the question names, so Enter keeps the saved choice (the cache stays in memory).
        self.assertEqual(self.setup(["--yes", "--no-state-dir"])[0], 0)
        defaults = {}

        class Recorder(FakePrompt):
            def __call__(self, question, default=""):
                defaults[question] = default
                return super().__call__(question, default)

        host = wire(self.t, prompt=Recorder())
        host.is_tty = True
        code, host, out = self.setup([], host=host)
        self.assertEqual(code, 0, out)
        question = "Folder for the conversation cache on the disk (type none to keep it in memory)"
        self.assertEqual(defaults[question], "none")
        self.assertNotIn("None", defaults.values())
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertIs(json.loads((self.repo / ".crucible/config.json").read_text())["no_state_dir"], True)

    def test_no_state_dir_with_a_yarn_context_is_accepted_with_no_new_message(self):
        code, host, out = self.setup(["--yes", "--no-state-dir", "--layout", "long"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertNotIn(settings_mod.STATE_DIR_YARN_REFUSAL, out)
        self.assertNotIn("contexts above 262,144 tokens", out)

    def test_the_refusal_is_two_short_sentences_that_name_the_ways_out(self):
        text = settings_mod.STATE_DIR_YARN_REFUSAL
        sentences = [x for x in text.split(". ") if x]
        self.assertEqual(len(sentences), 2, text)
        for sentence in sentences:
            self.assertLessEqual(len(sentence.split()), 25, sentence)
        for words in ("262,144", "YaRN", "Remove --state-dir", "--layout default", "--ctx 262144"):
            self.assertIn(words, text)
        self.assertNotIn("\u2014", text)

    def test_doctor_with_state_dir_and_a_saved_yarn_context_gives_the_same_refusal(self):
        self.assertEqual(self.setup(["--yes", "--layout", "long"])[0], 0)
        host = wire(self.t)
        with self.assertRaises(SystemExit) as stop:
            cli.main(["doctor", "--state-dir", str(self.t / "home/states")], host=host, repo=self.repo)
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual(host.lines, [settings_mod.STATE_DIR_YARN_REFUSAL])

    def plain_lines(self):
        host = wire(self.t)
        self.assertEqual(cli.main(["status"], host=host, repo=self.repo), 0)
        s = self.settings(wire(self.t))
        row = {r.id: r for r in doctor.run_checks(wire(self.t), s)}["state-dir"]
        return host.lines, settings_mod.stop_note(s), row.detail

    def test_a_saved_no_state_dir_choice_with_yarn_gives_the_plain_line(self):
        # Review M1: --no-state-dir is the user's choice, so status, doctor and stop do not name YaRN as the cause.
        self.assertEqual(self.setup(["--yes", "--no-state-dir", "--layout", "long"])[0], 0)
        self.assertIs(json.loads((self.repo / ".crucible/config.json").read_text())["no_state_dir"], True)
        status, stop, row = self.plain_lines()
        self.assertIn("conversation cache: in memory only (no state folder)", status)
        self.assertEqual(stop, "The conversation cache is in memory only (no state folder), so it is lost.")
        self.assertEqual(row, "the conversation cache stays in memory (--no-state-dir)")

    def test_a_saved_no_state_dir_choice_stays_with_a_later_plain_layout(self):
        self.assertEqual(self.setup(["--yes", "--no-state-dir", "--layout", "long"])[0], 0)
        code, host, out = self.setup(["--yes", "--layout", "default"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--state-dir", host.runner.spawned[0]["argv"])
        self.assertIs(json.loads((self.repo / ".crucible/config.json").read_text())["no_state_dir"], True)

    def test_a_later_state_dir_with_a_plain_context_clears_the_choice(self):
        sd = self.t / "home/states"
        self.assertEqual(self.setup(["--yes", "--no-state-dir"])[0], 0)
        code, host, out = self.setup(["--yes", "--state-dir", str(sd)])
        self.assertEqual(code, 0, out)
        argv = host.runner.spawned[0]["argv"]
        self.assertEqual(argv[argv.index("--state-dir") + 1], str(sd))
        saved = json.loads((self.repo / ".crucible/config.json").read_text())
        self.assertEqual((saved["no_state_dir"], saved["state_dir"]), (False, str(sd)))
        self.assertIsNotNone(self.settings(wire(self.t)).state_dir)

    def test_an_old_config_without_the_choice_keeps_the_yarn_reason_and_gets_the_default_folder_back(self):
        # A config of v0.40.0 has no "no_state_dir" key: its saved "no folder" with a YaRN context came from YaRN
        # (settings.py, the saved "no folder" of a YaRN layout).
        self.assertEqual(self.setup(["--yes", "--layout", "long"])[0], 0)
        path = self.repo / ".crucible/config.json"
        saved = json.loads(path.read_text())
        saved.pop("no_state_dir", None)
        self.assertIsNone(saved["state_dir"])
        path.write_text(json.dumps(saved))
        status, stop, row = self.plain_lines()
        self.assertIn(self.REASON, status)
        self.assertIsNotNone(self.settings(wire(self.t), layout="default").state_dir)

    def test_the_plain_in_memory_wording_does_not_change(self):
        self.assertEqual(self.setup(["--yes", "--no-state-dir"])[0], 0)
        host = wire(self.t)
        self.assertEqual(cli.main(["status"], host=host, repo=self.repo), 0)
        self.assertIn("conversation cache: in memory only (no state folder)", host.lines)
        s = self.settings(wire(self.t))
        self.assertEqual(settings_mod.stop_note(s), "The conversation cache is in memory only (no state folder), so it is lost.")
        row = {r.id: r for r in doctor.run_checks(wire(self.t), s)}["state-dir"]
        self.assertEqual(row.detail, "the conversation cache stays in memory (--no-state-dir)")


if __name__ == "__main__":
    unittest.main()


class StepWordingTest(unittest.TestCase):
    def test_the_build_step_names_the_release_engine_and_the_source_build(self):
        # The default setup downloads the release engine; make runs only for --source-build.
        from crucible_cli import steps
        self.assertEqual(steps.WHAT["build"], "get the engine (the release engine, or a build with make)")


class RocmFixWordingTest(unittest.TestCase):
    def test_the_rocm_fix_names_the_compiler_for_a_source_build(self):
        line = doctor.ROCM_FIX.splitlines()[0]
        self.assertTrue(line.endswith("To build the engine from source, use ROCm 10.2+ (see docs/QUICKSTART.md)."), line)
        self.assertNotIn("7.2.4", doctor.ROCM_FIX)
        self.assertNotIn("for now", doctor.ROCM_FIX)


class StepBuildUnifiedBinaryTest(Base):
    def test_step_build_requires_both_engine_and_crucible_binaries(self):
        class EngineOnlyRunner(FakeRunner):
            def run(self, argv, cwd=None, env=None, log=None, echo=False):
                res = super().run(argv, cwd=cwd, env=env, log=log, echo=echo)
                if Path(str(argv[0])).name == "make":
                    (Path(cwd) / "build/crucible").unlink(missing_ok=True)
                return res

        host = wire(self.t, runner=EngineOnlyRunner())
        code = cli.main(["setup", *flash_next(["--yes", "--no-disk-check"], self.repo, host)], host=host, repo=self.repo)
        out = "\n".join(host.lines)
        self.assertEqual(code, 1, out)
        self.assertIn("build/crucible", out)
