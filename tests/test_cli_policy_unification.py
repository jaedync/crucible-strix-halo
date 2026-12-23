"""RED -> GREEN tests for unifying all 5 legacy Flash-Next CLI policy exceptions across all 7 model families.

Covers:
1. Unified server launch builder (launch.py) across all 7 families.
2. Unified --state-dir disk KV cache policy across all 5 paged-KV families (packs.py, settings.py, cli.py).
3. Unified HF cache storage for Flash-Next with read-only legacy models/<pack_folder> compatibility.
4. Unified ./crucible doctor SSD speed check (any state_dir OR NVMe Engram) and unified "the model" wording.
5. Unified --source-build plugin target selection across all 7 families (steps.py, Makefile).
"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from crucible_cli_fakes import (
    ROOT, FakeHttp, FakePrompt, FakeRunner, add_engine, hub_of, make_repo, make_snapshot, state_disk, wire,
)

from crucible_cli import cli, doctor, launch, measured, options, packs, steps  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402

GIB_KB = 1024 * 1024
MEM_128 = 125 * GIB_KB
GTT_128 = 133_000_000_000

ALL_SEVEN = ("nemochonk", "qwen4", "flash-next", "glm5", "deepseek", "inkling2", "muse-glimmer")
PAGED_FIVE = ("nemochonk", "qwen4", "flash-next", "glm5", "deepseek")
STATIC_TWO = ("inkling2", "muse-glimmer")
AUTO_FIT_FLAGS = ("--streams", "--ctx", "--prefill", "--conversation-cache-mib", "--host-reserve-mib")


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name).resolve()
        self.repo = make_repo(self.t)

    def host(self, **kw):
        kw.setdefault("mem_total_kb", MEM_128)
        kw.setdefault("gtt", GTT_128)
        return wire(self.t, **kw)

    def build(self, host=None, **kw):
        return settings_mod.build(self.repo, host or self.host(), **kw)


class UnifiedLaunchBuilderTest(Case):
    def test_no_separate_family_command_builder_exists(self):
        self.assertFalse(hasattr(launch, "_family_command"), "launch.py must use one unified server_command")

    def test_all_seven_families_delegate_uma_auto_fit_and_share_policy(self):
        add_engine(self.repo, *(packs.CATALOG_BY_ALIAS[a].family for a in ALL_SEVEN))
        for alias in ALL_SEVEN:
            with self.subTest(alias=alias):
                s = self.build(model=alias, no_state_dir=True)
                env, argv = launch.server_command(s)
                self.assertEqual(argv[:3], [str(self.repo / "build/crucible"), "serve", alias])
                for flag in AUTO_FIT_FLAGS:
                    self.assertNotIn(flag, argv, f"{alias} must delegate {flag} to crucible serve")
                for omitted in ("--clamp-max-tokens", "--max-body-mib", "--vision"):
                    self.assertNotIn(omitted, argv, f"{alias} relies on crucible serve default for {omitted}")
                self.assertIn("--default-thinking", argv)
                self.assertEqual(argv[argv.index("--default-thinking") + 1], "on")
                self.assertNotIn("--engine", argv)
                if alias == "flash-next":
                    for k, v in measured.ENV.items():
                        self.assertEqual(env[k], v)
                else:
                    self.assertEqual(env, {}, f"Flash-Next env must not leak to {alias}")

    def test_flash_next_abliterated_uses_cli_flag_never_env_var(self):
        add_engine(self.repo, "flashnext")
        for alias in ("flash-next", "flash-next-96g"):
            with self.subTest(alias=alias):
                s = self.build(model=alias, abliterated=True)
                env, argv = launch.server_command(s)
                self.assertNotIn("CRUCIBLE_ABLATE", env)
                self.assertNotIn("CRUCIBLE_ABLATE_MODE", env)
                self.assertIn("--ablate", argv)
                self.assertEqual(argv[argv.index("--ablate") + 1], str(s.ablation_file))
                script = launch.serve_script(s, "python3")
                self.assertNotIn("CRUCIBLE_ABLATE", script)
                self.assertIn(f"--ablate {s.ablation_file}", script)

    def test_flash_next_additive_overlays_stay_scoped(self):
        add_engine(self.repo, "flashnext")
        s = self.build(model="flash-next", ngram16=True, layout="long")
        env, argv = launch.server_command(s)
        self.assertEqual(env["CRUCIBLE_PLE_BF16"], str(s.ngram16_file))
        self.assertEqual(env["CRUCIBLE_PLE_HOST"], "1")
        self.assertEqual(argv[argv.index("--streams") + 1], "3")
        self.assertEqual(argv[argv.index("--ctx") + 1], "524288")
        self.assertEqual(argv[argv.index("--short-streams") + 1], "2")
        self.assertEqual(argv[argv.index("--short-ctx") + 1], "262144")
        # Legacy --engine only when explicitly non-plugin bundle
        _, legacy_argv = launch.server_command(s, is_plugin_bundle=False)
        self.assertIn("--engine", legacy_argv)
        self.assertEqual(legacy_argv[legacy_argv.index("--engine") + 1], str(s.engine))
        # Non-flashnext never gets --engine even if is_plugin_bundle=False
        _, q4_argv = launch.server_command(self.build(model="qwen4"), is_plugin_bundle=False)
        self.assertNotIn("--engine", q4_argv)


class UnifiedStateDirPolicyTest(Case):
    def test_catalog_paged_kv_and_nvme_engram_flags(self):
        for m in packs.CATALOG:
            expected_paged = m.family in ("nemochonk", "qwen4", "flashnext", "glm5next", "deepseekv41")
            expected_engram = m.family == "deepseekv41"
            self.assertIs(m.paged_kv, expected_paged, m.alias)
            self.assertIs(m.nvme_engram, expected_engram, m.alias)

    def test_all_five_paged_families_default_to_ssd_state_dir_and_static_two_do_not(self):
        for alias in PAGED_FIVE:
            with self.subTest(alias=alias):
                host = self.host()
                s = self.build(host, model=alias)
                self.assertEqual(s.state_dir, host.home / ".cache/crucible/states")
                _, argv = launch.server_command(s)
                self.assertIn("--state-dir", argv)
                self.assertEqual(argv[argv.index("--state-disk-gib") + 1], "200")
                # Non-SSD disables default state_dir
                state_disk(host, rotational="1")
                s_hdd = self.build(host, model=alias)
                self.assertIsNone(s_hdd.state_dir)
                self.assertTrue(s_hdd.state_off_ssd)
                # Explicit --no-state-dir disables state_dir even on SSD
                state_disk(host, rotational="0")
                s_off = self.build(host, model=alias, no_state_dir=True)
                self.assertIsNone(s_off.state_dir)
                # Explicit --state-dir, --state-disk-gib, --state-write-gib-day work identically
                custom = self.t / "home/custom-states"
                s_custom = self.build(host, model=alias, state_dir=custom, state_disk_gib=80, state_write_gib_day=120)
                _, c_argv = launch.server_command(s_custom)
                self.assertEqual(c_argv[c_argv.index("--state-dir") + 1], str(custom))
                self.assertEqual(c_argv[c_argv.index("--state-disk-gib") + 1], "80")
                self.assertEqual(c_argv[c_argv.index("--state-disk-write-gib-per-day") + 1], "120")

        for alias in STATIC_TWO:
            with self.subTest(alias=alias):
                s = self.build(model=alias)
                self.assertIsNone(s.state_dir)
                _, argv = launch.server_command(s)
                self.assertNotIn("--state-dir", argv)

    def test_interactive_setup_asks_state_dir_for_all_five_paged_families_only(self):
        add_engine(self.repo, *(packs.CATALOG_BY_ALIAS[a].family for a in ALL_SEVEN))
        question = "Folder for the conversation cache on the disk (type none to keep it in memory)"
        for alias in ALL_SEVEN:
            with self.subTest(alias=alias):
                prompt = FakePrompt()
                host = self.host(prompt=prompt)
                host.is_tty = True
                code = cli.main(["setup", "--dry-run", "--model", alias, "--service", "no"], host=host, repo=self.repo)
                self.assertEqual(code, 0, "\n".join(host.lines))
                if alias in PAGED_FIVE:
                    self.assertIn(question, prompt.asked)
                else:
                    self.assertNotIn(question, prompt.asked)

    def test_ledger_today_reads_paged_kv_pages_v1_ledger(self):
        sd = self.t / "states"
        (sd / "kv_pages_v1").mkdir(parents=True)
        today = time.strftime("%Y-%m-%d", time.localtime(1000.0))
        (sd / "kv_pages_v1/write-ledger").write_text(f"{today} 5000000000\n")
        self.assertEqual(settings_mod.ledger_today(sd, 1000.0), 5_000_000_000)


class UnifiedStorageAndLegacyCompatTest(Case):
    def test_fresh_flash_next_has_none_ckpt_before_pull_and_uses_hf_cache(self):
        add_engine(self.repo, "flashnext")
        host = self.host()
        s = self.build(host, model="flash-next")
        self.assertIsNone(s.ckpt)
        self.assertEqual(s.model_state()[0], "missing")
        code = cli.main(["setup", "--yes", "--model", "flash-next"], host=host, repo=self.repo)
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertEqual([p[0] for p in host.runner.pulls], ["flash-next"])
        cfg = json.loads((self.repo / ".crucible/config.json").read_text())
        self.assertIsNotNone(cfg["model_path"])
        self.assertIn("models--turboderp--Qwen3.8-Flash-Next-exl3/snapshots/", cfg["model_path"])
        self.assertFalse((self.repo / "models" / packs.PACKS["4.05"].folder).exists())

    def test_legacy_complete_models_pack_folder_detected_without_redownload(self):
        add_engine(self.repo, "flashnext")
        old = self.repo / "models" / packs.PACKS["4.05"].folder
        old.parent.mkdir(parents=True)
        make_snapshot(self.t / "src", "flash-next").rename(old)
        host = self.host()
        s = self.build(host, model="flash-next")
        self.assertEqual(s.ckpt, old)
        self.assertEqual(s.model_state()[0], "ok")
        code = cli.main(["setup", "--yes", "--model", "flash-next"], host=host, repo=self.repo)
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls, [], "existing legacy pack must not re-download 110 GB")
        self.assertIn(str(old), (self.repo / ".crucible/serve.sh").read_text())


class UnifiedDoctorDiskSpeedAndWordingTest(Case):
    def test_disk_speed_runs_for_all_paged_families_and_deepseek_without_state_dir(self):
        for alias in PAGED_FIVE:
            with self.subTest(alias=alias):
                (self.repo / ".crucible/disk-measure.json").unlink(missing_ok=True)
                measured_paths = []
                host = self.host()
                host.disk_measure = lambda p, n: (measured_paths.append(p), {"write_mbps": 2500, "read_mbps": 4500, "bytes": n})[1]
                s = self.build(host, model=alias)
                checks = {r.id: r for r in doctor.run_checks(host, s, measure=True)}
                self.assertEqual(checks["disk-speed"].status, "pass", f"{alias}: {checks['disk-speed']}")
                self.assertEqual(len(measured_paths), 1)

        # DeepSeek-V4.1 NVMe Engram MUST still run disk-speed even with --no-state-dir!
        (self.repo / ".crucible/disk-measure.json").unlink(missing_ok=True)
        measured_paths = []
        host = self.host()
        host.disk_measure = lambda p, n: (measured_paths.append(p), {"write_mbps": 2500, "read_mbps": 4500, "bytes": n})[1]
        s_ds = self.build(host, model="deepseek", no_state_dir=True)
        self.assertIsNone(s_ds.state_dir)
        checks = {r.id: r for r in doctor.run_checks(host, s_ds, measure=True)}
        self.assertIn("disk-speed", checks)
        self.assertEqual(checks["disk-speed"].status, "pass", checks["disk-speed"])
        self.assertEqual(len(measured_paths), 1)

        # Static-slot families without --state-dir skip disk-speed entirely
        for alias in STATIC_TWO:
            with self.subTest(static=alias):
                host = self.host()
                host.disk_measure = lambda *_: self.fail(f"must not measure disk for static-slot {alias}")
                checks = {r.id: r for r in doctor.run_checks(host, self.build(host, model=alias), measure=True)}
                self.assertNotIn("disk-speed", checks)

    def test_unified_model_wording_in_doctor_and_steps(self):
        host = self.host()
        s = self.build(host, model="flash-next")
        checks = {r.id: r for r in doctor.run_checks(host, s)}
        self.assertEqual(checks["disk-models"].title, "Disk space for the model")
        self.assertEqual(checks["pack"].title, "Model flash-next is complete")
        self.assertIn("Download the model anyway?", steps.ANYWAY_QUESTION)


class UnifiedSourceBuildTest(Case):
    def test_no_separate_family_build_method_exists(self):
        self.assertFalse(hasattr(steps.Setup, "_family_build"), "steps.py must use one unified step_build")

    def test_source_build_builds_server_and_family_plugin_for_all_seven_families(self):
        for alias in ALL_SEVEN:
            family = packs.CATALOG_BY_ALIAS[alias].family
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as tmp:
                repo = make_repo(Path(tmp).resolve())
                host = wire(Path(tmp).resolve(), mem_total_kb=MEM_128, gtt=GTT_128)
                code = cli.main(["setup", "--yes", "--model", alias, "--no-disk-check"], host=host, repo=repo)
                self.assertEqual(code, 0, f"{alias}: " + "\n".join(host.lines))
                makes = [c for c in host.runner.calls if Path(c[0]).name == "make"]
                self.assertEqual(len(makes), 1, f"{alias}: {makes}")
                self.assertIn("crucible", makes[0])
                self.assertIn(f"build/lib/libcrucible_{family}.so", makes[0])
                self.assertTrue((repo / "build/crucible").is_file())
                self.assertTrue((repo / f"build/lib/libcrucible_{family}.so").is_file())

    def test_makefile_defines_plugin_targets_for_all_seven_families(self):
        mk = (ROOT / "Makefile").read_text()
        for alias in ALL_SEVEN:
            family = packs.CATALOG_BY_ALIAS[alias].family
            self.assertIn(family, mk)
        self.assertIn("build/lib/libcrucible_", mk)

    def test_real_crucible_binary_accepts_unified_flags_for_all_seven_families(self):
        """When build/crucible exists, verify its real Rust CLI parser accepts every unified argv across all 7 families."""
        import subprocess
        crucible_bin = ROOT / "build/crucible"
        if not crucible_bin.is_file():
            self.skipTest("build/crucible not built")
        home = self.t / "home"
        home.mkdir(exist_ok=True)
        for alias in ALL_SEVEN:
            with self.subTest(alias=alias):
                s = self.build(model=alias)
                s.repo = ROOT
                s.model_path = str(self.t / "missing-ckpt")
                env, argv = launch.server_command(s, is_plugin_bundle=True)
                argv[0] = str(crucible_bin)
                argv[2] = str(self.t / "missing-ckpt")
                proc = subprocess.run(
                    argv, cwd=ROOT, capture_output=True, text=True, timeout=60,
                    env={**launch.process_env(os.environ, env), "HOME": str(home), "CRUCIBLE_NO_UPDATE_CHECK": "1"},
                )
                self.assertNotEqual(proc.returncode, 2, f"{alias}: {proc.stderr[-400:]}")
                self.assertNotIn("unrecognized arguments", proc.stderr)


if __name__ == "__main__":
    unittest.main()
