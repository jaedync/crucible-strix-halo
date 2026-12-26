"""RED -> GREEN tests for unifying all 5 legacy Flash-Next CLI policy exceptions across all model families.

Covers:
1. Unified server launch builder (launch.py) across all families.
2. Unified --state-dir disk KV cache policy across all paged-KV families (packs.py, settings.py, cli.py).
3. Unified HF cache storage for Flash-Next with read-only legacy models/<pack_folder> compatibility.
4. Unified ./crucible doctor SSD speed check (any state_dir OR NVMe Engram) and unified "the model" wording.
5. Unified --source-build plugin target selection across all families (steps.py, Makefile).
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

from crucible_cli import cli, doctor, launch, measured, options, packs, state_root, steps, update  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402

GIB_KB = 1024 * 1024
MEM_128 = 125 * GIB_KB
GTT_128 = 133_000_000_000

PAGED_FAMILIES = ("nemochonk", "qwen4", "flash-next", "glm5", "deepseek", "hy4flash")
STATIC_TWO = ("inkling2", "muse-glimmer")
ALL_FAMILIES = PAGED_FAMILIES + STATIC_TWO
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

    def test_all_families_delegate_uma_auto_fit_and_share_policy(self):
        add_engine(self.repo, *(packs.CATALOG_BY_ALIAS[a].family for a in ALL_FAMILIES))
        for alias in ALL_FAMILIES:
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
            expected_paged = m.family in ("nemochonk", "qwen4", "flashnext", "glm5next", "deepseekv41", "hy4flash")
            expected_engram = m.family in ("deepseekv41", "hy4flash")
            self.assertIs(m.paged_kv, expected_paged, m.alias)
            self.assertIs(m.nvme_engram, expected_engram, m.alias)

    def test_all_paged_families_default_to_ssd_state_dir_and_static_two_do_not(self):
        for alias in PAGED_FAMILIES:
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

    def test_interactive_setup_asks_state_dir_for_all_paged_families_only(self):
        add_engine(self.repo, *(packs.CATALOG_BY_ALIAS[a].family for a in ALL_FAMILIES))
        question = "Folder for the conversation cache on the disk (type none to keep it in memory)"
        for alias in ALL_FAMILIES:
            with self.subTest(alias=alias):
                prompt = FakePrompt()
                host = self.host(prompt=prompt)
                host.is_tty = True
                code = cli.main(["setup", "--dry-run", "--model", alias, "--service", "no"], host=host, repo=self.repo)
                self.assertEqual(code, 0, "\n".join(host.lines))
                if alias in PAGED_FAMILIES:
                    self.assertIn(question, prompt.asked)
                else:
                    self.assertNotIn(question, prompt.asked)

    def test_ledger_today_reads_paged_kv_pages_v1_compact_day_and_sums_legacy(self):
        sd = self.t / "states"
        (sd / "kv_pages_v1").mkdir(parents=True)
        now = 1_700_000_000.0
        today_compact = time.strftime("%Y%m%d", time.localtime(now))
        today_iso = time.strftime("%Y-%m-%d", time.localtime(now))
        yesterday_compact = time.strftime("%Y%m%d", time.localtime(now - 86400))
        # C++ paged-KV LocalDayId() writes YYYYMMDD BYTES.
        (sd / "kv_pages_v1/write-ledger").write_text(f"{today_compact} 5000000000\n")
        self.assertEqual(settings_mod.ledger_today(sd, now), 5_000_000_000)
        # Combined legacy (%Y-%m-%d) + paged (%Y%m%d) sums both ledgers.
        (sd / "write-ledger").write_text(f"{today_iso} 2000000000\n")
        self.assertEqual(settings_mod.ledger_today(sd, now), 7_000_000_000)
        # Yesterday's compact day is ignored.
        (sd / "kv_pages_v1/write-ledger").write_text(f"{yesterday_compact} 9000000000\n")
        self.assertEqual(settings_mod.ledger_today(sd, now), 2_000_000_000)

    def test_native_ctx_drives_yarn_state_dir_guard_across_catalog(self):
        for m in packs.CATALOG:
            expected_native = 262_144 if m.family == packs.FLASHNEXT else 1_048_576
            self.assertEqual(m.native_ctx, expected_native, m.alias)
        # Qwen4-35B-A3B has 1M native positions (matching formats.rs QWEN4_MAX_POSITION_EMBEDDINGS).
        q4 = self.build(model="qwen4", ctx=524_288)
        self.assertEqual(q4.state_dir, self.t / "home/.cache/crucible/states")
        self.assertFalse(q4.state_off_yarn)
        # Flash-Next has 262,144 native positions: ctx=524,288 triggers YaRN state-dir guard.
        fn = self.build(model="flash-next", ctx=524_288)
        self.assertIsNone(fn.state_dir)
        self.assertTrue(fn.state_off_yarn)
        # Non-flashnext entry with native_ctx=262,144 gets the exact same data-driven YaRN guard.
        from dataclasses import replace
        narrow_q4 = replace(packs.CATALOG_BY_ALIAS["qwen4"], native_ctx=262_144)
        with mock.patch.dict(packs.CATALOG_BY_ALIAS, {"qwen4": narrow_q4}):
            s_yarn = self.build(model="qwen4", ctx=524_288)
            self.assertIsNone(s_yarn.state_dir)
            self.assertTrue(s_yarn.state_off_yarn)
            with self.assertRaises(ValueError):
                self.build(model="qwen4", ctx=524_288, state_dir=self.t / "home/explicit-states")
            # Returning to <= native_ctx restores the default state_dir when saved config came from YaRN.
            (self.repo / ".crucible").mkdir(exist_ok=True)
            (self.repo / ".crucible/config.json").write_text(json.dumps(s_yarn.to_json()))
            s_plain = self.build(model="qwen4", ctx=262_144)
            self.assertEqual(s_plain.state_dir, self.t / "home/.cache/crucible/states")
            self.assertFalse(s_plain.state_off_yarn)
        # L2: YARN state reason formats from entry.native_ctx instead of hardcoding 262,144.
        custom_q4 = replace(packs.CATALOG_BY_ALIAS["qwen4"], native_ctx=131_072)
        with mock.patch.dict(packs.CATALOG_BY_ALIAS, {"qwen4": custom_q4}):
            host = self.host()
            s_custom = self.build(host, model="qwen4", ctx=262_144)
            self.assertTrue(s_custom.state_off_yarn)
            self.assertIn("131,072", settings_mod.memory_only_line(s_custom))
            self.assertNotIn("262,144", settings_mod.memory_only_line(s_custom))
            checks = {r.id: r for r in doctor.run_checks(host, s_custom)}
            self.assertIn("131,072", checks["state-dir"].detail)
            self.assertNotIn("262,144", checks["state-dir"].detail)

    def test_uninstall_remove_models_removes_paged_kv_pages_v1_state_dir(self):
        home = self.t / "home"
        home.mkdir(exist_ok=True)
        sd = home / ".cache/crucible/states"
        ident = "0123456789abcdef0123456789abcdef"
        (sd / "kv_pages_v1" / ident).mkdir(parents=True)
        (sd / "kv_pages_v1" / ident / "page0.kvp").write_bytes(b"kvp" * 1024)
        (sd / "kv_pages_v1" / ident / "page0.gdp").write_bytes(b"gdp" * 512)
        (sd / "kv_pages_v1/write-ledger").write_text("20261223 4608\n")
        (sd / "kv_pages_v1/write-ledger.lock").write_text("")
        (sd / "kv_pages_v1/write-ledger.tmp.3").write_text("20261223 4608\n")  # a killed engine leaves it
        (sd / "write-ledger").write_text("2026-12-23 1024\n")
        (self.repo / ".crucible").mkdir(exist_ok=True)
        settings_mod.state_marker_path(self.repo).write_text(settings_mod.state_marker_text(sd))
        # Foreign file inside kv_pages_v1 blocks deletion (safe ownership/symlink guard).
        foreign = sd / "kv_pages_v1/notes.txt"
        foreign.write_text("keep")
        said_refused = []
        self.assertFalse(update._drop_state(home, self.repo, sd, said_refused.append), said_refused)
        self.assertTrue(sd.exists())
        foreign.unlink()
        said = []
        self.assertTrue(update._drop_state(home, self.repo, sd, said.append), said)
        self.assertFalse(sd.exists())

    def test_uninstall_remove_models_preserves_foreign_file_inside_repo_kv_pages_v1(self):
        # H1: uninstall --yes --remove-models must keep <repo>/states when kv_pages_v1 contains a foreign file
        # (both in pre-plan keep_names AND via the TOCTOU guard if _drop_state returns False).
        from crucible_update_fakes import World
        w = World(self)
        state_in_repo = w.dir / "states"
        (state_in_repo / "kv_pages_v1").mkdir(parents=True)
        important = state_in_repo / "kv_pages_v1/user_important_notes.txt"
        important.write_text("do not delete")
        host = w.host()
        s = settings_mod.build(w.dir, host, model="qwen4", state_dir=state_in_repo)
        (w.dir / ".crucible/config.json").write_text(json.dumps(s.to_json()))
        settings_mod.state_marker_path(w.dir).write_text(settings_mod.state_marker_text(state_in_repo))
        rc = cli.main(["uninstall", "--yes", "--remove-models"], host=host, repo=w.dir)
        out = "\n".join(host.lines)
        self.assertEqual(rc, 0, out)
        self.assertTrue(important.is_file(), f"foreign file inside kv_pages_v1 was deleted! output:\n{out}")
        self.assertEqual(important.read_text(), "do not delete")

        # TOCTOU guard: if a foreign file arrives after plan so _drop_state returns False, <repo>/states stays intact.
        w2 = World(self)
        sd2 = w2.dir / "states"
        (sd2 / "kv_pages_v1").mkdir(parents=True)
        host2 = w2.host()
        s2 = settings_mod.build(w2.dir, host2, model="qwen4", state_dir=sd2)
        (w2.dir / ".crucible/config.json").write_text(json.dumps(s2.to_json()))
        settings_mod.state_marker_path(w2.dir).write_text(settings_mod.state_marker_text(sd2))
        late = sd2 / "kv_pages_v1/late_arrival.txt"
        real_drop = update._drop_state

        def drop_with_race(h, r, st, say):
            late.write_text("arrived after plan")
            return real_drop(h, r, st, say)

        with mock.patch.object(update, "_drop_state", side_effect=drop_with_race):
            rc2 = cli.main(["uninstall", "--yes", "--remove-models"], host=host2, repo=w2.dir)
        self.assertEqual(rc2, 0, "\n".join(host2.lines))
        self.assertTrue(late.is_file(), "TOCTOU guard must preserve <repo>/states when _drop_state returns False")

    def test_identity_usage_and_doctor_disk_state_include_kv_pages_v1(self):
        host = self.host()
        s = self.build(host, model="qwen4")
        ident = "fedcba9876543210fedcba9876543210"
        folder = s.state_dir / "kv_pages_v1" / ident
        folder.mkdir(parents=True)
        (folder / "page0.kvp").write_bytes(b"a" * 200_000)
        (folder / "page1.gdp").write_bytes(b"b" * 100_000)
        usage = state_root.identity_usage(s.state_dir)
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0][1], 300_000)
        checks = {r.id: r for r in doctor.run_checks(host, s)}
        self.assertIn("in 1 identity folder", checks["disk-state"].detail)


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
        for alias in PAGED_FAMILIES:
            with self.subTest(alias=alias):
                (self.repo / ".crucible/disk-measure.json").unlink(missing_ok=True)
                measured_paths = []
                host = self.host()
                host.disk_measure = lambda p, n: (measured_paths.append(p), {"write_mbps": 2500, "read_mbps": 4500, "bytes": n})[1]
                s = self.build(host, model=alias)
                checks = {r.id: r for r in doctor.run_checks(host, s, measure=True)}
                self.assertEqual(checks["disk-speed"].status, "pass", f"{alias}: {checks['disk-speed']}")
                self.assertEqual(len(measured_paths), 1)

        # DeepSeek-V4.1 NVMe Engram MUST still run disk-speed even with --no-state-dir,
        # and keep the same cache key (s.model_folder) before and after crucible pull creates snapshots/<commit>.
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
        # After pull creates a snapshot, disk-speed must reuse the cached model_folder measurement (not re-probe snapshots/<commit>).
        make_snapshot(s_ds.hub_dir, "deepseek")
        s_ds_pulled = self.build(host, model="deepseek", no_state_dir=True)
        self.assertIsNotNone(s_ds_pulled.ckpt)
        checks2 = {r.id: r for r in doctor.run_checks(host, s_ds_pulled, measure=True)}
        self.assertEqual(checks2["disk-speed"].status, "pass", checks2["disk-speed"])
        self.assertEqual(len(measured_paths), 1, "cache key must stay s.model_folder after pull")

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

    def test_source_build_builds_server_and_family_plugin_for_all_families(self):
        import hashlib
        from dataclasses import replace
        from crucible_cli import sidecars
        bodies = {"trunk.safetensors": b"trunk", "trunk.safetensors.index.json": b"{}", "LICENSE.md": b"terms"}
        small_trunk = replace(
            sidecars.TRUNK,
            files=tuple(sidecars.PinnedFile(f.path, len(bodies[f.path]), hashlib.sha256(bodies[f.path]).hexdigest())
                        for f in sidecars.TRUNK.files),
        )

        class TrunkHttp(FakeHttp):
            def download(self, url, out, start=None, end=None, timeout=600, limit=None, rate=None):
                data = bodies[url.rsplit("/", 1)[-1]]
                out.write(data)
                return 200, len(data)

        with mock.patch.object(sidecars, "TRUNK", small_trunk):
            for alias in ALL_FAMILIES:
                family = packs.CATALOG_BY_ALIAS[alias].family
                with self.subTest(alias=alias), tempfile.TemporaryDirectory() as tmp:
                    repo = make_repo(Path(tmp).resolve())
                    host = wire(Path(tmp).resolve(), mem_total_kb=MEM_128, gtt=GTT_128, http=TrunkHttp())
                    code = cli.main(["setup", "--yes", "--model", alias, "--no-disk-check"], host=host, repo=repo)
                    self.assertEqual(code, 0, f"{alias}: " + "\n".join(host.lines))
                    makes = [c for c in host.runner.calls if Path(c[0]).name == "make"]
                    self.assertEqual(len(makes), 1, f"{alias}: {makes}")
                    self.assertIn("crucible", makes[0])
                    self.assertIn(f"build/lib/libcrucible_{family}.so", makes[0])
                    self.assertTrue((repo / "build/crucible").is_file())
                    self.assertTrue((repo / f"build/lib/libcrucible_{family}.so").is_file())

    def test_makefile_defines_plugin_targets_for_all_families(self):
        mk = (ROOT / "Makefile").read_text()
        for alias in ALL_FAMILIES:
            family = packs.CATALOG_BY_ALIAS[alias].family
            self.assertIn(family, mk)
        self.assertIn("build/lib/libcrucible_", mk)
        self.assertIn("hy4flash", mk)
        self.assertIn("eight plugins", mk)
        self.assertNotIn("seven plugins", mk)

    def test_damaged_release_json_fails_closed_for_all_models_and_recovers_after_source_build(self):
        # Corrupt release.json and broken symlink release.json both fail closed (even for --model none).
        for kind in ("corrupt", "broken_symlink"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                repo = make_repo(Path(tmp).resolve())
                add_engine(repo, "qwen4", "flashnext")
                rec = repo / "build/engine/release.json"
                rec.parent.mkdir(parents=True, exist_ok=True)
                if kind == "corrupt":
                    rec.write_text("{not valid json")
                else:
                    rec.symlink_to(repo / "does-not-exist.json")
                host = wire(Path(tmp).resolve(), mem_total_kb=MEM_128, gtt=GTT_128)
                for model in ("none", "qwen4", "flash-next"):
                    s = settings_mod.build(repo, host, model=model)
                    self.assertFalse(doctor.engine_ready(s), f"{kind}/{model}")
                    res = doctor.engine_results(s)
                    self.assertEqual(res[0].status, "fail", f"{kind}/{model}: {res}")
                    self.assertIn("release.json", res[0].detail)
                # L1: doctor.start_failures reuses the damaged release.json CheckResult instead of saying "is missing".
                s_q4 = settings_mod.build(repo, host, model="qwen4")
                sf = [f for f in doctor.start_failures(host, s_q4) if f.id == "engine"]
                self.assertEqual(len(sf), 1, sf)
                self.assertIn("release.json", sf[0].detail)
                self.assertNotIn("is missing", sf[0].detail)
                # Local source build removes the stale/corrupt release.json so setup recovers cleanly.
                code = cli.main(["setup", "--yes", "--model", "qwen4", "--no-disk-check"], host=host, repo=repo)
                self.assertEqual(code, 0, f"{kind}: " + "\n".join(host.lines))
                self.assertFalse(os.path.lexists(rec))
                self.assertTrue(doctor.engine_ready(settings_mod.build(repo, host, model="qwen4")))

    def test_flash_next_standalone_engine_requires_server_binary(self):
        s = self.build(model="flash-next")
        s.engine.parent.mkdir(parents=True, exist_ok=True)
        s.engine.write_text("#!/bin/sh\n")
        self.assertFalse(doctor.engine_ready(s), "standalone engine without build/crucible must not be ready")
        s.server.write_text("#!/bin/sh\n")
        self.assertTrue(doctor.engine_ready(s))

    def test_plugin_fix_and_missing_engine_never_format_none_when_no_model_selected(self):
        s = self.build(model="none")
        self.assertIsNone(s.family)
        self.assertIsNone(s.plugin)
        fix = doctor.plugin_fix(s)
        self.assertNotIn("None", fix)
        self.assertIn(str(s.server), fix)
        self.assertNotIn("None", doctor.missing_engine(s))
        s.server.parent.mkdir(parents=True, exist_ok=True)
        s.server.write_text("#!/bin/sh\n")
        self.assertNotIn("None", doctor.missing_engine(s))

    def test_l2_dead_code_removed_and_cmake_checked_for_source_builds(self):
        self.assertFalse(hasattr(doctor, "engine_missing_fix"))
        self.assertNotIn("SPLIT=0", (ROOT / "tools/crucible_cli/steps.py").read_text())
        self.assertNotIn("SPLIT=0", (ROOT / "tools/crucible_cli/update.py").read_text())
        host = self.host(tools=("make", "g++", "git", "sudo"))
        checks = {r.id: r for r in doctor.run_checks(host, self.build(host, model="qwen4"))}
        self.assertEqual(checks["tool-cmake"].status, "fail")
        host_ok = self.host(tools=("make", "cmake", "g++", "git", "sudo"))
        checks_ok = {r.id: r for r in doctor.run_checks(host_ok, self.build(host_ok, model="qwen4"))}
        self.assertEqual(checks_ok["tool-cmake"].status, "pass")

    def test_m4_update_source_build_builds_flashnext_plugin_not_monolithic_engine(self):
        from crucible_update_fakes import World
        w = World(self, release_engine=False)
        host = w.host()
        rc = cli.main(["update", "--yes", "--source-build"], host=host, repo=w.dir)
        out = "\n".join(host.lines)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(w.machine.make_calls), 1)
        argv, _ = w.machine.make_calls[0]
        self.assertIn("crucible", argv)
        self.assertIn("build/lib/libcrucible_flashnext.so", argv)
        self.assertNotIn("engine", argv)
        self.assertTrue((w.dir / "build/lib/libcrucible_flashnext.so").is_file())

    def test_m4_install_sh_checks_conversation_cache_disk_for_all_paged_kv_families(self):
        import test_install_sh as ish
        env = ish.Env(self)
        for alias in PAGED_FAMILIES:
            with self.subTest(paged=alias):
                r = env.install("--dry-run", "--model", alias, "--yes")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("disk for the conversation cache", r.stdout)
        for alias in STATIC_TWO:
            with self.subTest(static=alias):
                r = env.install("--dry-run", "--model", alias, "--yes")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("disk for the conversation cache", r.stdout)

    def _write_minimal_hf_tokenizer(self, ck, added):
        vocab = {chr(0x010A): 0, chr(0x0120): 1}
        next_id = 2
        for b in range(0x21, 0x7F):
            vocab[chr(b)] = next_id
            next_id += 1
        for tok, tid in added:
            vocab[tok] = tid
        added_tokens = [
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tok, tid in added
        ]
        byte_level = {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        }
        data = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added_tokens,
            "normalizer": None,
            "pre_tokenizer": byte_level,
            "post_processor": None,
            "decoder": byte_level,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }
        (ck / "tokenizer.json").write_text(json.dumps(data))

    def _make_synthetic_checkpoint(self, base, alias):
        ck = base / f"ckpt-{alias}"
        ck.mkdir(parents=True, exist_ok=True)
        if alias == "flash-next":
            (ck / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
        elif alias == "qwen4":
            (ck / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {"hidden_size": 2048}}))
        elif alias == "deepseek":
            (ck / "config.json").write_text(json.dumps({
                "model_type": "deepseek_v41",
                "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 129_280, "eos_token_id": 128_001},
            }))
            self._write_minimal_hf_tokenizer(ck, [
                ("<\uff5cbegin\u2581of\u2581sentence\uff5c>", 128_000),
                ("<\uff5cend\u2581of\u2581sentence\uff5c>", 128_001),
                ("<\uff5c\u2581pad\u2581\uff5c>", 128_002),
                ("<think>", 128_798),
                ("</think>", 128_799),
                ("<\uff5cSystem\uff5c>", 128_801),
                ("<\uff5cUser\uff5c>", 128_802),
                ("<\uff5cAssistant\uff5c>", 128_803),
                ("\uff5cDSML\uff5c", 128_806),
                ("<\uff5clatest_reminder\uff5c>", 128_810),
                ("<\uff5cdeepseek_image\uff5c>", 129_264),
            ])
        elif alias == "glm5":
            (ck / "config.json").write_text(json.dumps({
                "model_type": "glm5_next",
                "text_config": {"model_type": "glm5_next_text"},
            }))
            (ck / "tokenizer_config.json").write_text(json.dumps({
                "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
            }))
            self._write_minimal_hf_tokenizer(ck, [
                ("<|endoftext|>", 154_820),
                ("<|user|>", 154_827),
                ("<|observation|>", 154_829),
                ("<|begin_of_image|>", 154_830),
                ("<|end_of_image|>", 154_831),
                ("<|image|>", 154_854),
            ])
        elif alias == "inkling2":
            (ck / "config.json").write_text(json.dumps({
                "model_type": "inkling2_loop",
                "eos_token_id": 200006,
                "text_config": {
                    "model_type": "inkling2_loop_text",
                    "model_max_length": 1_048_576,
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "sliding_window_size": 1024,
                    "sconv_kernel_size": 4,
                    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
                },
            }))
        elif alias == "hy4flash":
            (ck / "config.json").write_bytes((ROOT / "tests/hy4flash/config.json").read_bytes())
            (ck / "ngram_embedding.safetensors").write_bytes(b"x")
        elif alias == "muse-glimmer":
            (ck / "config.json").write_text(json.dumps({
                "model_type": "muse_glimmer",
                "text_config": {"model_type": "muse_glimmer_text"},
            }))
        elif alias == "nemochonk":
            (ck / "tekken.json").write_text("{}")
            (ck / "params.json").write_text(json.dumps({
                "dim": 3072,
                "n_layers": 72,
                "vocab_size": 262_144,
                "gdp": {"num_householder": 3},
                "moe": {"num_experts": 512},
                "converted": {"PackMxfp4RoutedExperts": True},
            }))
        else:
            raise AssertionError(f"unknown alias {alias}")
        return ck

    def test_real_crucible_binary_accepts_unified_flags_for_all_families(self):
        """Run real build/crucible serve on synthetic valid checkpoints so family detection and CLI validation run."""
        import subprocess
        crucible_bin = ROOT / "build/crucible"
        if not crucible_bin.is_file():
            self.skipTest("build/crucible not built")
        home = self.t / "home"
        home.mkdir(exist_ok=True)
        for alias in ALL_FAMILIES:
            with self.subTest(alias=alias):
                ck = self._make_synthetic_checkpoint(self.t, alias)
                s = self.build(model=alias)
                s.repo = ROOT
                s.model_path = str(ck)
                env, argv = launch.server_command(s, is_plugin_bundle=True)
                argv[0] = str(crucible_bin)
                argv[2] = str(ck)
                proc = subprocess.run(
                    argv, cwd=ROOT, capture_output=True, text=True, timeout=60,
                    env={**launch.process_env(os.environ, env), "HOME": str(home), "CRUCIBLE_NO_UPDATE_CHECK": "1"},
                )
                self.assertNotEqual(proc.returncode, 2, f"{alias}: {proc.stderr[-500:]}")
                self.assertNotIn("unrecognized arguments", proc.stderr)

    def test_real_crucible_binary_accepts_zero_cache_state_dir_for_deepseek_and_glm5(self):
        """C1: deepseek and glm5 paged-KV pools accept --state-dir and --host-reserve-mib when --conversation-cache-mib 0."""
        import subprocess
        crucible_bin = ROOT / "build/crucible"
        if not crucible_bin.is_file():
            self.skipTest("build/crucible not built")
        home = self.t / "home"
        sd = home / ".cache/crucible/states"
        sd.mkdir(parents=True, exist_ok=True)
        run_env = {**os.environ, "HOME": str(home), "CRUCIBLE_NO_UPDATE_CHECK": "1"}
        for alias in ("deepseek", "glm5"):
            ck = self._make_synthetic_checkpoint(self.t, alias)
            for extra in (
                ["--conversation-cache-mib", "0"],
                ["--conversation-cache-mib", "0", "--state-dir", str(sd)],
                ["--conversation-cache-mib", "0", "--host-reserve-mib", "6144", "--state-dir", str(sd)],
            ):
                with self.subTest(alias=alias, extra=extra):
                    proc = subprocess.run(
                        [str(crucible_bin), "serve", str(ck), *extra],
                        cwd=ROOT, capture_output=True, text=True, timeout=60, env=run_env,
                    )
                    self.assertNotEqual(proc.returncode, 2, f"{alias} {extra}: {proc.stderr[-500:]}")
                    self.assertNotIn("Session replay needs a conversation cache.", proc.stderr,
                                     f"{alias} {extra}: {proc.stderr[-500:]}")
                    self.assertNotIn("tokenizer", proc.stderr.lower(), f"{alias} {extra}: {proc.stderr[-500:]}")
        # H2 live parity: qwen4 (1M native) accepts --ctx 524288 --state-dir, flash-next (262K native) rejects it.
        q4_ck = self._make_synthetic_checkpoint(self.t, "qwen4")
        fn_ck = self._make_synthetic_checkpoint(self.t, "flash-next")
        r_q4 = subprocess.run(
            [str(crucible_bin), "serve", str(q4_ck), "--ctx", "524288", "--state-dir", str(sd)],
            cwd=ROOT, capture_output=True, text=True, timeout=60, env=run_env,
        )
        self.assertNotEqual(r_q4.returncode, 2, r_q4.stderr[-500:])
        r_fn = subprocess.run(
            [str(crucible_bin), "serve", str(fn_ck), "--ctx", "524288", "--state-dir", str(sd)],
            cwd=ROOT, capture_output=True, text=True, timeout=60, env=run_env,
        )
        self.assertEqual(r_fn.returncode, 2, r_fn.stderr[-500:])
        self.assertIn("CRUCIBLE_ROPE_MODE=auto:2", r_fn.stderr)


if __name__ == "__main__":
    unittest.main()
