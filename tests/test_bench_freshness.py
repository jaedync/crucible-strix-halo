"""Tests for tools/readme/bench_freshness.py staleness detection and incremental refresh planning."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/readme"))
import bench_freshness as bf  # noqa: E402


def _make_sweep(release="v0.53.0", commit="10260e8", day="2026-12-22", overrides=None):
    overrides = overrides or {}
    fams = []
    for fid in bf.CANONICAL_FAMILIES:
        entry = {"id": fid, "name": fid, "summary_chart": {}}
        if fid in overrides:
            entry.update(overrides[fid])
        fams.append(entry)
    return {"schema_version": 1, "release": release, "commit": commit, "date": day, "families": fams}


class BenchFreshnessTest(unittest.TestCase):
    def test_every_configured_family_path_exists_in_repo(self):
        self.assertEqual(set(bf.FAMILY_PATHS.keys()), set(bf.CANONICAL_FAMILIES))
        for fid, paths in bf.FAMILY_PATHS.items():
            for rel in paths:
                self.assertTrue((ROOT / rel).exists(), f"{fid}: missing path {rel}")
        # Verify glm5 and deepseekv41 do not carry unrelated engine/layers/ paths.
        self.assertNotIn("engine/layers/", bf.FAMILY_PATHS["glm5"])
        self.assertNotIn("engine/layers/", bf.FAMILY_PATHS["deepseekv41"])
        self.assertIn("engine/engine.hip", bf.FAMILY_PATHS["qwen4"])
        self.assertIn("engine/model/flashnext/", bf.FAMILY_PATHS["qwen4"])

    def test_fresh_when_no_perf_commits_and_within_release_and_age_limits(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa0001", day="2026-12-22")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 24),
            commits_fn=lambda since, paths: ([], True),
        )
        self.assertEqual(report["stale_families"], [])
        self.assertEqual(report["fresh_families"], list(bf.CANONICAL_FAMILIES))
        self.assertEqual(report["status"], "fresh")

    def test_perf_commit_marks_only_affected_family_stale_including_breaking_bang(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa0001", day="2026-12-22")

        def fake_commits(since, paths):
            if any("nemochonk" in p for p in paths):
                return ([("1111111", "perf(nemochonk)!: speed up short prefill")], True)
            if any("engine/layers/" in p for p in paths):
                return ([("2222222", "perf!: fuse layer norm")], True)
            return ([], True)

        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 23),
            commits_fn=fake_commits,
        )
        self.assertEqual(report["stale_families"], ["nemochonk", "qwen4", "flashnext"])
        self.assertEqual(report["fresh_families"], ["glm5", "deepseekv41"])
        nemo = next(f for f in report["families"] if f["id"] == "nemochonk")
        self.assertIn("perf_commit", nemo["reasons"])
        self.assertEqual(nemo["perf_commits"], ["1111111 perf(nemochonk)!: speed up short prefill"])

    def test_non_perf_fix_commit_alone_does_not_mark_family_stale(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa0001", day="2026-12-22")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 23),
            commits_fn=lambda since, paths: ([("2222222", "fix(nemochonk): guard error check")], True),
        )
        self.assertEqual(report["stale_families"], [])

    def test_train_gap_handles_same_backward_and_major_version_jumps(self):
        self.assertEqual(bf.train_gap("v0.50.0", "v0.53.0"), 3)
        self.assertEqual(bf.train_gap("v0.53.0", "v0.53.4"), 0)
        self.assertEqual(bf.train_gap("v1.0.0", "v0.53.0"), 0)
        self.assertEqual(bf.train_gap("v0.53.0", "v0.50.0"), 0)
        self.assertGreaterEqual(bf.train_gap("v0.99.0", "v1.0.0"), bf.DEFAULT_MAX_TRAIN_GAP)
        self.assertGreaterEqual(bf.train_gap("v0.105.0", "v1.0.0"), bf.DEFAULT_MAX_TRAIN_GAP)

    def test_release_train_gap_marks_stale_even_without_git_history(self):
        sweep = _make_sweep(release="v0.50.0", commit="b59c87c", day="2026-12-19")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: ([], True),
        )
        self.assertEqual(report["stale_families"], list(bf.CANONICAL_FAMILIES))
        self.assertEqual(report["families"][0]["reasons"], ["release_gap"])
        self.assertEqual(report["families"][0]["train_gap"], 3)

    def test_age_limit_only_triggers_when_engine_commits_exist(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa0001", day="2026-12-01")
        quiet = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: ([], True),
        )
        self.assertEqual(quiet["stale_families"], [])

        active = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: (
                [("3333333", "refactor(runtime): tidy pool")] if any("runtime" in p for p in paths) else [],
                True,
            ),
        )
        self.assertEqual(active["stale_families"], list(bf.CANONICAL_FAMILIES))
        self.assertIn("age_days", active["families"][0]["reasons"])

    def test_per_family_measured_provenance_overrides_top_level(self):
        sweep = _make_sweep(
            release="v0.50.0",
            commit="a000050",
            day="2026-12-19",
            overrides={
                "nemochonk": {
                    "measured_release": "v0.53.0",
                    "measured_commit": "a000053",
                    "measured_date": "2026-12-22",
                }
            },
        )
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: ([], True),
        )
        self.assertNotIn("nemochonk", report["stale_families"])
        self.assertEqual(report["stale_families"], ["qwen4", "flashnext", "glm5", "deepseekv41"])

    def test_cli_is_non_blocking_by_default_and_strict_with_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "VERSION").write_text("0.53.0\n", encoding="utf-8")
            (t / "docs").mkdir()
            (t / "docs/results.json").write_text(
                json.dumps(_make_sweep(release="v0.50.0", commit="b59c87c", day="2026-12-19")),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_default = bf.main(["--root", str(t), "--no-git", "--today", "2026-12-22"])
                rc_strict = bf.main(["--root", str(t), "--no-git", "--today", "2026-12-22", "--fail-on-stale"])
            self.assertEqual(rc_default, 0)
            self.assertEqual(rc_strict, 1)
            self.assertNotIn("--filler", buf.getvalue())

    def test_unknown_commit_reports_warning_and_history_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "VERSION").write_text("0.53.0\n", encoding="utf-8")
            (t / "docs").mkdir()
            (t / "docs/results.json").write_text(
                json.dumps(_make_sweep(release="v0.53.0", commit="deadbeefdeadbeef", day="2026-12-22")),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bf.main(["--root", str(t), "--today", "2026-12-22", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "fresh")
            self.assertEqual(len(payload["warnings"]), len(bf.CANONICAL_FAMILIES))
            self.assertFalse(payload["families"][0]["git_history_available"])

    def test_git_commits_touching_filters_by_pathspec_in_temp_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)

            def git(*args):
                res = subprocess.run(["git", "-C", str(t), *args], capture_output=True, text=True, check=True)
                return res.stdout.strip()

            git("init", "-q")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")
            (t / "engine/model/nemochonk").mkdir(parents=True)
            (t / "engine/model/glm5next").mkdir(parents=True)
            (t / "engine/model/nemochonk/a.h").write_text("// v1\n", encoding="utf-8")
            (t / "engine/model/glm5next/b.h").write_text("// v1\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-q", "-m", "chore: init")
            base = git("rev-parse", "HEAD")

            (t / "engine/model/nemochonk/a.h").write_text("// v2\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-q", "-m", "perf(nemochonk): sparse w2")

            nemo_commits, nemo_ok = bf.git_commits_touching(t, base, ("engine/model/nemochonk/",))
            glm_commits, glm_ok = bf.git_commits_touching(t, base, ("engine/model/glm5next/",))
            self.assertTrue(nemo_ok)
            self.assertTrue(glm_ok)
            self.assertEqual(len(nemo_commits), 1)
            self.assertEqual(nemo_commits[0][1], "perf(nemochonk): sparse w2")
            self.assertEqual(glm_commits, [])
            # Reject invalid commit token before running git.
            bad_commits, bad_ok = bf.git_commits_touching(t, "--all", ("engine/model/nemochonk/",))
            self.assertFalse(bad_ok)
            self.assertEqual(bad_commits, [])

    def test_negative_cli_bounds_and_malformed_sweep_fail_cleanly(self):
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                bf.main(["--no-git", "--max-train-gap", "-1"])
            self.assertEqual(ctx.exception.code, 2)
            with self.assertRaises(SystemExit) as ctx2:
                bf.main(["--no-git", "--max-age-days", "-5"])
            self.assertEqual(ctx2.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "VERSION").write_text("0.53.0\n", encoding="utf-8")
            (t / "docs").mkdir()
            (t / "docs/results.json").write_text('{"families":[{"id":"nemochonk"}]}', encoding="utf-8")
            err2 = io.StringIO()
            with redirect_stderr(err2):
                rc = bf.main(["--root", str(t), "--no-git", "--today", "2026-12-22"])
            self.assertEqual(rc, 2)
            self.assertIn("bench_freshness error", err2.getvalue())

    def test_parse_version_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            bf.parse_version("not-a-version")

    def test_real_repo_check_runs_cleanly(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bf.main(["--root", str(ROOT)])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
