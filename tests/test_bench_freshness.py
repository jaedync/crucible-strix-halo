"""Tests for tools/readme/bench_freshness.py staleness detection and incremental refresh planning."""
from datetime import date
import json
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
    def test_fresh_when_no_perf_commits_and_within_release_and_age_limits(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa", day="2026-12-22")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 24),
            commits_fn=lambda since, paths: [],
        )
        self.assertEqual(report["stale_families"], [])
        self.assertEqual(report["fresh_families"], list(bf.CANONICAL_FAMILIES))
        self.assertEqual(report["status"], "fresh")

    def test_perf_commit_marks_only_affected_family_stale(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa", day="2026-12-22")

        def fake_commits(since, paths):
            if any("nemochonk" in p for p in paths):
                return [("1111111", "perf(nemochonk): speed up short prefill")]
            return []

        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 23),
            commits_fn=fake_commits,
        )
        self.assertEqual(report["stale_families"], ["nemochonk"])
        self.assertEqual(report["fresh_families"], ["qwen4", "flashnext", "glm5", "deepseekv41"])
        nemo = next(f for f in report["families"] if f["id"] == "nemochonk")
        self.assertIn("perf_commit", nemo["reasons"])
        self.assertEqual(nemo["perf_commits"], ["1111111 perf(nemochonk): speed up short prefill"])

    def test_non_perf_fix_commit_alone_does_not_mark_family_stale(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa", day="2026-12-22")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.1",
            today=date(2026, 12, 23),
            commits_fn=lambda since, paths: [("2222222", "fix(nemochonk): guard error check")],
        )
        self.assertEqual(report["stale_families"], [])

    def test_release_train_gap_marks_stale_even_without_git_history(self):
        sweep = _make_sweep(release="v0.50.0", commit="b59c87c", day="2026-12-19")
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: [],
        )
        self.assertEqual(report["stale_families"], list(bf.CANONICAL_FAMILIES))
        self.assertEqual(report["families"][0]["reasons"], ["release_gap"])
        self.assertEqual(report["families"][0]["train_gap"], 3)

    def test_age_limit_only_triggers_when_engine_commits_exist(self):
        sweep = _make_sweep(release="v0.53.0", commit="aaa", day="2026-12-01")
        quiet = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: [],
        )
        self.assertEqual(quiet["stale_families"], [])

        active = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: [("3333333", "refactor(runtime): tidy pool")] if any("runtime" in p for p in paths) else [],
        )
        self.assertEqual(active["stale_families"], list(bf.CANONICAL_FAMILIES))
        self.assertIn("age_days", active["families"][0]["reasons"])

    def test_per_family_measured_provenance_overrides_top_level(self):
        sweep = _make_sweep(
            release="v0.50.0",
            commit="old050",
            day="2026-12-19",
            overrides={
                "nemochonk": {
                    "measured_release": "v0.53.0",
                    "measured_commit": "new053",
                    "measured_date": "2026-12-22",
                }
            },
        )
        report = bf.evaluate_freshness(
            sweep=sweep,
            current_version="0.53.0",
            today=date(2026, 12, 22),
            commits_fn=lambda since, paths: [],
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
            rc_default = bf.main(["--root", str(t), "--no-git", "--today", "2026-12-22"])
            rc_strict = bf.main(["--root", str(t), "--no-git", "--today", "2026-12-22", "--fail-on-stale"])
            self.assertEqual(rc_default, 0)
            self.assertEqual(rc_strict, 1)

    def test_real_repo_check_runs_cleanly(self):
        rc = bf.main(["--root", str(ROOT)])
        self.assertEqual(rc, 0)

    def test_json_output_and_unknown_commit_fallback(self):
        import io
        from contextlib import redirect_stdout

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
            self.assertEqual(payload["stale_families"], [])

    def test_parse_version_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            bf.parse_version("not-a-version")


if __name__ == "__main__":
    unittest.main()
