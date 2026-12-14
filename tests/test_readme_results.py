"""Unit tests for tools/readme/readme_results.py positive provenance and docs/LONG_CONTEXT.md rendering."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/readme"))
import readme_budget  # noqa: E402
import readme_results as rr  # noqa: E402


class ReadmeResultsTest(unittest.TestCase):
    def test_positive_provenance_has_no_negative_status_churn(self):
        rows = rr.load(ROOT / "docs/results.tsv")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(rr.fresh("v0.40.0", version), "")
        made = rr.blocks(rows, version)
        for name in ("charts", "table", "releases", "long"):
            self.assertNotIn("No new run", made[name], f"negative-status text in block {name}")
        self.assertIn("As of v0.40.0", made["charts"])
        self.assertIn("As of v0.40.0", made["table"])
        self.assertIn("Through v0.40.0", made["releases"])
        self.assertIn("As of v0.40.0", made["long"])
        for name in ("charts", "table", "releases", "long"):
            m = readme_budget.measure(made[name])
            for cap in m["captions"]:
                self.assertLessEqual(cap["words"], readme_budget.LIMITS["caption_words"], cap)

    def test_view_problems_passes_on_real_repo_and_detects_stale_long_doc(self):
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(rr.view_problems(ROOT, version), [])

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "docs").mkdir()
            shutil.copy2(ROOT / "README.md", t / "README.md")
            shutil.copy2(ROOT / "docs/results.tsv", t / "docs/results.tsv")
            shutil.copy2(ROOT / "docs/results.json", t / "docs/results.json")
            shutil.copy2(ROOT / "docs/HISTORY.md", t / "docs/HISTORY.md")
            shutil.copy2(ROOT / "docs/LONG_CONTEXT.md", t / "docs/LONG_CONTEXT.md")
            shutil.copytree(ROOT / "docs/img", t / "docs/img")
            self.assertEqual(rr.view_problems(t, version), [])

            stale = (t / "docs/LONG_CONTEXT.md").read_text(encoding="utf-8").replace("142.6 s", "999.9 s")
            (t / "docs/LONG_CONTEXT.md").write_text(stale, encoding="utf-8")
            problems = rr.view_problems(t, version)
            self.assertTrue(any("docs/LONG_CONTEXT.md" in p for p in problems), problems)

    def test_render_targets_supports_inline_long_block_for_backwards_compat(self):
        rows = rr.load(ROOT / "docs/results.tsv")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            readme = t / "README.md"
            readme.write_text(
                (ROOT / "README.md").read_text(encoding="utf-8")
                + "\n<!-- results:start long -->\nold\n<!-- results:end long -->\n",
                encoding="utf-8",
            )
            targets = rr.render_targets(readme, t / "docs/LONG_CONTEXT.md", rows, version)
            self.assertEqual(list(targets.keys()), [readme])
            self.assertIn("As of v0.40.0", targets[readme])

    def test_render_error_names_actual_target_file(self):
        rows = rr.load(ROOT / "docs/results.tsv")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "docs").mkdir()
            readme = t / "README.md"
            long_doc = t / "docs/LONG_CONTEXT.md"
            shutil.copy2(ROOT / "README.md", readme)
            long_doc.write_text("# Long context\nNo marker here.\n", encoding="utf-8")
            with self.assertRaises(rr.DataError) as ctx:
                rr.render_targets(readme, long_doc, rows, version)
            self.assertIn("docs/LONG_CONTEXT.md", str(ctx.exception))
            self.assertNotIn("the README", str(ctx.exception))

            long_doc.write_text(
                "<!-- results:start bogus -->\nx\n<!-- results:end bogus -->\n",
                encoding="utf-8",
            )
            with self.assertRaises(rr.DataError) as ctx2:
                rr.render_targets(readme, long_doc, rows, version)
            self.assertIn("docs/LONG_CONTEXT.md", str(ctx2.exception))
            self.assertIn("bogus", str(ctx2.exception))


    def test_sweep_charts_from_results_json_and_detects_stale_svg(self):
        import readme_charts as rc
        sweep = rc.load_sweep(ROOT / "docs/results.json")
        self.assertRegex(sweep["release"], r"^v\d+\.\d+\.\d+$")
        known_releases = {r["release"] for r in rr.load_releases(ROOT / "docs/releases.tsv")}
        self.assertIn(sweep["release"], known_releases)
        self.assertEqual(len(sweep["families"]), 4)
        rows = rr.load(ROOT / "docs/results.tsv")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        svgs = rc.files(rows, version, sweep_path=ROOT / "docs/results.json")
        for stem in ("sweep-decode-c1", "sweep-decode-batch", "sweep-prefill-16k"):
            for theme in ("light", "dark"):
                name = f"{stem}-{theme}.svg"
                self.assertIn(name, svgs)
                self.assertEqual((ROOT / "docs/img" / name).read_text(encoding="utf-8"), svgs[name])

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "docs").mkdir()
            shutil.copy2(ROOT / "README.md", t / "README.md")
            shutil.copy2(ROOT / "docs/results.tsv", t / "docs/results.tsv")
            shutil.copy2(ROOT / "docs/results.json", t / "docs/results.json")
            shutil.copy2(ROOT / "docs/HISTORY.md", t / "docs/HISTORY.md")
            shutil.copy2(ROOT / "docs/LONG_CONTEXT.md", t / "docs/LONG_CONTEXT.md")
            shutil.copytree(ROOT / "docs/img", t / "docs/img")
            self.assertEqual(rr.view_problems(t, version), [])

            (t / "docs/img/sweep-decode-c1-light.svg").write_text("<svg/>", encoding="utf-8")
            problems = rr.view_problems(t, version)
            self.assertTrue(any("sweep-decode-c1-light.svg" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
