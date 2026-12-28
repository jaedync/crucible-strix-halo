"""Unit tests for tools/readme/readme_budget.py, including the (top) release-ticker guard."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/readme"))
import readme_budget  # noqa: E402


LEDE = "# Crucible\n\nCrucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`).\n"


class ReadmeBudgetReleaseTickerTest(unittest.TestCase):
    def test_rejects_in_v0_62_0_release_ticker_in_top_prose(self):
        doc = (
            LEDE.rstrip()
            + " In `v0.62.0`, [Muse-Glimmer](docs/models/muse-glimmer.md) accepts still images.\n"
        )
        problems = readme_budget.measure(doc)["problems"]
        self.assertTrue(
            any("release" in p.lower() for p in problems),
            f"expected release-ticker problem, got {problems}",
        )

    def test_rejects_new_in_and_version_announcements_in_top_prose(self):
        samples = (
            "New in v0.63.0: faster prefill.",
            "Version `v0.61.0` stops tool call loops.",
            "Release v0.62.0 adds vision.",
            "Since v0.60.0, requests cancel cleanly.",
            "Crucible v0.62.0 runs on Strix Halo.",
            "Crucible (`v0.62`) runs on Strix Halo.",
            "Crucible _v0.62.0_ runs on Strix Halo.",
            "Crucible V0.62.0 runs on Strix Halo.",
        )
        for line in samples:
            with self.subTest(line=line):
                problems = readme_budget.measure(f"# Crucible\n\n{line}\n")["problems"]
                self.assertTrue(
                    any("release" in p.lower() for p in problems),
                    f"expected release guard failure for {line!r}, got {problems}",
                )

    def test_rejects_release_tag_in_non_caption_prose_after_top_table(self):
        doc = (
            LEDE
            + "\n| Model | Pack |\n|---|---|\n| Qwen 4 | `4.08 HQ` |\n\n"
            + "*Copy on `v0.58.2`.*\n"
        )
        problems = readme_budget.measure(doc)["problems"]
        self.assertTrue(
            any("release" in p.lower() for p in problems),
            f"expected release tag failure outside caption, got {problems}",
        )

    def test_rejects_sub_caption_bypass_before_table_and_ticker_in_sub_caption(self):
        before_table = "# Crucible\n\n<sub>As of v0.62.0, Crucible runs on gfx1151.</sub>\n"
        self.assertTrue(
            any("release" in p.lower() for p in readme_budget.measure(before_table)["problems"])
        )

        ticker_caption = (
            LEDE
            + "\n| Model | Pack |\n|---|---|\n| Qwen 4 | `4.08 HQ` |\n\n"
            + "<sub>In v0.62.0, Muse-Glimmer accepts still images.</sub>\n"
        )
        self.assertTrue(
            any("release" in p.lower() for p in readme_budget.measure(ticker_caption)["problems"])
        )

        trailing_prose = (
            LEDE
            + "\n| Model | Pack |\n|---|---|\n| Qwen 4 | `4.08 HQ` |\n\n"
            + "<sub>Top five rows: v0.58.2 sweep.</sub> v0.62.0\n"
        )
        self.assertTrue(
            any("release" in p.lower() for p in readme_budget.measure(trailing_prose)["problems"])
        )

    def test_allows_versions_in_tables_code_fences_and_table_provenance_caption(self):
        doc = (
            LEDE
            + "\n```sh\ngit clone --branch v0.62.0 https://example.org/repo.git\n```\n"
            + "\n| Model | Pack | Prefill |\n|---|---|---:|\n"
            + "| Inkling-2-Mini · `v0.44.28` | `4.09 SAGE` | 1,025 |\n"
            + "| Hy4.1-flash · `v0.62.0` | `4.10` | 741 |\n\n"
            + "<sub>Radeon 8060S, ROCm 10.2. Top rows: v0.58.2 sweep (Dec 25, 2026).</sub>\n\n"
            + "## Install and serve\n\n"
            + "```sh\ngit clone --branch v0.62.0 https://example.org/repo.git\n```\n\n"
            + "## Benchmarks\n\n"
            + "<sub>As of v0.58.2 (Dec 25, 2026): Radeon 8060S, ROCm 10.2.</sub>\n"
        )
        self.assertEqual(readme_budget.measure(doc)["problems"], [])

    def test_allows_model_names_and_hardware_versions_in_top_prose(self):
        doc = (
            "# Crucible\n\n"
            "Crucible runs DeepSeek V4.1, Hy4.1-flash, and C++20 kernels on ROCm 10.2 (`gfx1151`).\n"
        )
        self.assertEqual(readme_budget.measure(doc)["problems"], [])

    def test_real_readme_passes_budget_and_ratchet(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme_budget.LIMITS["sections"], 6)
        self.assertEqual(readme_budget.measure(text)["problems"], [])
        self.assertEqual(readme_budget.ratchet(text), [])


if __name__ == "__main__":
    unittest.main()
