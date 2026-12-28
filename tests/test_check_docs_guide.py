"""Tests of tools/ci/check_docs_guide.py on a small synthetic repository: each rule finds its fault and passes the fixed text."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ci"))

import check_docs_guide as guide  # noqa: E402

GUIDE = "# {0}\n\nWhat {0} does.\n\n## Interface\n\nOne.\n\n## Checks\n\nTwo.\n\n{1}\n"
TREE = {
    "VERSION": "0.9.1\n",
    "Makefile": ".PHONY: test\ntest: build\nbuild:\n\ttrue\n",
    "tools/crucible_cli/bundle.py": 'FAMILIES = ("qwen4", "glm5next")\n',
    "rust/crucible-server/Cargo.toml": "[package]\n",
    "rust/crucible-server/tests/data/cli_options_help.txt": "  --ctx N\n  --streams N\n",
    "engine/model/qwen4/a.h": 'getenv("CRUCIBLE_FAST");\n',
    "engine/model/glm5next/a.h": "//\n",
    "docs/results.json": '{"release": "v0.9.0", "families": [{"name": "Qwen4-35B", "measured_release": "v0.9.0"}]}',
    "README.md": "# Demo\n\nQwen 4 and GLM 5.\n\n[docs](docs/README.md) [engine](engine/README.md) [rust](rust/README.md) [tools](tools/README.md)\n",
    "docs/README.md": "# Documents\n\n## Start\n\n## Models\n\n[Qwen 4](models/qwen4.md) [GLM 5](models/glm5.md) [server](SERVER.md#run-it--now)\n\n[up](../README.md)\n",
    "docs/SERVER.md": "# Server\n\nQwen 4 and GLM 5.\n\n## Run it & now\n\nUse `crucible serve qwen4 --ctx 5` and `CRUCIBLE_FAST=1`. [Home](README.md)\n",
    "docs/models/qwen4.md": "# Qwen 4\n\nMeasured on v0.9.0. [Home](../README.md)\n",
    "docs/models/glm5.md": "# GLM 5\n\n[Home](../README.md)\n",
    "engine/README.md": GUIDE.format("engine", "Qwen 4, GLM 5: [a](model/qwen4/README.md) [b](model/glm5next/README.md) model/ [up](../README.md)"),
    "engine/model/qwen4/README.md": GUIDE.format("qwen4", "[up](../../README.md)"),
    "engine/model/glm5next/README.md": GUIDE.format("glm5next", "[up](../../README.md)"),
    "rust/README.md": GUIDE.format("rust", "Qwen 4, GLM 5: [crucible-server/](crucible-server/README.md) [up](../README.md)"),
    "rust/crucible-server/README.md": GUIDE.format("server", "[up](../README.md)"),
    "tools/README.md": GUIDE.format("tools", "crucible_cli/ [up](../README.md)"),
}


class DocsGuideTests(unittest.TestCase):
    def _build_tree(self, root: Path, changes: dict) -> None:
        tree = dict(TREE)
        for name, value in changes.items():
            if value is None:
                del tree[name]
            else:
                tree[name] = tree[name].replace(*value) if isinstance(value, tuple) else value
        for name, text in tree.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)

    def findings(self, **changes):
        """All findings of the synthetic tree with some files replaced (None removes a file; a pair is old and new text)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_tree(root, changes.pop("files", {}))
            repo = guide.Repo(root)
            return guide.all_findings(repo, repo.edges())

    def rules(self, **files):
        return {(f.rule, f.path) for f in self.findings(files=files.get("files", {}))}

    def test_clean_tree_has_no_finding(self):
        self.assertEqual([], self.findings())

    def test_broken_anchor_and_target(self):
        found = self.rules(files={"docs/SERVER.md": ("## Run it & now", "## Start it")})
        self.assertIn(("link-anchor", "docs/README.md"), found)
        found = self.rules(files={"docs/models/qwen4.md": None})
        self.assertIn(("link-target", "docs/README.md"), found)
        self.assertIn(("family-page", "docs/README.md"), found)

    def test_orphan_no_parent_and_index(self):
        found = self.rules(files={"docs/NEW.md": "# New\n\nText.\n", "engine/model/qwen4/README.md": ("[up](../../README.md)", "")})
        self.assertLessEqual({("reach-orphan", "docs/NEW.md"), ("nav-dead-end", "docs/NEW.md"), ("nav-not-indexed", "docs/NEW.md"),
                              ("nav-no-parent", "engine/model/qwen4/README.md")}, found)

    def test_new_family_needs_a_row_and_guides(self):
        found = self.rules(files={"tools/crucible_cli/bundle.py": 'FAMILIES = ("qwen4", "glm5next", "newmodel")\n'})
        self.assertIn(("family-row", "tools/ci/check_docs_guide.py"), found)
        found = self.rules(files={"tools/crucible_cli/bundle.py": 'FAMILIES = ("qwen4", "glm5next", "inkling2")\n'})
        self.assertLessEqual({("family-page", "docs/README.md"), ("family-engine", "engine/README.md"), ("family-guide", "docs/SERVER.md")}, found)

    def test_wrong_plugin_count(self):
        found = self.rules(files={"docs/SERVER.md": ("Qwen 4 and GLM 5.", "Qwen 4 and GLM 5 are all three plugins.")})
        self.assertIn(("family-count", "docs/SERVER.md"), found)

    def test_crate_without_a_guide(self):
        found = self.rules(files={"rust/crucible-new/Cargo.toml": "[package]\n"})
        self.assertLessEqual({("guide-missing", "rust/crucible-new/README.md"), ("guide-folder", "rust/README.md")}, found)

    def test_references_must_exist(self):
        found = self.rules(files={"docs/SERVER.md": (
            "--ctx 5`", "--ctxx 5`, `CRUCIBLE_FSAT=1`, `make tset`, `engine/model/qwen4/b.h`, `x`")})
        self.assertLessEqual({(r, "docs/SERVER.md") for r in ("ref-flag", "ref-env", "ref-make", "ref-path")}, found)

    def test_prose_rules(self):
        found = self.rules(files={"docs/SERVER.md": ("Qwen 4 and GLM 5.", "In v0.8.0, Qwen 4 got insane \u2014 GLM 5 too.")})
        self.assertLessEqual({(r, "docs/SERVER.md") for r in ("prose-dash", "prose-slang", "ticker-lede")}, found)
        found = self.rules(files={"docs/SERVER.md": ("## Run it & now", "## Run it & now\n\n## News of v0.8.0")})
        self.assertIn(("ticker-heading", "docs/SERVER.md"), found)
        found = self.rules(files={"docs/models/qwen4.md": ("v0.9.0", "v0.7.0")})
        self.assertIn(("stale-measure", "docs/models/qwen4.md"), found)
        row = "\n| Qwen 4 | 9 tok/s, v0.7.0 |\n| GLM 5 | 3 tok/s, v0.7.0 |\n"
        found = [f.line for f in self.findings(files={"README.md": TREE["README.md"] + row}) if f.rule == "stale-measure"]
        self.assertEqual([TREE["README.md"].count("\n") + 2], found, "only the family that the sweep measured can be stale")
        self.assertEqual(set(), self.rules(files={"docs/models/glm5.md": "# GLM 5\n\nMeasured on v0.7.0. [Home](../README.md)\n"}))

    def test_text_in_fences_and_code_is_not_prose(self):
        found = self.findings(files={"docs/SERVER.md": TREE["docs/SERVER.md"] + "\n```text\n# not a heading\n[x](missing.md) insane\n```\n\n`[y](gone.md)`\n"})
        self.assertEqual([], found)

    def test_switch_charters_follow_the_registry(self):
        registry = '  {"CRUCIBLE_FUSE", K::kExactSpeed, "1", "serve", 0},\n  {"CRUCIBLE_ROPE", K::kLayout, "1", "serve", 0},\n  {"CRUCIBLE_FAST", K::kLayout, "1", "layers", 0},\n'
        charter = GUIDE.format("serve", "[up](../README.md)\n\nThe registry (`engine/switches.h`) is the truth.\n\n- Exact-speed: `FUSE`.\n- Layout:\n  `ROPE`.")
        index = ("model/ ", "model/ [serve](serve/README.md) ")
        tree = {"engine/switches.h": registry, "engine/README.md": index}
        self.assertEqual([], self.findings(files={**tree, "engine/serve/README.md": charter}))
        for old, new, name in (("`FUSE`", "`FUSED`", "FUSED"), ("- Layout:\n  `ROPE`.", "", "ROPE"), ("`ROPE`", "`ROPE`, `FAST`", "FAST"), ("- Layout:", "- Numerics:", "ROPE")):
            found = {(f.rule, f.detail) for f in self.findings(files={**tree, "engine/serve/README.md": charter.replace(old, new)})}
            self.assertIn(("ref-switch", name), found)

    def test_a_charter_that_names_no_registry_is_checked_too(self):
        tree = {"engine/switches.h": '  {"CRUCIBLE_RING", K::kLayout, "1", "gfx", 0},\n', "engine/README.md": ("model/ ", "model/ [gfx](gfx/README.md) ")}
        found = {(f.rule, f.detail) for f in self.findings(files={**tree, "engine/gfx/README.md": GUIDE.format("gfx", "[up](../README.md)\n\n- None.")})}
        self.assertEqual({("ref-switch", "RING")}, found)

    def test_example_port_is_the_default_port(self):
        network = 'option_strings: vec!["--port".into()],\n default: Arg::Int(8790),\n'
        fence = "\n```bash\n{0}curl -sS http://127.0.0.1:8000/v1/models\n```\n"
        for start, expected in (("", {("ref-port", "docs/SERVER.md")}), ("crucible serve qwen4 --port 8000\n", set())):
            self.assertEqual(expected, self.rules(files={"rust/crucible-server/src/cli/options/network.rs": network, "docs/SERVER.md": TREE["docs/SERVER.md"] + fence.format(start)}))

    def test_a_build_folder_that_git_ignores_is_no_missing_path(self):
        doc = TREE["docs/SERVER.md"] + "\nThe build writes to `rust/target`, not to `rust/targets`.\n"
        found = [f.detail for f in self.findings(files={".gitignore": "rust/target/\n", "docs/SERVER.md": doc})]
        self.assertEqual(["rust/targets"], found, "a fresh clone has no build folder: CI and a developer machine must agree")

    def test_repeated_paragraph(self):
        text = "The cache keeps the state of each conversation in host memory, so a later turn computes only the tokens that are new to the server and nothing else at all.\n"
        found = self.rules(files={"docs/SERVER.md": TREE["docs/SERVER.md"] + "\n" + text, "docs/models/glm5.md": TREE["docs/models/glm5.md"] + "\n" + text})
        self.assertIn(("dup-paragraph", "docs/models/glm5.md"), found)

    def test_slugs_match_github(self):
        cases = {"## A & B": "a--b", "## `--ctx N` and `x_y`": "--ctx-n-and-x_y", "## 1. Load [it](a.md)!": "1-load-it", "## _Em_ snake_case **B**": "em-snake_case-b", "## Up ## ": "up"}
        for source, slug in cases.items():
            self.assertEqual({slug}, guide.parse("a.md", source).anchors, source)
        self.assertEqual({"x", "x-1", "x-2"}, guide.parse("a.md", "# X\n\n## X\n\n## x\n").anchors)
        self.assertEqual({"t"}, guide.parse("a.md", "---\nname: a\nabout: b\n---\n\n# T\n").anchors)

    def test_ratchet_goes_down_only(self):
        one = [guide.Finding("nav-dead-end", "a.md", 1, "", "m")]
        key = ("nav-dead-end", "a.md", "")
        self.assertEqual(([], []), guide.compare(one, {key: 1}))
        self.assertEqual(1, len(guide.compare(one * 2, {key: 1})[0]))
        problems, stale = guide.compare([], {key: 1})
        self.assertEqual([], problems)
        self.assertIn("stale row", stale[0])
        hard = [guide.Finding("link-anchor", "a.md", 1, "x", "m")]
        self.assertEqual(2, len(guide.compare(hard, {("link-anchor", "a.md", "x"): 1})[0]))

    def test_a_nearer_guide_gives_no_new_finding_to_its_children(self):
        deep = GUIDE.format("deep", "[up](../../../README.md)")
        near = GUIDE.format("model", "[up](../README.md) glm5next/ qwen4/")
        self.assertEqual([], self.findings(files={"engine/model/README.md": near, "engine/README.md": (
            "model/ ", "model/ [m](model/README.md) ")}))
        self.assertIn(("nav-not-indexed", "engine/model/qwen4/x/README.md"), self.rules(files={"engine/model/qwen4/x/README.md": deep}))

    def test_cli_baseline_strict_and_broken_anchor_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            baseline = Path(tmp) / "baseline.tsv"
            self._build_tree(root, {"docs/NEW.md": "# New\n\nText.\n"})
            self.assertEqual(0, guide.main(["--root", str(root), "--baseline", str(baseline), "--init-baseline"]))
            self.assertEqual(0, guide.main(["--root", str(root), "--baseline", str(baseline), "--strict"]))
            # Plant a broken heading anchor and confirm the CLI fails closed with exit 1.
            server_doc = root / "docs/SERVER.md"
            server_doc.write_text(server_doc.read_text(encoding="utf-8").replace("## Run it & now", "## Start it"), encoding="utf-8")
            self.assertEqual(1, guide.main(["--root", str(root), "--baseline", str(baseline)]))


if __name__ == "__main__":
    unittest.main()
