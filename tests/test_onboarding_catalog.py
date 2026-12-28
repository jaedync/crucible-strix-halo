"""Tests for the synced multi-family model catalog and `./crucible models` CLI."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from dataclasses import replace

from crucible_cli import cli, machine, packs  # noqa: E402
from crucible_cli.host import Host  # noqa: E402


def _parse_rust_catalog():
    src = (ROOT / "rust/crucible-server/src/cli/catalog.rs").read_text(encoding="utf-8")
    _, body = src.split("pub const CATALOG:", 1)
    body = body.split("];", 1)[0]
    blocks = re.findall(r"CatalogEntry\s*\{(.*?)\n\s*\}", body, re.S)
    entries = []
    for block in blocks:
        def str_field(name):
            m = re.search(rf'\b{name}:\s*"([^"]*)"', block)
            assert m, f"missing {name} in {block}"
            return m.group(1)

        def int_field(name):
            m = re.search(rf'\b{name}:\s*(\d+)', block)
            assert m, f"missing {name} in {block}"
            return int(m.group(1))

        def bool_field(name):
            m = re.search(rf'\b{name}:\s*(true|false)', block)
            assert m, f"missing {name} in {block}"
            return m.group(1) == "true"

        def mods_field():
            m = re.search(r'\bmodifiers:\s*&\[([^\]]*)\]', block)
            assert m, f"missing modifiers in {block}"
            return tuple(re.findall(r'"([^"]*)"', m.group(1)))

        entries.append((
            str_field("alias"),
            str_field("family"),
            str_field("display_name"),
            str_field("repo"),
            str_field("revision"),
            str_field("bpw"),
            int_field("min_ram_gb"),
            str_field("ram_tier"),
            int_field("disk_gb"),
            str_field("license"),
            mods_field(),
            bool_field("default_pick"),
        ))
    return entries


class OnboardingCatalogTest(unittest.TestCase):
    def test_python_and_rust_catalogs_are_in_sync(self):
        rust_entries = _parse_rust_catalog()
        py_entries = [
            (
                m.alias,
                m.family,
                m.display_name,
                m.repo,
                m.revision,
                m.bpw,
                m.min_ram_gb,
                m.ram_tier,
                m.disk_gb,
                m.license,
                m.modifiers,
                m.default_pick,
            )
            for m in packs.CATALOG
        ]
        self.assertGreaterEqual(len(py_entries), 13)
        self.assertEqual(py_entries, rust_entries)
        self.assertEqual(set(packs.PACKS.keys()), {"4.05", "3.05", "4.18"})
        self.assertEqual(packs.resolve_catalog("QWEN4").alias, "qwen4")
        self.assertIsNone(packs.resolve_catalog("nonexistent-model"))

    def test_the_numbers_of_the_picker_count_up_from_one(self):
        for name, picks in packs.PICKS.items():
            with self.subTest(name=name):
                # Linux shows less memory than the machine has.
                fit = machine.fit((int(name.split()[0]) - 3) * 1024 ** 2)
                self.assertEqual(fit.name, name)
                text = cli._picker_text(fit)
                numbers = [int(n) for n in re.findall(r"^ *(\d+)\) ", text, re.M)]
                self.assertEqual(numbers, list(range(1, len(picks) + 1)))

    def test_the_modifiers_name_the_vision_and_draft_support_of_the_family(self):
        vision = {m.family for m in packs.CATALOG if "vision" in m.modifiers}
        self.assertEqual(vision, {m.family for m in packs.CATALOG} - {"inkling2"})
        self.assertIn("MTP-5/3", packs.CATALOG_BY_ALIAS["nemochonk"].modifiers)

    def test_cli_models_text_and_json_output(self):
        lines = []
        host = replace(Host.real(), out=lines.append)
        code = cli.main(["models"], host=host)
        self.assertEqual(code, 0)
        text = "\n".join(lines)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        for alias in ("qwen4", "flash-next", "nemochonk", "inkling2", "muse-glimmer", "glm5", "deepseek"):
            self.assertIn(alias, text)

        json_lines = []
        host_json = replace(Host.real(), out=json_lines.append)
        code = cli.main(["models", "--json"], host=host_json)
        self.assertEqual(code, 0)
        data = json.loads("\n".join(json_lines))
        self.assertEqual(len(data["models"]), len(packs.CATALOG))
        aliases = [m["alias"] for m in data["models"]]
        self.assertEqual(aliases, [m.alias for m in packs.CATALOG])
        nemo = data["models"][aliases.index("nemochonk")]
        self.assertEqual(nemo["family"], "nemochonk")
        self.assertEqual(nemo["revision"], "9cd610c3f4de49ebdaed5ca745acee74757713d6")
        self.assertIn(f"{nemo['repo']}@{nemo['revision']}", text)


if __name__ == "__main__":
    unittest.main()
