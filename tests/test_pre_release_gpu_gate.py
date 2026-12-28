"""Check the release plan against the installed bundle contract."""
import re
import unittest
from pathlib import Path

from tools import pre_release_gpu_gate as gate
from tools.crucible_cli.bundle import FAMILIES


class ReleasePlan(unittest.TestCase):
    def test_the_default_qwen_binary_is_the_output_of_the_make_target(self):
        makefile = (Path(__file__).resolve().parents[1] / "Makefile").read_text()
        output = re.search(r"^qwen4-engine: (\S+)$", makefile, re.M)[1]
        self.assertEqual(gate.parse(["--plan", "--models", "qwen4"]).qwen_bin, Path(output))

    def test_all(self):
        args = gate.parse(["--plan", "--models", "all"])
        steps = {row["name"]: row["argv"] for row, _ in gate.steps(args)}
        self.assertCountEqual(args.models, FAMILIES)
        self.assertEqual(len(steps), 1 + 3 * len(FAMILIES))
        inkling = steps["parity:inkling2"]
        self.assertEqual(inkling[inkling.index("--parity-spec-max-concurrency") + 1], "1")
        self.assertIn("--require-dflash", steps["parity:muse_glimmer"])
        for name in FAMILIES:
            self.assertTrue(any(s.endswith(f"libcrucible_{name}.so") for s in steps["spills"]))
            self.assertIn(name, steps[f"perf:{name}"])
            self.assertIn(name, steps[f"parity:{name}"])
            if name in gate.HOOKS:
                self.assertEqual(steps[f"kld:{name}"], [f"<{name}_kld_hook>"])
