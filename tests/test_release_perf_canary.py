"""Keep release IDs in sync with the public server defaults."""
import unittest

from tools.crucible_cli.bundle import FAMILIES
from tools.release_perf_canary import MODELS


class ReleaseModels(unittest.TestCase):
    def test_model_defaults(self):
        self.assertCountEqual(MODELS, FAMILIES)
        self.assertEqual(MODELS["inkling2"], "inkling2-mini")
        self.assertEqual(MODELS["muse_glimmer"], "muse-glimmer-1.5-30b")
        self.assertEqual(MODELS["hy4flash"], "Hy4.1-flash")
