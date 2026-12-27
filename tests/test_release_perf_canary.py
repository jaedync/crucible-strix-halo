"""Keep release IDs in sync with the public server defaults."""
import unittest
from unittest.mock import Mock

from tools.crucible_cli.bundle import FAMILIES
from tools.release_perf_canary import MODELS, pool_stats


class ReleaseModels(unittest.TestCase):
    def test_snapshot_models_do_not_report_a_paged_pool(self):
        client = Mock()
        snapshot = {"object": "crucible.kv_pool", "schema_version": 1, "supported": False}
        client.json.return_value = snapshot
        for name in ("inkling2", "muse_glimmer"):
            client.model = MODELS[name]
            self.assertEqual(pool_stats(client), snapshot)
        client.model = MODELS["hy4flash"]
        with self.assertRaisesRegex(ValueError, "paged"):
            pool_stats(client)

    def test_model_defaults(self):
        self.assertCountEqual(MODELS, FAMILIES)
        self.assertEqual(MODELS["inkling2"], "inkling2-mini")
        self.assertEqual(MODELS["muse_glimmer"], "muse-glimmer-1.5-30b")
        self.assertEqual(MODELS["hy4flash"], "Hy4.1-flash")
