"""The calibration file contains only prefill frequencies, never text or continuation routes."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import route_bias_fit as routes


class ExpertProfile(unittest.TestCase):
    def generate(self, records):
        with tempfile.TemporaryDirectory() as root:
            trace = Path(root) / 'profile.crtd'
            routes.write_route_dump(trace, records)
            return subprocess.run([sys.executable, str(TOOLS / 'expert_profile.py'), str(trace)],
                                  check=False, text=True, capture_output=True)

    def test_prefill_only_and_weighted(self):
        rows = (routes.RowMeta(2, 0, 0, 29),) * 2
        record = routes.RouteRecord(3, routes.PASS_FLAG_PREFILL, rows, ((9, 3), (3, 4)))
        reply = routes.RouteRecord(1, 0, rows, ((2, 8), (2, 8)))
        result = self.generate([record, reply])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ['29	3	3	255', '29	3	4	128', '29	3	9	128'])

    def test_top_routes_per_token_and_missing_data(self):
        row = routes.RowMeta(2, 0, 0, 47)
        records = [routes.RouteRecord(i, routes.PASS_FLAG_PREFILL, (row,), ((4, 5),)) for i in range(28)]
        result = self.generate(records)
        self.assertEqual(len(result.stdout.splitlines()), 32, result.stderr)
        self.assertIn('prefill', self.generate([]).stderr)
