from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage8_audit import geometry, truncate, origin


class AuditTests(unittest.TestCase):
    def test_binding_needs_reachability(self):
        step = {"rho": 1, "epsilon_v": .25, "plan": {"direction_norm": 1, "gap": .5, "parallel_norm": .5}}
        self.assertEqual(geometry(step), (True, False))
        self.assertEqual(geometry(dict(step, epsilon_v=.1)), (True, True))
        self.assertEqual(geometry(dict(step, rho=.1, epsilon_v=.1)), (False, False))

    def test_content_cap(self):
        self.assertEqual(truncate([4, 5, 6, 2], [7, 2], 2), [4])
        self.assertEqual(truncate([4, 2], [4, 5, 2], 2), [4])
        self.assertEqual(truncate([4, 5], [2], 2), [])
        with self.assertRaises(ValueError):
            truncate([4], [5], 2)

    def test_origin_once(self):
        self.assertEqual(origin({"shared_decode_primary": "baseline", "reused_from": {}}), "pope")
        self.assertEqual(origin({}), "independent")
