from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from visual_coverage_data import cut, pool, reserve, tower_keys, verify_row, CFG


class DataTests(unittest.TestCase):
    def test_fallback_and_first_opportunity(self):
        row = dict(ends=[{"x": [20, 4]}, {"x": [30, 4]}], base={})
        self.assertIs(cut(row, 4), row["ends"][0])
        self.assertIs(cut(row, 5), row["base"])

    def test_same_component_does_not_match_other_image(self):
        a = dict(image_id=2, component=1, split="fit")
        with self.assertRaises(ValueError):
            verify_row(a, dict(a, image_id=1), {"t": 2}, {"t": 2})
        with self.assertRaises(ValueError):
            verify_row(a, a, {"t": 2}, {"t": 3})

    def test_only_tower(self):
        self.assertEqual(tower_keys({"vision_tower.a": "s", "language_model.x": "s"}), {"a": "vision_tower.a"})

    def test_remove_cls(self):
        x = np.ones((1, 577, 1024), np.float32)
        x[:, 0] = 999
        self.assertTrue((pool(x) == 1).all())
        with self.assertRaises(ValueError):
            pool(x[:, :-1])

    def test_no_second_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"claim"
            reserve(path)
            with self.assertRaises(FileExistsError):
                reserve(path)
        self.assertEqual(CFG["n"]["fit"], 1000)
