from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage9_data import validate


class SplitTests(unittest.TestCase):
    def test_id_and_hash_exclusion(self):
        row = {"image_id": 1, "image_sha256": "a"}
        validate([row], {2}, {"b"})
        for data, ids, hashes in (([row], {1}, set()), ([row], set(), {"a"}),
                                  ([row, dict(row, image_id=3)], set(), set())):
            with self.assertRaises(ValueError):
                validate(data, ids, hashes)
