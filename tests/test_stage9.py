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


class PolicyTests(unittest.TestCase):
    def test_orthogonal_choices(self):
        from stage9_run import select
        a, b = {"best": 2, "non_eos": [4, 7]}, {"best": 5, "non_eos": [5, 8]}
        self.assertEqual([select(k, a, b, 2) for k in ("baseline", "stop", "content", "repo")], [2, 4, 2, 5])
        self.assertEqual([select(k, b, a, 2) for k in ("baseline", "stop", "content", "repo")], [5, 2, 4, 2])

    def test_eos_gap_and_log_odds(self):
        from stage9_run import scores
        import torch
        s = scores(torch.tensor([2., 1., 3., 2.5]), 2, {"yes": 0, "no": 1}, 3)
        self.assertEqual(s["eos_gap"], .5)
        self.assertLess(s["eos_logodds"], s["eos_gap"])
        self.assertEqual(s["non_eos"], [3, 0])

    def test_tied_logits_keep_distinct_runner(self):
        from stage9_run import scores
        import torch
        out = scores(torch.ones(6), 2, {"yes": 0, "no": 1}, 3)
        self.assertEqual(out["non_eos"][0], 0)
        self.assertEqual(len(set(out["non_eos"])), 2)


class CalibrationTests(unittest.TestCase):
    def test_single_bias_tie_and_prefix(self):
        from stage9_score import stop_ids
        row = {"steps": [{"clean": {"eos": z, "non_eos": [3, 7], "non_eos_logits": [5., 4.]}}
                         for z in (1., 3., 6.)]}
        self.assertEqual(stop_ids(row, 0, 2), [3, 3, 2])
        self.assertEqual(stop_ids(row, 2, 2), [3, 2])
        self.assertEqual(stop_ids(row, 2, 4), [3, 3, 4])

    def test_first_disagreement(self):
        from stage9_score import first_difference
        self.assertEqual(first_difference([6, 7], [6, 2], 2), "eos")
        self.assertEqual(first_difference([6, 7, 2], [6, 9, 2], 2), "content")
        self.assertEqual(first_difference([6, 2], [6, 2], 2), "identical")


class SuiteTests(unittest.TestCase):
    def test_frozen_arm_names(self):
        from stage9_run import suite_arms, CONFIG, load_json
        cfg = load_json(CONFIG)
        self.assertEqual(suite_arms(cfg, "pairs"), cfg["pair_arms"])
        self.assertEqual(suite_arms(cfg, "caption"), cfg["caption_arms"])
