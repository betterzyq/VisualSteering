from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage10_pool import components
from stage10_features import signals, word_ends
from stage10_stats import lock, evaluate, metrics, matched, intervals
from stage10_evaluate import slices


class EventTest(unittest.TestCase):
    def test_connected_pairs_cover_split(self):
        truth = {i: {str(i % 3)} for i in range(20)}
        groups = list(components(list(truth), truth, truth, random.Random(14)))
        self.assertEqual(sorted(i for a, b, _ in groups for i in (a, b)), list(truth))

    def test_subword_boundary(self):
        pieces = ["▁book", "case", "▁book", ".", "▁table", "</s>"]
        self.assertFalse(word_ends(pieces, 0))
        self.assertTrue(word_ends(pieces, 2))
        self.assertTrue(word_ends(pieces, 4))

    def test_advantage_against_best_other(self):
        z = torch.tensor([[0., 2., 1.], [1., 5., 0.]])
        p, gap = signals(z, torch.tensor([0, 1]), torch.tensor([1, 2]))
        self.assertEqual(gap.tolist(), [1., -5.])
        self.assertTrue(torch.allclose(p, z.log_softmax(1)[[0, 1], [1, 2]]))

    def test_classes_do_not_leak_into_fit(self):
        data = [{"label": label, "split": split} for label in ("dog", "cat")
                for split in ("fit", "calibration", "validation")]
        groups = slices(data, {"held_out": ["dog"]})
        self.assertEqual([len(x) for x in groups.values()], [1, 1, 1, 1])
        self.assertEqual(groups["held"][0]["label"], "dog")


class DiagnosticTest(unittest.TestCase):
    def test_tied_average_precision(self):
        out = metrics([True, False, False, True], [.6]*4, .6, 10)
        self.assertEqual((out["auroc"], out["auprc"], out["tpr"]), (.5, .5, 0.))
        self.assertAlmostEqual(out["ece"], .1)

    def test_one_operating_point_and_clustered_differences(self):
        rows = [{"x": [0.]*6 + [float(bad)] + [0.]*5, "component": i, "bad": bad, "token": 2}
                for i in range(30) for bad in (True, False)]
        cfg = dict(l2=1., max_fpr=.05, seed=3, bootstrap=100, bins=10)
        models = lock(rows, rows, cfg)
        result = evaluate(rows, models, cfg)
        self.assertEqual(result["full"]["threshold"], models["full"]["cutoff"])
        self.assertEqual(result["full"]["tpr"], 1.)
        self.assertEqual(result["full"]["fpr"], 0.)
        self.assertEqual(matched(rows, models, cfg)["full"]["ci95"], [1., 1.])
        self.assertEqual(intervals(rows, models, cfg)["confidence"]["ci95"], [1., 1.])
        self.assertEqual(matched(rows, models, cfg)["text"]["concordance"], .5)

    def test_absent_positives_not_zero_recall(self):
        self.assertIsNone(metrics([False], [.1], .8, 10)["tpr"])
