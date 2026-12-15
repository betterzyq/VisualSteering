from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from visual_coverage_probe import (folds, shuffled, ridge, linear, remaining, nested,
                                   decide, screen, summaries, calibrate, predict_fold)


class ProbeTests(unittest.TestCase):
    def test_group_and_mismatch(self):
        f = folds(np.repeat(np.arange(500), 2))
        self.assertTrue((f[::2] == f[1::2]).all())
        self.assertEqual(np.bincount(f).tolist(), [200]*5)
        p = shuffled(f)
        self.assertEqual(sorted(p), list(range(1000)))
        self.assertTrue((f[p] == f).all() and (p != np.arange(1000)).all())
        np.testing.assert_array_equal(p, shuffled(f))

    def test_sparse_prior_and_mask(self):
        x = np.eye(10)
        y = np.zeros((10, 3))
        y[:2, 0] = 1
        y[:4, 1] = 1
        score = linear(ridge(x, y), x[0])
        self.assertAlmostEqual(score[0], 3/12)
        self.assertAlmostEqual(score[2], 1/12)
        np.testing.assert_allclose(remaining(score, np.array([1, 0, 1])), [score[1]]*2)

    def test_no_training_leak(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(100, 12))
        y = rng.integers(2, size=(100, 8))
        f = folds(np.repeat(np.arange(50), 2))
        test = f == 3
        changed = y.copy()
        changed[test] = 1 - changed[test]
        np.testing.assert_allclose(nested(x, y, f)[test], nested(x, changed, f)[test])
        text = rng.normal(size=(100, 7))
        mentioned = rng.integers(2, size=y.shape)
        mask = np.ones(100, bool)
        target = rng.integers(2, size=100)
        result = predict_fold(x, y, f, text, mentioned, mask, target, 3)
        target[test] = 1-target[test]
        alt = predict_fold(x, changed, f, text, mentioned, mask, target, 3)
        for name in ("text", "image", "mismatch"):
            np.testing.assert_allclose(result[0][name], alt[0][name])

    def test_screen_requires_all_comparisons(self):
        s = {k: dict(CHAIRi=.14, recall=.79) for k in ("fixed5","text","image","mismatch")}
        self.assertFalse(screen(s)["advance"])
        s["image"]["CHAIRi"] = .13
        self.assertTrue(screen(s)["advance"])
        s["mismatch"]["CHAIRi"] = .12
        self.assertFalse(screen(s)["advance"])

    def test_policy_and_cost(self):
        def p(h,n,t,w):
            return dict(H=h, N=n, T=t, D=10, t=w, words=w, empty=0)
        r = dict(four=p(0,2,1,40), five=p(1,4,1,50), base=p(2,5,1,70), has4=True, component=1)
        rows = [r, dict(r,has4=False)]
        selected = decide(rows, np.array([.8,.9]), .8)
        self.assertEqual(selected,[r["four"],r["five"]])
        s = summaries(rows, {"image":selected}, 20)[0]["image"]
        self.assertEqual((s["short_vs5"],s["supported_loss_vs5"],s["extra_loss_vs5"]), (1,1,0))
        self.assertEqual(calibrate(rows, np.array([.8,.9]))[0], .8)
        r["base"]["T"]=3
        self.assertFalse(calibrate(rows, np.array([.8,.9]))[1])
