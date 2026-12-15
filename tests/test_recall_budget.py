import itertools
from fractions import Fraction
from pathlib import Path
import random
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from recall_prefix import boundary, opportunities, read, CONFIG, trajectory
from recall_policy import (bounds, strict, training, fit, predict, choose, calibrate,
                           bootstrap, stop, sums, knapsack)

CFG = read(CONFIG)


def point(h, n, true, t, sentences=1, d=10):
    return dict(t=t, words=t, H=h, N=n, T=true, D=d, empty=0, x=[t, sentences]+[0]*9)


def row(base, *ends, group=0):
    return dict(base=base, ends=list(ends), component=group)


class Online(unittest.TestCase):
    def test_conservative_boundaries(self):
        for text in ("Dr.", "Mr.", "e.g.", "I saw 3.", "U.S.", "just text"):
            self.assertFalse(boundary(text))
        for text in ("Is it here?", "A person!", "A car.", "Trees..."):
            self.assertTrue(boundary(text))

    def test_future_deleted(self):
        ids = [10, 11, 12, 13, 14, 2]
        text = {10: "Hi!", 11: " A car is near a large green house with two doors and",
                12: " several windows.", 13: "!", 14: " A bus."}
        def extract(ids, top):
            return list(opportunities(ids, top, lambda seq: "".join(text[j] for j in seq),
                                      lambda s: [w for w in ("car", "bus") if w in s], {11}, CFG))
        top = [list(range(i, i+10)) for i in range(6)]
        full = extract(ids, top)
        short = extract(ids[:3], top[:3])
        self.assertEqual([p[0] for p in full], [3, 5])
        self.assertEqual(full[:1], short)
        self.assertEqual(full[0][1][1], 2)
        self.assertEqual(full[0][1][4:6], [1, 1])
        model = dict(coef=np.ones((11, 2)).tolist(), mean=[0]*11, std=[1]*11, bias=[1, 2])
        self.assertEqual(predict(full[0][1], model), predict(short[0][1], model))
        self.assertEqual(extract([10, 2], top), [])

    def test_window(self):
        x = trajectory([1, 2, 3], [[9, 2], [1, 5], [5, 2]], {1, 2, 5}, 2)
        self.assertEqual(x, [.5, 1/3, 1., 2])

    def test_first_stop_and_no_stop(self):
        b, p, q = point(1, 3, 2, 80), point(0, 2, 1, 30), point(1, 3, 2, 40, 2)
        r = row(b, p, q)
        self.assertIs(choose(r, "words", 30, {}), p)
        self.assertIs(choose(r, "sentences", 2, {}), q)
        self.assertIs(choose(row(b), "sentences", 1, {}), b)
        self.assertIs(choose(r, "A", None, {}), b)
        model = dict(coef=[[0., 0.]], mean=[0], std=[1], bias=[-2, 0])
        self.assertFalse(stop([1], "B", 2, {"B": model}))
        model["bias"] = [1, 2]
        self.assertFalse(stop([1], "B", 2, {"B": model}))
        self.assertTrue(stop([1], "B", 1, {"B": model}))


class Offline(unittest.TestCase):
    def test_against_enumeration(self):
        rng = random.Random(994)
        for _ in range(15):
            rows = [row(point(rng.randrange(2, 6), 10, 4, 80, d=50),
                        point(rng.randrange(2), 3, 2, 30), point(rng.randrange(3), 6, 3, 55))
                    for _ in range(4)]
            all_choices = [sums(ps) for ps in itertools.product(*[r["ends"]+[r["base"]] for r in rows])]
            best = min(Fraction(q["H"], q["N"]) for q in all_choices if q["T"] >= 14)
            m = bounds(rows, CFG)["global"]
            self.assertEqual(Fraction(m["H"], m["N"]), best)
            self.assertGreaterEqual(m["T"], 14)

    def test_zero_denominator_and_ties(self):
        self.assertEqual(knapsack([{(0, 0, 0), (0, 1, 5)}], 0, 0, 1), (1, 0, 1, 5))
        b = point(1, 3, 1, 50)
        self.assertIs(strict(row(b, point(1, 3, 1, 30), point(0, 1, 0, 20))), b)
        self.assertEqual(strict(row(b, point(0, 1, 1, 20), point(0, 2, 1, 30)))["N"], 2)

    def test_equal_image_weights(self):
        b, p, q = point(2, 6, 2, 90), point(0, 2, 1, 30), point(1, 4, 2, 60)
        rows = [row(b, p, q), row(b, p)]
        _, y, w = training(rows, .25, 7)
        np.testing.assert_allclose(w, [.5, .5, 1.])
        np.testing.assert_allclose(y[:2], [[1, 1], [0, .5]])
        self.assertTrue(np.isfinite(fit(rows, .25, 7, 1)["coef"]).all())

    def test_calibration_and_cluster_resampling(self):
        b = point(2, 8, 3, 80)
        rows = [row(b, point(0, 3, 2, 30), point(1, 6, 3, 50, 2), group=i//2) for i in range(4)]
        cfg = dict(CFG, grids={"sentences": [1, 2, None], "words": [30, None]}, bootstrap=100)
        chosen, simple, _ = calibrate(rows, {}, cfg)
        self.assertEqual(chosen, {"sentences": 2, "words": None})
        self.assertEqual(simple, "sentences")
        base = [b]*4
        policies = dict(original=base, A=base, sentences=base, B=[r["ends"][1] for r in rows])
        scores, ci = bootstrap(rows, policies, simple, cfg)
        self.assertEqual(ci[0]["clusters"], 2)
        self.assertAlmostEqual(ci[0]["low"], 1/6-1/4)
        self.assertEqual(scores["B"]["new_hallucinated"], 0)
        self.assertEqual(scores["B"]["saved"], 120)
