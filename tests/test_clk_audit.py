import unittest
import numpy as np
from test_clk_fit import training
from clk.geometry import rotate
from audit_cross_layer import distance_check


class Distances(unittest.TestCase):
    def test_chord(self):
        rng = np.random.default_rng(126)
        U = np.linalg.qr(rng.normal(size=(20,6)))[0]
        for h,g in zip(training().x,training().h):
            a,z = U.T@g,U.T@h
            gap = .25*(np.linalg.norm(a)*np.linalg.norm(z)-a@z)
            y,reason = rotate(h,U,g,-g@h,gap,2)
            self.assertEqual(reason,'proposal')
            lower,required,direction = distance_check(h,U,g,gap)
            self.assertLessEqual(lower,required+1e-12)
            self.assertAlmostEqual(required,np.linalg.norm(y-h)/np.linalg.norm(h))
            np.testing.assert_allclose(direction,(y-h)/np.linalg.norm(y-h),atol=1e-10)
