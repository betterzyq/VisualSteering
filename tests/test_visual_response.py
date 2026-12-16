import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from response.space import unit, tangent, spaces, projection, random_projection
from paired.geometry import axes


class Space(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = unit(torch.randn(12))
        self.a = torch.randn(3,7).softmax(1)*.4
        self.v = torch.randn(3,7,4)
        self.s = torch.randn(7)
        self.W = torch.randn(12,12)

    def test_head_sum_matches_old_semantic(self):
        m = spaces(self.a,self.v,self.s,self.W,'head')
        old, _ = axes(self.x,self.a,self.v,self.s,self.W)
        torch.testing.assert_close(unit(tangent(self.x,m[:3].sum(0))),old[0])

    def test_patch_centering(self):
        m = spaces(self.a,self.v,self.s,self.W,'patch')
        self.assertLess(m.sum(0).norm().item(),1e-5)
        self.assertEqual(m.shape,(7,12))

    def test_projection(self):
        g = unit(torch.randn(12))
        m = spaces(self.a,self.v,self.s,self.W,'patch')
        d = projection(self.x,m,g)
        self.assertGreater(float(d@g),0.)
        for z in [d,random_projection(self.x,g,4,27)]:
            self.assertLess(abs(float(z@self.x)),1e-5)
            self.assertAlmostEqual(z.norm().item(),1.,places=5)
