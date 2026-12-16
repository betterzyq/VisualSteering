import math
import unittest
import numpy as np
import torch

from paired.geometry import axes, rotate, ANGLE, checks, ENDPOINTS
from paired.audit import sample
from clk.fit import Training


class Geometry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.h = torch.randn(12)
        self.a = torch.rand((3, 7)).softmax(1)*0.7
        self.v = torch.randn(3, 7, 4)
        self.s = torch.arange(7).float()
        self.proj = torch.randn(12, 12)

    def test_differential(self):
        u, info = axes(self.h, self.a, self.v, self.s, self.proj)
        self.assertEqual(info['rank'], 2)
        p = self.a.double()/.7
        f = ((self.s-self.s.mean())/self.s.std(unbiased=False)).double()

        def readout(t):
            mass = self.a.sum(1, keepdim=True)
            probs = (p.log()+t*f).softmax(1)
            return self.proj.double() @ torch.einsum(
                'hk,hkd->hd', mass*probs, self.v.double()).flatten()

        d = (readout(.001)-readout(-.001))/.002
        x = self.h.double()/self.h.double().norm()
        d -= x.dot(d)*x
        torch.testing.assert_close(d/d.norm(), u[0].double(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(u@u.T, torch.eye(2), atol=1e-5, rtol=1e-5)

    def test_chord_and_equivalence(self):
        u, _ = axes(self.h, self.a, self.v, self.s, self.proj)
        for w in list(ENDPOINTS.values()) + [(1, 1), (-1, -1)]:
            y, info = rotate(self.h, u, w, ANGLE)
            self.assertEqual(info['status'], 'ok')
            self.assertAlmostEqual(info['chord'], .04, places=6)
            a = torch.tensor(w).float()
            z = self.h + self.h.norm()*math.tan(ANGLE)*(a/a.norm()@u)
            torch.testing.assert_close(y, z/z.norm()*self.h.norm())
            _, fp = rotate(self.h.half(), u, w, ANGLE)
            self.assertEqual(fp['status'], 'ok')
        self.assertEqual(len(checks()), 8)

    def test_degenerate(self):
        u, info = axes(self.h, self.a, self.v, self.s*0, self.proj)
        self.assertEqual(info['rank'], 1)
        self.assertEqual(rotate(self.h, u, (1, 0), ANGLE)[1]['status'], 'degenerate')
        self.assertEqual(rotate(self.h, u, (0, 1), ANGLE)[1]['status'], 'ok')
        _, info = axes(self.h, self.a*0, self.v, self.s, self.proj)
        self.assertEqual(info['rank'], 0)

    def test_sampling(self):
        ids = np.arange(40)
        d = Training(ids, np.repeat('same', 40), np.tile([-1,1,1,-1],10),
                     np.tile([1,-1,1,-1],10), None, None)
        margins = ids.astype(float)
        idx, pairs = sample(d, margins)
        self.assertNotIn(0, idx)
        self.assertEqual(len(set(idx)), 32)
        self.assertEqual(len(pairs), 16)
        self.assertEqual(idx, sample(d, margins)[0])
        self.assertTrue(all(d.group(g)[idx[k::4]].all()
                            for k, g in enumerate(['FP', 'FN', 'TP', 'TN'])))


class Suffix(unittest.TestCase):
    def test_suffix_isolation(self):
        from types import SimpleNamespace
        from paired.run import suffix

        class Block:
            def __call__(self, x, **kw):
                self.last = x.clone()
                assert kw['past_key_value'] is None and not kw['use_cache']
                return (2*x,)

        blocks = [Block() for i in range(32)]
        language = SimpleNamespace(layers=blocks, norm=torch.nn.Identity())
        model = SimpleNamespace(model=SimpleNamespace(language_model=language),
                                lm_head=torch.nn.Identity())
        data = {'states': torch.ones(1, 3, 4), 'kwargs': {}}
        z = suffix(model, data, torch.arange(4))
        np.testing.assert_array_equal(z, np.arange(4)*512)
        self.assertTrue(torch.all(blocks[23].last[:, :-1] == 1))
        self.assertTrue(torch.all(data['states'] == 1))
        np.testing.assert_array_equal(suffix(model, data, torch.ones(4)), np.full(4, 512))

    def test_readout(self):
        from paired.run import readout, YES, NO
        z = np.zeros(32064)
        z[YES] = z[NO] = 1.
        self.assertTrue(readout(z)['tie'])
        self.assertEqual(readout(z)['token'], min(YES, NO))
        z[2] = 3.
        self.assertEqual(readout(z)['token'], 2)


class Oracle(unittest.TestCase):
    def test_union_deduplicates_different_actions(self):
        from paired.report import opportunity
        right = np.array([False, False, True, True])
        truth = np.array([1, -1, 1, -1])
        answers = np.array([[1, 1], [1, 0], [1, 1], [0, 1]])
        self.assertEqual(opportunity(right, truth, answers), {'fixable': 1, 'at_risk': 1})
