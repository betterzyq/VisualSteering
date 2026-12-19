from collections import Counter
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenbench.steer import nearest, transport, select, metrics, acceptable, solve
from tokenbench.fit import lexicon
from tokenbench.hullu import dual


class BenchTests(unittest.TestCase):
    def test_nearest_on_sphere(self):
        h = torch.tensor([4.,3.,1.,2.],dtype=torch.double)
        A = torch.eye(4,dtype=h.dtype)[:2]
        b = torch.tensor([1.,2.],dtype=h.dtype)
        q = nearest(h,A,b)
        torch.testing.assert_close(q.norm(),h.norm())
        torch.testing.assert_close(A@q,b)
        torch.testing.assert_close(q[2:]/q[2:].norm(),h[2:]/h[2:].norm())
        self.assertIsNone(nearest(h,A,10*b))

    def test_mass_and_donor_ratios(self):
        for z in ([0.,.1],[5.,10.,8.2,6.],[4.,4.1,3.9],[50.,55.,52.]):
            a = torch.tensor(z)
            b = transport(a)
            torch.testing.assert_close(b.logsumexp(0),a.logsumexp(0))
            self.assertEqual(int(b.argmax()),0)
            torch.testing.assert_close(b[1:]-b[1],a[1:]-a[1])

    def test_lexical_gate(self):
        c = {3:Counter(dog=1),4:Counter(dog=3,cat=1),5:Counter(dog=6,cat=1)}
        self.assertEqual(set(lexicon(c,{'dog':1,'cat':2})),{'5'})

    def test_competitor_selection(self):
        args = ([5,2,6,7,8],[4,3.99,3.9,3.7,3],set(),{5,6,7,8},False,
                {5:0,6:0,8:1},[-2,4],False)
        self.assertEqual(select(*args),([8,5,6],False))
        args[2].add(1)
        self.assertEqual(select(*args),([7,5,6],False))
        args[6][0] = -1
        self.assertIsNone(select(*args))

    def test_rescue_once(self):
        args = ([4,8],[4,3.11],set(),{4,8},True,{8:1},[-2,4])
        self.assertEqual(select(*args,False),([8,4],True))
        self.assertIsNone(select(*args,True))
        args[1][1] = 3.09
        self.assertIsNone(select(*args,False))

    def test_guard(self):
        h = torch.ones(40)
        z = torch.tensor([2.,1.,0.,-3.])
        good = metrics(h,h,z,z,[0,1])
        self.assertTrue(acceptable(good))
        for k in ['kl','chord','drift','eos']:
            self.assertFalse(acceptable(dict(good,**{k:1.})))
        self.assertFalse(acceptable(metrics(h,h,z,z,[1,0])))

    def test_actual_hidden_readout(self):
        head = torch.nn.Linear(128,128,bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(128))
        h = torch.ones(128)
        h[3],h[4] = 3.,3.25
        r = solve(head,h,h,[3,4])
        self.assertEqual(r['status'],'ok')
        self.assertEqual(r['emitted'],3)

    def test_dual_weighted_pca(self):
        try:
            import scipy
        except ImportError:
            self.skipTest('Optional dual PCA solver')
        gen = torch.Generator().manual_seed(77)
        x = torch.randn(40,120,generator=gen)
        for w in [None,torch.rand(40,generator=gen)]:
            actual = dual(x,w,5)
            if w is None:
                y = x-x.mean(0)
            else:
                p = w[:,None]/w.sum()
                y = (x-(p*x).sum(0))*p.sqrt()
            ref = torch.linalg.svd(y,full_matrices=False).Vh[:5].T
            torch.testing.assert_close(actual@actual.T,ref@ref.T,atol=2e-5,rtol=2e-5)

    def test_empty_pca(self):
        try:
            import scipy
        except ImportError:
            self.skipTest('Optional dual PCA solver')
        self.assertFalse(dual(torch.zeros(25,10),None,3).any())

    def test_reuse_only_if_no_possible_first_divergence(self):
        from tokenbench.run import reusable
        x = [dict(events=[dict(group=[3,6,5],status='guard')])]
        self.assertFalse(reusable(x,{6}))
        self.assertTrue(reusable(x,{3,5}))

    def test_abstain_on_fit_only(self):
        from tokenbench.abstain import rejected
        self.assertEqual(rejected({'8':[0,0,0,0,0],'4':[1,1,0],'5':[0]}),[8])
