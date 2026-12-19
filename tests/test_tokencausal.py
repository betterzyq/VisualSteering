import sys
from pathlib import Path
import unittest
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokencausal.screen import first,indicators
from tokencausal.solve import axes,runner,solve,check
from tokencausal.decode import fork
from tokencausal.measure import totals,paired
from transformers import DynamicCache


class TokenTests(unittest.TestCase):
    vocab = {'5':dict(label='dog',idx=0),'6':dict(label='dog',idx=0),'8':dict(label='cat',idx=1)}

    def test_no_lookahead(self):
        for suffix in [[],[4],[2],[5,7]]:
            self.assertEqual(first([3,5]+suffix,self.vocab,[-3,0],-2),1)
        self.assertIsNone(first([3,5,6],self.vocab,[-2,0],-2))

    def test_first_only(self):
        r = [dict(ids=[5,5,8],id=1)]
        d = indicators(r,self.vocab,[[-3,-3]],{'1':{'union':['cat']}},-2)
        self.assertEqual((d['correct'],d['false'],d['alarms']),(1,0,1))
        self.assertEqual(d['recall'],.5)

    def test_competitor(self):
        z = torch.zeros(13)
        z[[5,2,6,8,9]] = torch.tensor([5.,4.8,4.,3.,2.])
        self.assertEqual(runner(z,5,{5,6,8,9},self.vocab,[-3,-3],-2),9)
        self.assertEqual(runner(z,5,{5,6,8,9},self.vocab,[-3,3],-2),8)
        z[5] = 4.8
        self.assertIsNone(runner(z,5,{5,6,8,9},self.vocab,[-3,3],-2))

    def test_sphere_and_protection(self):
        torch.manual_seed(77)
        x = torch.randn(32)
        x /= x.norm()
        a = torch.randn(32)
        B = torch.randn(8,32)
        d = axes(x,a,B)['protected']
        self.assertLess(abs(x@d),1.e-5)
        self.assertLess((B@d).abs().max(),1.e-5)
        self.assertGreater(a@d,0)

    def test_gradient_action(self):
        x = torch.zeros(1,1,32)
        x[0,0,-1] = 10.
        x.requires_grad_(True)
        z = x.flatten()[:16]*5+torch.arange(16)/20.
        actions = solve(x,z,15,14)
        q,m = actions['protected'][0]
        self.assertLess(m['drift'],.0005)
        self.assertGreater((q.flatten()[:16]*5+torch.arange(16)/20.)[14],z[15])

    def test_guards(self):
        a = torch.zeros(20)
        a[3] = 1.
        b = a.clone()
        b[3],b[5] = 0.,1.
        self.assertTrue(check(a,b,3,5)['safe'])
        b[2] = .8
        self.assertFalse(check(a,b,3,5)['safe'])

    def test_cache_independence(self):
        c = DynamicCache()
        kv = torch.randn(1,2,3,4)
        c.update(kv,kv,0)
        clone = fork(c)
        clone.update(kv,kv,0)
        self.assertEqual(clone.get_seq_length(),6)
        self.assertEqual(c.get_seq_length(),3)

    def test_paired(self):
        x = np.array([[1,2,1,1,1,2,14,18,1,0,12],[0,1,0,1,1,2,10,14,0,0,8]])
        self.assertEqual(totals(x)['chair_i'],1/3)
        t = paired({k:x for k in ['archive','clean','token','activation']},[1,1])
        self.assertEqual(t['activation_minus_token']['recall']['ci95'],[0.,0.])
