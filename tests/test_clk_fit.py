import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clk.fit import (C, Training, build_pairs, fit, folds, mismatched, bases,
                     build_edit, span, standardize)


def training():
    rng = np.random.default_rng(58)
    q = np.repeat(['a','b','c'], [12,8,4])
    y = np.tile([1,-1,1,-1],6)
    p = np.tile([1,-1,-1,1],6)
    return Training(np.arange(24),q,y,p,*rng.normal(size=(2,24,20)))


class Learning(unittest.TestCase):
    def test_folds(self):
        ids = np.repeat(np.arange(30),2)
        all_valid = []
        for t,v in folds(ids):
            self.assertFalse(set(ids[t])&set(ids[v]))
            all_valid.extend(v)
        self.assertEqual(sorted(all_valid),list(range(60)))

    def test_cells_and_natural(self):
        d = training()
        d.pred[-4:] = 1
        a = build_pairs(d,1216)
        i,j,w = a.i,a.j,a.w/len(a.i)
        same = i==j
        np.testing.assert_array_equal(i[same],np.arange(24))
        self.assertTrue(np.all(d.q[i]==d.q[j]))
        self.assertFalse(np.any(d.q[i[~same]]=='c'))
        self.assertTrue(np.all(d.ids[i[~same]]!=d.ids[j[~same]]))
        self.assertAlmostEqual(w.sum(),1.)
        for y in (1,-1):
            for p in (1,-1):
                m = (d.y[i]==y)&(d.pred[j]==p)
                self.assertAlmostEqual(w[m&same].sum(),.125)
                for q in ('a','b'):
                    cell = m&~same&(d.q[i]==q)
                    self.assertLessEqual(cell.sum(),32)
                    self.assertAlmostEqual(w[cell].sum(),1/16)
        np.testing.assert_array_equal(a.target,d.y[i]*d.pred[j])
        with self.assertRaises(ValueError):
            build_pairs(d.take(np.zeros(5,int)),1216)

    def test_gradient_and_primal(self):
        d = training()
        model = fit(d,1216)[0]['product']
        rng = np.random.default_rng(55)
        x,h = rng.normal(size=(2,1,20))
        B,g = model.score(x,h)
        for delta in np.eye(20)*1e-5:
            diff = model.score(x,h+delta)[0]-model.score(x,h-delta)[0]
            np.testing.assert_allclose(diff/2,g@delta,atol=1e-11)
        a = build_pairs(d,1216)
        X,mx,sx = standardize(d.x)
        Z,mh,sh = standardize(d.h)
        def phi(x,z):
            return np.array([np.outer(np.r_[1,u],np.r_[1,v]).ravel() for u,v in zip(x,z)])
        F = phi(X[a.i],Z[a.j])
        reg = (F*F).sum(axis=1).mean()
        beta = np.linalg.solve(F.T@(a.w[:,None]*F)+reg*np.eye(F.shape[1]),F.T@(a.w*a.target))
        np.testing.assert_allclose(B,phi((x-mx)/sx,(h-mh)/sh)@beta,atol=1e-10)

    def test_protection_and_rank(self):
        d = training()
        bs,report = bases(d,1216)
        P,U = bs['protected']
        self.assertTrue(report['testable'])
        np.testing.assert_allclose(P.T@U,0,atol=1e-12)
        self.assertGreater(np.linalg.norm(P.T@bs['none'][1]),1e-4)
        self.assertEqual(bs['random'][0].shape,P.shape)
        self.assertEqual(span([],5,4)[0].shape,(5,0))
        self.assertEqual(build_edit(np.eye(4)[:2],np.eye(4)[:,:1])[0].shape,(4,1))
        d.q[:] = 'a'
        self.assertFalse(bases(d,1216)[1]['testable'])
        d.pred[:] = d.y
        self.assertEqual(bases(d,1216)[0]['protected'][0].shape[1],0)

    def test_permutation(self):
        d = training()
        d.q[0]='z'
        i,j = mismatched(d.ids,d.q,d.pred,12)
        self.assertEqual(sorted(i), sorted(j))
        self.assertNotIn(0,i)
        for col in (d.pred,d.q):
            np.testing.assert_array_equal(col[i],col[j])
        self.assertTrue(np.all(d.ids[i]!=d.ids[j]))
