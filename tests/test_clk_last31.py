from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from clk.fit import folds, mismatched, fit
from last31.cache import normalize,parity,project,readout
from last31.control import budget_step,cap,rounded,reachable
from last31.experiment import mean_gradient
from last31.metrics import bootstrap,count,disturbance,evaluate
from test_clk_fit import training


class CapTests(unittest.TestCase):
    def setUp(self):
        self.h = np.array([1.,0.,2.])
        self.U = np.eye(3)[:,:2]
        self.P = np.eye(3)[:,2:]
        self.g = np.array([0.,1.,0.])

    def test_identity_and_degeneracy(self):
        h,P,U,g = self.h,self.P,self.U,self.g
        self.assertIs(budget_step(h,None,None,None,enabled=False)[0],h)
        for x,y,why in [(h,g*0,'degenerate'),(P[:,0],g,'degenerate'),
                        (h,U[:,0],'aligned'),(h,-U[:,0],'ambiguous')]:
            out,r = budget_step(x,P,U,y)
            self.assertEqual(r['status'],why)
            np.testing.assert_array_equal(out,x)
        for p,u in [(P,2*U),(U,U),(P*2,U)]:
            with self.assertRaises(ValueError):
                budget_step(h,p,u,g)

    def test_fp16_and_linear(self):
        h,P,U,g = self.h,self.P,self.U,self.g
        out,r = rounded(h,h+g*1e-12,P,U,g,False)
        self.assertIn('step',r['violations'])
        np.testing.assert_array_equal(out,h)
        out,r = rounded(h,h+g*.1,P,U,g,False)
        self.assertIn('step',r['violations'])
        self.assertIn('norm',r['violations'])
        np.testing.assert_array_equal(out,h)
        out,r = rounded(h,h+[0,.001,.01],P,U,g,False)
        self.assertIn('protection',r['violations'])
        self.assertIn('complement',r['violations'])
        out,r = budget_step(h,P,U,g,length=.04)
        self.assertEqual(r['status'],'written')
        self.assertGreater(r['candidate']['norm'],.00005)
        self.assertAlmostEqual(np.linalg.norm(h)*r['proposal']['step'],.04)

    def test_maximum_grid(self):
        rng = np.random.default_rng(1216)
        for _ in range(100):
            h = rng.normal(size=3)
            g = rng.normal(size=3)
            r = np.linalg.norm(h[:2])
            theta = 2*np.arcsin(min(1.,.0195*np.linalg.norm(h)/(2*r)))
            grid = np.linspace(-theta,theta,1001)+np.arctan2(h[1],h[0])
            points = r*np.stack([np.cos(grid),np.sin(grid)],axis=1)
            y,why = cap(h,self.U,g)
            self.assertEqual(why,'proposal')
            self.assertGreaterEqual(y[:2]@g[:2]+1e-12,(points@g[:2]).max())
            self.assertAlmostEqual(np.linalg.norm(y),np.linalg.norm(h))
            self.assertLessEqual(np.linalg.norm(y-h),.0195*np.linalg.norm(h)+1e-12)
            v = -np.sign(h@g)*g
            y,_ = cap(h,self.U,v)
            peak = reachable(h,self.U,g,1e-5)['opposite_max']
            self.assertAlmostEqual(peak,y@v/np.sqrt(np.mean(h*h)+1e-5))

    def test_random_steps(self):
        rng = np.random.default_rng(1216)
        for _ in range(1000):
            Q = np.linalg.qr(rng.normal(size=(32,10)))[0]
            h = rng.normal(size=32).astype(np.float16).astype(float)
            g = rng.normal(size=32)
            out,log = budget_step(h,Q[:,:4],Q[:,4:],g)
            if log['status']=='written':
                self.assertGreater((out-h)@g,0)
                self.assertLessEqual(log['candidate']['step'],.02)
                self.assertLessEqual(log['candidate']['norm'],5e-5)
                self.assertLessEqual(log['candidate']['protection'],5e-4)
                self.assertLessEqual(log['candidate']['complement'],5e-4)
            else:
                np.testing.assert_array_equal(h,out)


class ReplayTests(unittest.TestCase):
    def test_alignment(self):
        x = normalize(np.array([[1.,2.,3.],[2.,2.,0.]]),torch.ones(3).half(),1e-5)
        scores = project(x,torch.eye(3),2)
        ids,gap,margin = readout(scores,2,0)
        np.testing.assert_array_equal(ids,[2,0])
        self.assertEqual(gap[1],0)
        ok,bad = parity(scores,ids,np.array([1,-1]),margin,2,0)
        self.assertTrue(ok['passed'])
        self.assertEqual(len(bad),0)
        ok,bad = parity(scores,ids[::-1],np.array([1,-1]),margin,2,0)
        self.assertFalse(ok['passed'])
        self.assertEqual(len(bad),2)
        self.assertAlmostEqual(disturbance(scores[0],scores[0],2,0)['tv'],0)

    def test_folds_and_mismatch(self):
        ids = np.repeat(np.arange(100),2)
        for k,(t,v) in enumerate(folds(ids),1):
            self.assertFalse(set(ids[t])&set(ids[v]))
            p = np.tile([1,-1],len(v)//2)
            q = np.where(ids[v]%2==0,'a','b')
            i,j = mismatched(ids[v],q,p,1216+k)
            self.assertTrue(np.all(ids[v[i]]!=ids[v[j]]))
            self.assertTrue(np.all(p[i]==p[j]))
            self.assertTrue(np.all(q[i]==q[j]))
            self.assertTrue(set(v[j])<=set(v))

    def test_mean_gradient(self):
        d = training()
        model = fit(d,1217)[0]['product']
        keep = d.pred==1
        _,g = model.score(d.x[keep],d.h[keep])
        np.testing.assert_allclose(mean_gradient(model,d.x[keep]),g.mean(0),atol=1e-12)

    def test_nonbinary_and_paired_bootstrap(self):
        y = np.array([-1,1,1,-1])
        p = np.array([0,0,1,-1])
        m = np.ones(4,bool)
        a = count(y,y,p,m,m,~m)
        self.assertEqual(a['nonbinary'],2)
        self.assertEqual(a['net'],-2)
        self.assertEqual(a['yes_recall'],.5)
        self.assertEqual(a['accuracy'],.5)
        b = bootstrap(np.array([1,2,1,2]))(np.array([1,1,-1,-1]))
        self.assertEqual(b['ci95'],[0,0])

    def test_full_tie_and_other(self):
        d = training().take(np.arange(4))
        H = np.zeros_like(d.h)
        before = np.zeros((4,4000))
        before[np.arange(4),np.where(d.pred==1,3869,1939)] = 2
        after = before[:2].copy()
        after[0,1939] = 2
        after[1,5] = 3
        class Head:
            def vocab(self,states):
                return after
            def two(self,states):
                return after[:,3869]-after[:,1939]
        t = np.array([True,True,False,False])
        plans = dict(main=t,axis=t,mean=t,mismatch=t,baseline=t&False)
        steps = {k:{i:np.ones(20) for i in np.flatnonzero(m)} for k,m in plans.items()}
        class Multi(Head):
            def vocab(self,states):
                return np.tile(after,(4,1))
            def two(self,states):
                return np.tile(super().two(states),4)
        logs = {k:[{'status':'test'} for _ in range(4)] for k in plans}
        r = evaluate(d,np.ones(4),H,2.*d.pred,before,Multi(),plans,steps,t,t,logs)
        m = r['methods']['main']
        self.assertEqual(m['primary']['all']['changed'],1)
        self.assertEqual(m['primary']['all']['nonbinary'],1)
        self.assertEqual(m['raw_argmax']['all']['changed'],2)
        self.assertEqual(m['new_top_ties'],1)
