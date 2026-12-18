import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from localview import active


class LocalView(unittest.TestCase):
    def test_screen(self):
        self.assertEqual([active(dict(margin=m)) for m in [-2.,0.,.1,2.,2.1]],
                         [True,False,True,True,False])

    def test_relative_window_and_mask(self):
        import torch
        from localview.measure import salience,windows,views,C
        a = torch.ones(2,8,576)
        a[:,4:,0] *= 30
        field = salience(a,4)
        box = windows([field],7)['local']
        self.assertEqual(box[:2],(0,0))
        img = torch.ones(1,3,336,336)
        zoom,mask = views(img,box)
        self.assertEqual(int((mask==0).sum()),3*(C['side']*14)**2)
        torch.testing.assert_close(zoom,img)
        self.assertEqual(float(img.min()),1.)

    def test_residual(self):
        import torch
        from localview.measure import axes
        h,c,e,m = torch.eye(4)
        directions,g = axes(h,c,e,c+m)
        for d in directions.values():
            self.assertAlmostEqual(float(d@h),0.)
        self.assertLess(abs(float(g@directions['residual'])),1e-6)

    def test_conditional_holdout(self):
        import numpy as np
        from types import SimpleNamespace
        from localview.policy import LOCAL,choose,apply,kernel_fit
        n = 60
        x = np.random.default_rng(1216).normal(size=(n,9))
        base = np.where(x[:,0]>0,1,-1)
        x[:,0] = base
        candidates = {'local_'+k:x for k in LOCAL}
        pool = SimpleNamespace(X=candidates,base=base,y=base.copy(),fold=np.arange(n)%5,
                               change={k:base==1 for k in candidates})
        pool.y[base==1] = -1
        train = pool.fold!=0
        plan = choose(pool,train,'main')
        first = apply(pool,train,pool,plan)[~train]
        pool.y[~train] *= -1
        self.assertEqual(plan,choose(pool,train,'main'))
        np.testing.assert_array_equal(first,apply(pool,train,pool,plan)[~train])
        self.assertTrue(first.any())
        for rule in ['quadratic','linear']:
            predict = kernel_fit(x,np.ones(n),rule,3)
            np.testing.assert_allclose(predict(x),1.)

    def test_interpolation(self):
        from localview.refine import estimate
        self.assertIsNone(estimate(.1,0,.1))
        self.assertIsNone(estimate(0,-.1,-.2))
        self.assertAlmostEqual(estimate(1,-1,-2),.0425)
        self.assertAlmostEqual(estimate(-1,-.5,.5),.125)
        self.assertAlmostEqual(estimate(.2,-.01,-.4),.08)

    def test_fresh_eligibility(self):
        from localview.extension import decisions,YES
        t = dict(base=dict(token=YES),regions=dict(local=dict(agree=False,c=.05)),
                 actions=dict(local_8=1,local_adaptive=2))
        self.assertEqual(decisions(t),dict(main=1,no_erase=2))

    def test_reproduction_lock(self):
        from tempfile import TemporaryDirectory
        import json
        from localview.refine import verify_lock, ROOT, digest
        with TemporaryDirectory() as d:
            p = Path(d)
            original = json.loads((ROOT/'docs/local-contrast/lock.json').read_text())
            (p/'calibration-report.json').write_text('{}')
            original['calibration'] = digest(p/'calibration-report.json')
            (p/'lock.json').write_text(json.dumps(original))
            self.assertEqual(verify_lock(p),digest(p/'lock.json'))
            original['plans']['main']['rule'] = 'no'
            (p/'lock.json').write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                verify_lock(p)
