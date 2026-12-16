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


class Screening(unittest.TestCase):
    def test_safety_and_priority(self):
        from response.measure import choose, passes, YES, NO, CFG
        rows = [dict(cohort=c) for c in ('FP','FP','FN')]
        trials = []
        for row in rows:
            token = YES if row['cohort']=='FP' else NO
            trials.append(dict(base=dict(token=token,tie=False),actions={
                k:dict(token=YES+NO-token,tie=False,kl=.02,abs_mass_change=.01,status='ok')
                for k in CFG['priority']}))
        self.assertEqual(choose(rows,trials),'head4')
        trials[1]['actions']['head4']['kl']=.021
        self.assertEqual(choose(rows,trials),'patch4')
        trials[2]['base']['tie']=True
        self.assertIsNone(choose(rows,trials))

    def test_record_serialization(self):
        import json
        import numpy as np
        from unittest.mock import patch
        from response.measure import edit,YES
        z = np.zeros(32064)
        z[YES] = 1.
        h = torch.tensor([[[1.,0.]]],dtype=torch.float16)
        t = dict(base=dict(token=YES,tie=False),actions={})
        with patch('response.measure.suffix',return_value=z):
            edit(None,({'states':h},z,None),t,lambda _:None,'test',torch.tensor([0.,1.]),4,1)
        self.assertTrue(json.loads(json.dumps(t))['actions']['test']['safe'])


class Calibration(unittest.TestCase):
    def test_image_holdout(self):
        import numpy as np
        from response.policy import partition,nested
        ids = np.repeat(np.arange(50),2)
        text = np.tile(['a','b'],50)
        fold = partition(ids)
        np.testing.assert_array_equal(fold[::2],fold[1::2])
        X = np.random.default_rng(7).normal(size=(100,4))
        base = np.ones(100,int)
        y = np.where(X[:,0]>0,1,-1)
        def run():
            return nested(X,y,base,-base,fold,ids,text)
        before = run()
        y[fold==0]*=-1
        after = run()
        self.assertEqual(before[2][0],after[2][0])
        for i in (0,1,3,4):
            np.testing.assert_array_equal(before[i][fold==0],after[i][fold==0])
        self.assertTrue(before[3].all())

    def test_disabled_and_tiebreak(self):
        from response.policy import select,fit
        import numpy as np
        scores = np.array([.4,.1])
        reward = np.array([1,-2])
        self.assertEqual(select(scores,reward,np.ones(2,bool)),.35)
        self.assertIsNone(select(scores[::-1],reward,np.ones(2,bool)))
        x = np.ones((4,2))
        np.testing.assert_allclose(fit(x,np.ones(4))(x),1.)

    def test_paired_order(self):
        from response.diagnose import concordance
        import numpy as np
        fix = np.array([True,False,False])
        self.assertAlmostEqual(concordance(np.array([1.,0.,1.]),fix,~fix),.75)
