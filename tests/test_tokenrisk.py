from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenrisk import active,YES


class TokenRisk(unittest.TestCase):
    def test_scope(self):
        self.assertEqual([active(dict(token=YES,margin=m,tie=m==0)) for m in [0,.01,1.5,1.51]],
                         [False,True,True,False])

    def test_spatial_registration(self):
        import torch
        from tokenrisk.space import split,merge
        x = torch.arange(576).reshape(24,24).repeat_interleave(28,0).repeat_interleave(28,1)
        tiles = split(x.expand(1,3,672,672))
        self.assertEqual(tiles[:,0,0,0].tolist(),[0,12,288,300])
        a = merge(tiles[:,0,::14,::14].reshape(4,576,1))
        torch.testing.assert_close(a.flatten(),torch.arange(576).float())

    def test_subspace_and_radius(self):
        import torch
        import torch.nn.functional as F
        from tokenrisk.space import axes,write
        torch.manual_seed(9)
        h = torch.randn(25,256).half()
        y = torch.randn_like(h)
        a,b,stats = axes(h,y,5)
        self.assertLess(stats['energy'],1)
        D = F.normalize(y.float())-F.normalize(h.float())
        V = torch.linalg.svd(D-D.mean(0),full_matrices=False).Vh[:5]
        p,x = D@V.T@V,F.normalize(h.float())
        torch.testing.assert_close(F.normalize(p-(p*x).sum(1,keepdim=True)*x),a,atol=2e-5,rtol=1e-4)
        for d in (a,b):
            _,meta = write(h,d,.44)
            self.assertEqual(meta['status'],'ok')
            self.assertGreater(write(h,d,.44,True)[1]['drift'],.05)

    def test_conditional_kernel(self):
        from types import SimpleNamespace
        from tokenrisk.policy import partition,select,apply
        import numpy as np
        ids = np.repeat(np.arange(100),2)
        base = np.tile([-1,1],100)
        x = np.column_stack((base,np.ones(200)))
        pool = SimpleNamespace(base=base,feat={'top':x},all=np.ones(200,bool),
                 fold=partition(ids),reward=base.copy(),changes={'top22':base==1,'top44':base==-1})
        np.testing.assert_array_equal(pool.fold[::2],pool.fold[1::2])
        train = pool.fold!=1
        p = select(pool,train,'risk')
        self.assertEqual(p['step'],'22')
        before = apply(pool,train,pool,p)
        pool.reward[~train]*=-1
        self.assertEqual(p,select(pool,train,'risk'))
        np.testing.assert_array_equal(before,apply(pool,train,pool,p))
        pool.reward[:]=-1
        self.assertIsNone(select(pool,train,'risk'))

    def test_guard(self):
        from tokenrisk.measure import eligible
        a = dict(status='ok',token=YES,tie=False,kl=.02,abs_mass_change=.01)
        self.assertTrue(eligible(a))
        for key,v in [('tie',True),('token',3),('kl',.03),('abs_mass_change',.011),('status','rounding')]:
            self.assertFalse(eligible(dict(a,**{key:v})))

    def test_dense_training_and_swap(self):
        import numpy as np
        from types import SimpleNamespace
        from tokenrisk.dense import design,choose,apply
        signs = np.tile([-1.,1.],50)
        X = np.ones((100,9))
        X[:,0] = signs
        rnd = X.copy()
        rnd[:,2] -= .5
        pool = SimpleNamespace(feat=dict(top=X,random=rnd),base=signs,all=np.ones(100,bool),
            active=np.ones(100,bool),fold=np.arange(100)%5,reward=signs.copy(),
            changes=dict(top22=signs>0,top44=signs<0))
        self.assertTrue(np.allclose(design(pool,'difference')[:,2:],-design(pool,'difference',True)[:,2:]))
        tr = pool.fold!=1
        p = choose(pool,tr,'difference')
        self.assertIsNotNone(p)
        out = apply(pool,tr,pool,p)
        pool.reward[~tr]*=-1
        self.assertEqual(p,choose(pool,tr,'difference'))
        np.testing.assert_array_equal(out,apply(pool,tr,pool,p))

    def test_matched_gate(self):
        from types import SimpleNamespace
        from tokenrisk.audit import inspect
        import numpy as np
        n = 100
        s = np.tile([-1.,1.],50)
        x = np.column_stack([s,np.ones(n)])
        masks = {k:np.zeros(n,bool) for k in ('top22','top44','random22','random44','add','full','shuffle')}
        masks['top22'] = s>0
        p = SimpleNamespace(active=np.ones(n,bool),all=np.ones(n,bool),reward=s,feat={'top':x,'random':x},
               changes=masks,metric=lambda a:dict(net=int(a@s)),compare=lambda a,b:int((a!=b).sum()))
        plans = [dict(kind='margin',threshold=0,ridge=.3)]
        r = inspect(p,p,'review',plans,{'net':50})
        self.assertEqual(r['paired']['direct'],0)
        self.assertEqual(r['paired']['random'],50)
