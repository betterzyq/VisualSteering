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
