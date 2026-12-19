import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class Evidence(unittest.TestCase):
    def test_coverage(self):
        from evidence.prepare import retained
        self.assertEqual(retained((0,0,4,1),8,4),.5)
        self.assertEqual(retained((1,0,1,2),4,8),0)
        self.assertEqual(retained((1,2,1,3),4,8),1)

    def test_overlap(self):
        import torch
        from evidence.collect import overlap,stitch
        original = torch.arange(576).reshape(24,24)
        grid = original.repeat_interleave(28,0).repeat_interleave(28,1)
        tiles = overlap(grid.expand(1,3,672,672))
        self.assertEqual(tiles.shape,(9,3,336,336))
        projected = tiles[:,0,::14,::14].reshape(9,576,1)
        torch.testing.assert_close(stitch(projected).flatten(),original.flatten().float())

    def test_canvas(self):
        from PIL import Image
        from evidence.collect import square
        padded = square(Image.new('RGB',(5,3),'white'),[.5]*3)
        self.assertEqual(padded.size,(5,5))
        self.assertEqual(padded.getpixel((0,0)),(127,127,127))
        self.assertEqual(padded.getpixel((0,1)),(255,255,255))

    def test_first_crossing(self):
        import numpy as np
        from evidence.barrier import propose,EPS
        h = np.array([1.,0.])
        y = np.array([0.,1.])
        a = np.array([-.2,1.])
        moves = propose(h,y,a,1)
        self.assertAlmostEqual(np.linalg.norm(moves['arc']),1.)
        self.assertAlmostEqual(moves['arc']@a/(.5+EPS)**.5,.0625)
        self.assertLess(moves['arc'][1],.5)
        self.assertEqual(propose(h,y,np.array([-.1,.01]),1),{})

    def test_tangent_shield(self):
        import numpy as np
        from evidence.shield import steps
        x = np.eye(4)[0]
        a = np.array([-.2,1.,1.,0.])
        p = np.eye(4)[1:2]
        moves = steps(x,a,p)
        self.assertAlmostEqual(moves['shield'][1],0.)
        self.assertGreater(moves['axis'][1],0.)
        self.assertGreater(np.linalg.norm(moves['add']),1.)
        for k in ('shield','axis'):
            self.assertAlmostEqual(np.linalg.norm(moves[k]),1.)
            self.assertAlmostEqual(moves[k]@a/(.25+1.e-5)**.5,.125)

    def test_support(self):
        import numpy as np
        from evidence.shield import supports,select,mask
        b = np.array([1,-1,1,1])
        a = supports(b,-b,np.array([-2,1,1,-1]))['shield']
        np.testing.assert_equal(a,[1,1,-1,1])
        train = np.ones(4,bool)
        self.assertIsNone(select(a,b,train,train,train))
        np.testing.assert_equal(mask(a,b,train,(.5,0)),[True,True,False,True])

    def test_grid_pool(self):
        import torch
        from evidence.encode import pool
        x = torch.arange(577).view(1,577,1).expand(1,577,1024).half()
        z = pool(x)
        self.assertEqual(z.shape,(1,65,1024))
        self.assertEqual(z[0,0,0],0)
        self.assertEqual(z[0,1,0],26)
        self.assertEqual(z[0,64,0],551)

    def test_mass_conserving_step(self):
        from evidence.audit import conserve
        import numpy as np
        h = np.array([.1,.3,.5,4.])
        A = np.eye(4)[:3]
        y = conserve(h,A,1)
        self.assertAlmostEqual(np.linalg.norm(y),np.linalg.norm(h))
        before,after = (A@u/np.sqrt(np.mean(u**2)+1.e-5) for u in [h,y])
        self.assertAlmostEqual(after[0]-after[1],.125)
        self.assertAlmostEqual(np.logaddexp(*before[:2]),np.logaddexp(*after[:2]))
        self.assertAlmostEqual(after[2],before[2])

    def test_cluster_intervals(self):
        import numpy as np
        from evidence.summary import aggregate
        b = np.array([1,-1,1,-1])
        y = np.array([-1,-1,1,-1])
        out = aggregate([dict(pad=b,shield=np.array([-1,1,1,-1]),truth=y,ids=np.array([1,1,2,2]))])
        self.assertEqual(out['shield']['net_interval']['ci95'],[0.,0.])
        self.assertEqual(out['shield']['utility']['2'],-1)
        self.assertEqual(out['shield']['fp_fixed'],1)
        self.assertEqual(out['shield']['tn_hurt'],1)

    def test_dropout_off_and_scaling(self):
        import torch
        import numpy as np
        from evidence.probe import Presence,scale
        x = torch.zeros(2,65,1024)
        net = Presence().eval()
        self.assertEqual(net(x).shape,(2,2,80))
        torch.testing.assert_close(net(x),net(x))
        slope,bias = scale(np.array([-1.,1.,-2.,2.]),np.array([0,1,0,1]))
        self.assertGreater(slope,0)
        self.assertAlmostEqual(bias,0)

    def test_rank(self):
        from evidence.rank import threshold
        import numpy as np
        inv = np.repeat(np.arange(300),2)
        values = np.arange(600)
        correct = np.ones(600,bool)
        train = np.ones(600,bool)
        self.assertEqual(threshold(values,inv,correct,train),595)
        correct[-2:] = False
        self.assertEqual(threshold(values,inv,correct,train),593)
        self.assertIsNone(threshold(values,inv,correct,inv<90))

    def test_matched_cost(self):
        import numpy as np
        from evidence.utility import match,wilson
        b = np.array([1,-1,1,1])
        p = match(b,b,np.array([1,1,0,1]),np.array([-2,2,-9,-3]),2)
        np.testing.assert_equal(p,[-1,-1,1,-1])
        lo,hi = wilson(8,800)
        self.assertTrue(0<lo<.01<hi<.03)
