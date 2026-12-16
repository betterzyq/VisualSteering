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
