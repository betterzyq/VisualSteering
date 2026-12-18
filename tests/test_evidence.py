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
