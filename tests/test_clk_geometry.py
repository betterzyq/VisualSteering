import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clk.geometry import Controller, rotate, replay, quantize
from test_clk_reference import check_geometry


class Geometry(unittest.TestCase):
    def setUp(self):
        self.h = np.array([1.,0.,2.])
        self.u = np.eye(3)[:,:2]
        self.p = np.eye(3)[:,2:]
        self.g = np.array([0.,1.,0.])

    def test_random(self):
        check_geometry(rotate)

    def test_edges(self):
        h,u,g = self.h,self.u,self.g
        for grad,reason in [(g*0,'degenerate'),(-u[:,0],'ambiguous_axis')]:
            self.assertEqual(rotate(h,u,grad,0,.5,1)[1],reason)
        np.testing.assert_allclose(rotate(h,u,g,0,.6,1)[0],[.8,.6,2.])
        self.assertEqual(rotate(h,u,g,0,.6,.02)[1],'over_budget')
        self.assertEqual(rotate(h,u,g,0,1.1,1)[1],'unreachable')
        self.assertEqual(rotate(h,u,g,0,1.,1)[1],'proposal')
        with self.assertRaises(ValueError):
            rotate(h,u*2,g,0,.5,1)

    def test_recheck(self):
        h,u,p,g = self.h,self.u,self.p,self.g
        out,r = replay(h,g,-.001,0,p,u)
        self.assertEqual(r['status'],'writable')
        self.assertGreater(out[1],.001)
        self.assertEqual(out[2],h[2])
        self.assertEqual(r['roundtrip'],0)
        self.assertEqual(replay(h,g,0,0,p,u)[1]['status'],'no_trigger')
        self.assertEqual(replay(h,g,-.01,0,p[:,:0],u)[1]['status'],'untestable')
        self.assertEqual(replay(h,g,-.01,0,p,u[:,:1])[1]['status'],'untestable')
        out,r = quantize(h,h+[0,.010003,0],p,u,g,-.010003,0.)
        self.assertIn('boundary',r['violations'])
        np.testing.assert_array_equal(out,h)
        _,r = quantize(h,h+[0,0,.01],p,u,g,0.,0.)
        self.assertIn('protection',r['violations'])
        self.assertIn('complement',r['violations'])
        self.assertIn('norm',r['violations'])

    def test_off(self):
        c = Controller(None,None,None,0)
        self.assertIs(c.apply(None,self.h,enabled=False)[0],self.h)
