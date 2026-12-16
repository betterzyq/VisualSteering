import json
from pathlib import Path
import unittest

import numpy as np
from clk_reference import rotate_to_margin


class Reference(unittest.TestCase):
    def test_protocol(self):
        c = json.loads((Path(__file__).parents[1]/'configs/cross-layer-kernel.json').read_text())
        self.assertEqual((c['seed'], c['folds'], c['layers'], c['rho']), (1216, 5, [15,22,31], .02))
        self.assertEqual([sum(x) for x in c['counts_TP_TN_FP_FN'].values()], [600,400,80])

    def test_reference(self):
        check_geometry(rotate_to_margin)


def check_geometry(solver):
    rng = np.random.default_rng(216)
    errors = np.zeros(3)
    for _ in range(1000):
        U = np.linalg.qr(rng.normal(size=(32,6)))[0]
        h,g = rng.normal(size=(2,32))
        b = rng.normal()
        z,a,B = U.T@h, U.T@g, g@h+b
        top = B-a@z+np.linalg.norm(z)*np.linalg.norm(a)
        target = B+rng.uniform(.05,.95)*(top-B)
        y,why = solver(h,U,g,b,target,2)
        assert why == 'proposal'
        ref,_ = rotate_to_margin(h,U,g,b,target,2)
        np.testing.assert_allclose(y,ref,rtol=0,atol=1e-10)
        errors = np.maximum(errors, [abs(np.linalg.norm(y)-np.linalg.norm(h)),
                             np.linalg.norm((np.eye(32)-U@U.T)@(y-h)),abs(g@y+b-target)])
        for t,rho,reason in [(top+1,2,'unreachable'),(target,0,'over_budget'),(B-1,0,'safe')]:
            assert solver(h,U,g,b,t,rho)[1] == reason
        samples = rng.normal(size=(512,6))
        samples *= np.linalg.norm(z)/np.linalg.norm(samples,axis=1,keepdims=True)
        feasible = samples[(samples-z)@a+B>=target]
        assert np.all(np.linalg.norm(feasible-z,axis=1)+1e-9 >= np.linalg.norm(y-h))
    assert max(errors)<1e-10
    return errors
