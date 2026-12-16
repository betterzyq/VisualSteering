import unittest
import numpy as np
from test_clk_fit import training
from clk.evaluate import metrics, cutoffs, measure, train, diagnostic, decision


class Evaluation(unittest.TestCase):
    def test_ties(self):
        d = training()
        m = metrics(d,np.zeros(len(d.q)),0.)
        self.assertEqual(m['macro'],dict(auroc=.5,auprc=.5,tpr=0.,fpr=0.))
        m = metrics(d,d.y*d.pred,0.)
        self.assertEqual(m['macro'],dict(auroc=1.,auprc=1.,tpr=1.,fpr=0.))
        self.assertEqual(m['yes']['errors'],6)
        self.assertEqual(m['no']['correct'],6)
        self.assertEqual(cutoffs(d,dict(product=np.full(len(d.q),.1)))['product'],0.)

    def test_validation_independence(self):
        t,v = training(),training()
        v.ids += 500
        model,report = train(t,4)
        s,g,m = measure(model,v,np.ones(len(v.q)),5)
        v.y *= -1
        a,b,c = measure(model,v,np.ones(len(v.q)),5)
        for k in s:
            np.testing.assert_array_equal(s[k],a[k])
        np.testing.assert_array_equal(g,b)
        np.testing.assert_array_equal(m,c)
        v.ids -= 500
        with self.assertRaises(ValueError):
            measure(model,v,np.ones(len(v.q)),5)
        r = diagnostic(v,s,g,m,cutoffs(t,s),[(np.arange(len(v.q)),model['bases'])])
        for k in r['geometry']:
            self.assertEqual(sum(r['geometry'][k]['all']['status'].values()),len(v.q))
        self.assertFalse(decision(r,False)['recommend_forward'])

    def test_ap(self):
        d = training().take(np.arange(8))
        v = np.array([0.,0.,2.,2.,1.,1.,3.,3.])
        m = metrics(d,v,1.5)
        self.assertAlmostEqual(m['macro']['auprc'],(1/3+.5)/2)
        self.assertEqual(m['macro']['auroc'],0.)
