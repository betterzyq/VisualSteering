import math
import unittest
import numpy as np
from tokencoverage.risk import events,penalty,features,estimate,Predictor,RiskPolicy
from tokencoverage.audit import summarize
from tokencoverage.score import gate
from tokenbeam.policy import Policy,tilt


class TestCoverage(unittest.TestCase):
    def test_no_future_dependency(self):
        ids = [4,7,2,8,7,5]
        def extract(ids):
            return list(events(ids,{2:1},{4:{7:1},8:{7:2}}))
        self.assertEqual(extract(ids),[(7,1,1,False),(2,1,2,True),(7,2,4,False)])
        self.assertEqual(extract(ids[:3]),extract(ids)[:2])

    def test_features(self):
        self.assertEqual(features(-20,32,True),[1,-6,5,0,1])
        self.assertEqual(features(20,0,False),[1,6,5,-1,0])

    def test_support_classifier(self):
        model = estimate([(10,2,e,0,False,y) for e,y in [(-3,0),(-1,1),(3,2)]]*12)
        pred = Predictor(model)
        self.assertEqual(model['counts'],[12]*3)
        self.assertGreater(pred.odds(10,2,-3,0,False),pred.odds(10,2,3,0,False))
        self.assertTrue(math.isfinite(pred.odds(11,3,0,0,False)))

    def test_cost(self):
        self.assertEqual(penalty(-math.log(3.)),0.)
        self.assertAlmostEqual(penalty(0.),math.log(4.))
        self.assertEqual(penalty(100.),4.)

    def test_policy(self):
        obj = RiskPolicy.__new__(RiskPolicy)
        obj.allow = {1,2,3}
        class Predict:
            def odds(self,*args):
                return 0.
        obj.predict = Predict()
        args = ([1,2,3],[3.,2.,1.],set(),False,{1:0,2:1},np.array([0.,3.]))
        keys,weights = obj.propose(*args,1)
        self.assertEqual(keys,[1,2,3])
        self.assertEqual(weights,[-math.log(4.),1.5,0.])
        self.assertIsNone(obj.propose(*args[:-1],np.array([3.,4.]),1))
        self.assertEqual(Policy.propose(obj,*args,1),tilt(*args[:3],obj.allow,*args[3:]))

    def test_unmatched_alias_and_repeat(self):
        cases = [(-2,1,True,False,1,'dog',False),(-2,2,True,False,2,'cup',True),
                 (0,3,True,False,2,'cup',True),(0,0,False,True,3,'car',True)]
        s = summarize(cases)
        self.assertEqual(s['matched']['n'],s['old']['n'])
        self.assertEqual(s['matched']['confirmed_pairs'],1)
        self.assertEqual(s['old']['confirmed_pairs'],1)
        self.assertEqual(summarize([])['matched']['n'],0)

    def test_joint_gate(self):
        arms = dict(tilt=dict(chair_i=.05,chair_s=.15,recall=.6),risk=dict(chair_i=.04,chair_s=.12,recall=.6))
        changes = dict(tilt_minus_base=dict(fixed=8,introduced=3),risk_minus_base=dict(fixed=9,introduced=3))
        self.assertTrue(gate(arms,changes))
        for k,v in [('chair_i',.05),('chair_s',.15),('recall',.59)]:
            self.assertFalse(gate(dict(arms,risk={**arms['risk'],k:v}),changes))
        for k,v in [('fixed',8),('introduced',4)]:
            alt = dict(changes,risk_minus_base={**changes['risk_minus_base'],k:v})
            self.assertFalse(gate(arms,alt))

    def test_pair_changes(self):
        from tokencoverage.pairs import compare
        counts = compare({1:'risk_only'},{1,2},{1,3},{2,3,4})
        self.assertEqual(counts['groups']['risk_only']['removed_risk'],1)
        self.assertEqual(counts['groups']['unmapped']['removed_tilt'],1)
        self.assertEqual(counts['new_risk'],2)
        self.assertEqual(counts['shared_new'],1)

    def test_bootstrap_budget(self):
        from tokencoverage.uncertainty import paired_budget
        # Each image contributes one low-score alias and one actual error.
        cases = [(e,risk,True,False,i,label,real) for i in range(3)
                 for e,risk,label,real in [(-2,0,'car',False),(0,1,'cup',True)]]
        s = paired_budget(cases,3,np.ones(3,dtype=int),25)
        self.assertEqual(s['ci95']['confirmed_coverage_delta'],[1.,1.])

    def test_conditional_changes(self):
        from tokencoverage.changes import analyze
        labels = [dict(union=['cat'],instances=['cat'])]*3
        streams = [[['cat'],['dog'],['dog']],[['cat'],['cat'],['dog']],[['dog'],['cat'],['cat']]]
        result = analyze(labels,streams,lambda x:x,lambda x:(None,x))
        self.assertEqual(result['states'],{'001':1,'100':1,'110':1})
        self.assertEqual(result['changed']['001']['lost_instance'],1)
        self.assertEqual(result['changed']['110']['new_unsupported'],0)
