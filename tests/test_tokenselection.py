"""Version selection must be independent of validation outcomes."""
import unittest
from collections import Counter
import torch
from tokenselection.choose import choose
from tokenselection.guard import Protected,allowed
from tokenselection.report import effective
from tokennative.analyze import passes


class TestSelection(unittest.TestCase):
    def test_strict_preference_and_floor(self):
        vocab = {10:0,11:0,12:1}
        self.assertFalse(allowed(10,11,vocab,[1,2]))
        self.assertFalse(allowed(10,12,vocab,[1,1]))
        self.assertFalse(allowed(10,12,vocab,[-.5,0]))
        self.assertFalse(allowed(10,13,vocab,[1,2]))
        self.assertTrue(allowed(10,12,vocab,[.5,.51]))

    def test_veto_scope(self):
        p = Protected.__new__(Protected)
        p.stats = Counter()
        y = torch.tensor([1.,4.,2.])
        v = {0:0,1:1}
        self.assertTrue(p.permit(0,v,[-1.01,-2.],[-1.],y))
        self.assertTrue(p.permit(0,v,[1.,0.],[0.],y))
        self.assertTrue(p.permit(0,v,[1.,0.],[-2.],torch.tensor([2.,1.])))
        self.assertFalse(p.permit(0,v,[-1.,-.5],[-1.],y))
        self.assertFalse(p.permit(0,{0:0},[.4,.1],[-1.],y))
        self.assertTrue(p.permit(0,v,[.4,.6],[-1.],y))
        self.assertEqual(p.stats,dict(checked_replacements=3,unknown_target=1,weak_target=1))

    def test_no_trade_on_training(self):
        arms = dict(risk=dict(chair_i=.04,chair_s=.1,recall=.6),
                    protected=dict(chair_i=.04,chair_s=.1,recall=.6))
        edits = dict(risk=dict(fixed=6,introduced=4),protected=dict(fixed=6,introduced=3))
        self.assertEqual(choose(arms,edits),'protected')
        for key,value in [('fixed',5),('introduced',4)]:
            self.assertEqual(choose(arms,dict(edits,protected={**edits['protected'],key:value})),'risk')
        for key,value in [('chair_i',.05),('chair_s',.11),('recall',.59)]:
            self.assertEqual(choose(dict(arms,protected={**arms['protected'],key:value}),edits),'risk')

    def test_effective_and_baseline_win_separate(self):
        a = dict(CHAIRi=.04,CHAIRs=.12,Recall=.6,mean_words=50.)
        t = dict(a,CHAIRi=.03,CHAIRs=.11,Recall=.59,mean_words=49.)
        scores = dict(tilt=t,base=a,fixed=a)
        self.assertTrue(effective(scores))
        self.assertFalse(passes(t,a))
        for key,value in [('CHAIRi',.04),('CHAIRs',.12),('Recall',.589),('mean_words',48.9)]:
            self.assertFalse(effective(dict(scores,tilt={**t,key:value})))
        self.assertFalse(effective(dict(scores,fixed=t)))
