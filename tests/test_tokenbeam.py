from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenbeam.policy import Policy,balanced,tilt,decision
from tokenbeam.run import BeamReadout,prompt_ids
from tokenbeam.panel import samples
from tokenbeam import PROMPT
from types import SimpleNamespace
from collections import Counter
import numpy as np


class BeamTests(unittest.TestCase):
    def test_logsum_and_relative_odds(self):
        z = torch.tensor([12.,9.,10.])
        b = balanced(z,[-1.,0.,1.5])
        torch.testing.assert_close(z.logsumexp(0),b.logsumexp(0))
        self.assertAlmostEqual(float(b[0]-b[2]),-.5,places=5)

    def test_partial_hypothesis_risk(self):
        args = ([4,6,2,9],[9.,8.5,7.,6.],set(),{4,6,9},False,{6:0},[-3.])
        self.assertEqual(tilt(*args),([4,6,9],[0.,-2.,0.]))
        args[6][0]=-1.
        self.assertIsNone(tilt(*args))

    def test_no_eos_and_no_repeat_promotion(self):
        args = ([4,2,6],[1.,.8,.7],set(),{4,6},True,{6:1},[0,4])
        self.assertEqual(tilt(*args),([4,6],[0.,1.5]))
        args[2].add(1)
        self.assertIsNone(tilt(*args))

    def test_hidden_intersection(self):
        h = torch.ones(160)
        h[4]=3.
        h[5]=3.5
        b = balanced(h[[4,5]],[-1.,0.])
        q,m = decision(torch.eye(160),h,h,[4,5],b,False)
        self.assertIsNotNone(q)
        torch.testing.assert_close(q[[4,5]],b)
        self.assertLess(m['drift'],1e-5)

    def test_batched_beams_trace_parent_tokens(self):
        op = Policy.__new__(Policy)
        op.vocab = {5:0,8:1}
        op.context = {5:{11:2}}
        op.values = np.ones((2,3))
        op.history = {}
        op.name = 'tilt'
        op.articles = op.allow = set()
        op.stats = Counter()
        z = torch.zeros((6,68))
        op.apply(torch.empty((6,0),dtype=torch.long),z,z)
        op.apply(torch.tensor([[5],[6],[8],[5],[6],[8]]),z,z)
        op.apply(torch.tensor([[8,11],[5,11],[6,11],[6,11],[5,9],[8,7]]),z,z)
        self.assertEqual(op.history[(0,(5,11))][-1],{0,2})
        self.assertEqual(op.history[(0,(8,11))][-1],{1})
        self.assertEqual(op.history[(1,(5,9))][-1],{0})

    def test_extra_rows_masked(self):
        op = BeamReadout(None,2,None)
        op.z = torch.randn((3,32064))
        r = op(torch.tensor([[1,3]]*3),torch.zeros_like(op.z))
        self.assertTrue(torch.isneginf(r[:,32000:]).all())
        torch.testing.assert_close(r.exp().sum(-1),torch.ones(3))

    def test_split_and_seed(self):
        record = [dict(id=i,file_name=f'COCO_val2014_{i:012d}.jpg') for i in range(40504)]
        ids = samples(record)
        self.assertEqual(len(set(ids)),500)
        self.assertEqual(ids,samples(record))
        self.assertNotEqual(ids,samples(record[::-1]))

    def test_only_one_bos(self):
        def tok(text):
            return SimpleNamespace(input_ids=[1,4,7])
        ids = prompt_ids(tok,32000)
        self.assertEqual(ids.count(1),1)
        self.assertEqual(ids.count(32000),576)

    def test_stationary_cache(self):
        from tokenbeam.cache import BeamCache
        from transformers import DynamicCache
        past = DynamicCache()
        for i in range(3):
            past.update(torch.randn(2,2,10,8),torch.randn(2,2,10,8),i)
        fast = BeamCache(past,3,5)
        past.batch_repeat_interleave(3)
        for j in range(5):
            for i in range(3):
                k,v = torch.randn(2,6,2,1,8)
                x = past.update(k,v,i)
                y = fast.update(k,v,i)
                for a,b in zip(x,y):
                    self.assertTrue(torch.equal(a,b))
            parents = torch.tensor([2,1,2,3,3,4])
            fast.reorder_cache(parents)
            past.reorder_cache(parents)
        with self.assertRaises(ValueError):
            fast.reorder_cache(torch.tensor([3,1,2,0,4,5]))

    def test_expansion_requires_all_three_and_strict_chair_i(self):
        from tokenbeam.score import expand
        model = dict(chair_i=.07,chair_s=.21,recall=.61)
        for item,expected in [({},True),({'chair_i':.07},False),({'chair_s':.22},False),
                              ({'recall':.599},False)]:
            v = dict(chair_i=.065,chair_s=.21,recall=.60)
            v.update(item)
            self.assertEqual(expand(dict(base=model,tilt=v)),expected)

    def test_context_and_rolled_image_ablation(self):
        op = Policy.__new__(Policy)
        op.ev = np.arange(12).reshape(4,3)
        op.vocab = {5:0}
        op.context = {5:{11:2}}
        for name,indices,lookup in [('tilt',[3,1],2),('shift_image',[0,2],2),
                                    ('no_context',[3,1],None)]:
            op.name = name
            op.start([dict(idx=3),dict(idx=1)],None,None)
            np.testing.assert_array_equal(op.values,op.ev[indices])
            self.assertEqual(op.mapping(5).get(11),lookup)

    def test_sign_ablation(self):
        from tokenbeam.policy import ablate
        w = [-3,1.5,0]
        self.assertEqual(ablate(w,'no_penalty'),[0,1.5,0])
        self.assertEqual(ablate(w,'no_boost'),[-3,0,0])
        self.assertEqual(ablate(w,'tilt'),w)

    def test_category_substitution_is_not_zero_turnover(self):
        from tokenbeam.components import turnover
        self.assertEqual(turnover([{1,2}],[{2,3}]),dict(gained=1,lost=1,gained_on=1,lost_on=1,both=1))

    def test_deco_repeated_mentions_and_union_recall(self):
        from tokenbeam.deco import counts,aggregate
        row = {'mscoco_gt_words':['dog','car'],'mscoco_generated_words':['dog','dog','cat'],
               'mscoco_hallucinated_words':[('cat','cat')],'words':['dog','dog','cat']}
        self.assertEqual(aggregate(np.array([counts(row)])),dict(CHAIRi=1/3,CHAIRs=1,Recall=.5,Len=.03))

    def test_visual_energy_and_rejected_readout(self):
        from tokenbeam.energy import energy
        u = torch.eye(3)[:,:2]
        x = torch.tensor([1.,1.,2.])
        torch.testing.assert_close(energy(x,u),torch.tensor(1/3))
        torch.testing.assert_close(energy(3*x,u),energy(x,u))
        h = torch.ones(160)
        h[4:6] = torch.tensor([3.,3.5])
        b = balanced(h[[4,5]],[-1.,0.])
        y,_ = decision(torch.eye(160),h,h,[4,5],b,False,lambda before,after:False)
        self.assertIsNone(y)

    def test_energy_screen_rejects_reverse_dominance(self):
        from tokenbeam.energy_score import eligible
        v = dict(chair_i=.04,chair_s=.13,recall=.65)
        runs = dict(keep=v,tilt=dict(v,chair_i=.05),reverse=v)
        self.assertFalse(eligible(runs))
        runs['reverse'] = dict(v,chair_s=.14)
        self.assertTrue(eligible(runs))
        runs['keep'] = dict(v,recall=.63)
        self.assertFalse(eligible(runs))
