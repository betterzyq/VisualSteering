from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokennative.control import Readout


class Recorder:
    def __init__(self):
        self.calls = []
    def apply(self,ids,h,z):
        self.calls.append((ids,h,z))
        return z


class NativeTests(unittest.TestCase):
    def test_last_position_and_sibling_order(self):
        editor = Recorder()
        op = Readout(4,editor)
        for step in range(3):
            prompt = torch.randint(0,100,(3,step+4))
            states = torch.randn(3,10 if not step else 1,12)
            output = torch.randn(3,states.shape[1],20).half()
            scores = output[:,-1].float().log_softmax(-1)
            op.capture(None,(states,),output)
            self.assertTrue(torch.equal(op(prompt,scores),scores))
            tokens,h,z = editor.calls[-1]
            self.assertTrue(torch.equal(h,states[:,-1]))
            self.assertTrue(torch.equal(tokens,prompt[:,4:]))
            self.assertTrue(torch.equal(z,output[:,-1].float()))
            self.assertFalse(op.ready)

    def test_reject_desynchronized_score_and_prefix(self):
        op = Readout(4,Recorder())
        x = torch.randn(3,1,16)
        op.capture(None,(x,),x)
        with self.assertRaises(ValueError):
            op(torch.zeros(3,4),x[:,0])
        with self.assertRaises(ValueError):
            op(torch.zeros(3,5),x[:,0].log_softmax(-1))
        with self.assertRaises(ValueError):
            op.capture(None,(x,),x)

    def test_joint_win_requires_same_baseline(self):
        from tokennative.analyze import passes
        ref = dict(CHAIRi=.05,CHAIRs=.18,Recall=.62)
        for field in ref:
            x = dict(CHAIRi=.04,CHAIRs=.16,Recall=.64)
            self.assertTrue(passes(x,ref))
            x[field] = ref[field]
            self.assertFalse(passes(x,ref))

    def test_official_object_and_sentence_counts(self):
        from tokennative.analyze import partition,counts
        import numpy as np
        def row(good,caption):
            words = ['person']+(['dog'] if good else ['cat','cat'])
            return dict(mscoco_gt_words=['person','dog'],mscoco_generated_words=words,
                        mscoco_hallucinated_words=[] if good else [['cat','cat']]*2,
                        words=words,caption=caption)
        bad,good = row(False,'x'),row(True,'y')
        arms = {'base':[good,bad],'hullu':[bad,bad],'tilt':[good,good]}
        data = {k:np.stack([counts(i) for i in v]) for k,v in arms.items()}
        result = partition(data,data,arms,slice(None))
        self.assertTrue(result['passes'])
        self.assertEqual(result['turnover']['tilt_minus_hullu']['removed'],4)
        self.assertEqual(result['turnover']['tilt_minus_hullu']['fixed'],2)
        self.assertAlmostEqual(result['arms']['hullu']['CHAIRi'],2/3)
        self.assertEqual(result['paired']['tilt_minus_base']['recall']['delta'],.25)

    def test_single_prefix_tilt_keeps_original_vocabulary(self):
        from tokennative.revis_run import GreedyTilt
        editor = Recorder()
        op = GreedyTilt(2,editor)
        for step in range(3):
            states = torch.randn(1,1,12)
            scores = torch.zeros(1,1,32064)
            scores[0,0,5] = 3
            op.capture(None,(states,),scores)
            ids = torch.tensor([[6,7]+[5]*step])
            new = op(ids,scores[:,0])
            self.assertEqual(new.argmax(),5)
            self.assertTrue(torch.isneginf(new[:,32000:]).all())
            self.assertEqual(editor.calls[-1][0].tolist(),[[5]*step])

    def test_unrelated_import_never_performs_an_evaluation(self):
        from tokennative.revis_run import missing
        with self.assertRaises(RuntimeError):
            missing('unused')

    def test_zero_threshold_keeps_prior_positive_rules(self):
        from tokennative.threshold import centered
        from tokenbeam.policy import tilt
        values = centered([-.25,3.,1.,-4.,0.])
        args = ([4,5,6,7,8],[6.,5.,4.,3.,2.],set(),{4,5,6,7,8},False,
                {t:t-4 for t in range(4,9)},values)
        self.assertEqual(tilt(*args)[1],[-.25,1.5,0.,-3.,0.])

    def test_threshold_net_improvement_cannot_hide_more_spoiled_images(self):
        from tokennative.threshold import eligible
        arms = dict(tilt=dict(chair_i=.05,chair_s=.16,recall=.64),
                    zero=dict(chair_i=.04,chair_s=.15,recall=.64))
        turns = dict(tilt=dict(introduced=3),zero=dict(introduced=4))
        self.assertFalse(eligible(arms,turns))
        turns['zero']['introduced'] = 3
        self.assertTrue(eligible(arms,turns))

    def test_initial_status_defines_the_denominator(self):
        import numpy as np
        from tokennative.diagnose import compare
        bad = np.array([True,True,False,False,False])
        status = compare(bad,np.array([False,True,False,True,False]),
                             np.array([True,True,False,True,True]))
        self.assertEqual(status['fixed']['total'],2)
        self.assertEqual(status['introduced']['total'],3)
        self.assertEqual(status['fixed']['tilt_only'],1)
        self.assertEqual(status['introduced']['other_only'],1)
        self.assertEqual(status['introduced']['both'],1)
