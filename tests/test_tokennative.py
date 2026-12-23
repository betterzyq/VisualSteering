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
