import unittest
from types import SimpleNamespace
import torch
from tiltprotocol.native import Revis, PARAMS


class TraceTest(unittest.TestCase):
    def test_beams(self):
        adapter = Revis.__new__(Revis)
        adapter.layer = torch.nn.Identity()
        handle = adapter.layer.register_forward_hook(lambda *a: None)
        adapter.hook = SimpleNamespace(handle=handle)
        model = SimpleNamespace(generate=lambda ids,**kw: adapter.layer(ids))
        kw = dict(num_beams=3,do_sample=False,max_new_tokens=64,use_cache=True)
        row = {}
        with adapter.trace(model,row):
            model.generate(torch.zeros(3,4,4096),**kw)
            adapter.layer(torch.zeros(3,1,4096))
        self.assertEqual(row,dict(hook_calls=2,prefill=4))
        with self.assertRaisesRegex(ValueError,'Native decoding'), adapter.trace(model,{}):
            model.generate(None,**dict(kw,num_beams=1))
        handle.remove()
        with self.assertRaisesRegex(ValueError,'Missing REVIS'), adapter.trace(model,{}):
            model.generate(torch.zeros(3,4,4096),**kw)
        self.assertEqual(PARAMS,dict(layer_idx=27,alpha_vis=2.5,tau_low=.2,risk_gamma=1.))

    def test_protocol_guard(self):
        from tiltprotocol.report import verify_trace,PROMPT
        step = dict(index=0,prompt=PROMPT,prefill=625,tokens=32,hook_calls=34)
        self.assertEqual(verify_trace([step],1),34)
        for key,value in [('index',1),('prompt','other'),('prefill',1),('tokens',35),('hook_calls',65)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_trace([dict(step,**{key:value})],1)
