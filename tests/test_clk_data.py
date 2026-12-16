from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from clk.data import check_split, margins, margin_parity


class DataChecks(unittest.TestCase):
    def test_image_alias(self):
        check_split(({1},{'aa'}),({2},{'bb'}))
        for other in [({1},{'bb'}),({2},{'aa'})]:
            with self.assertRaises(ValueError):
                check_split(({1},{'aa'}),other)

    def test_head(self):
        raw = torch.tensor([[1.,2.,2.,1.]],dtype=torch.float16)
        head = torch.eye(4)[:2]
        v = margins(raw,torch.ones(4).half(),head,1e-5)
        self.assertLess(abs(v[0]+1/np.sqrt(2.5)),.001)
        self.assertTrue(margin_parity(v,v)['verified'])
        self.assertFalse(margin_parity(v,v+.5)['verified'])
        self.assertFalse(margin_parity(np.array([.01]),np.array([-.01]))['verified'])
