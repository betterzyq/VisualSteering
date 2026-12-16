import json
import unittest
import numpy as np
from test_clk_fit import training
from run_cross_layer import screen, encode


class EndToEnd(unittest.TestCase):
    def test_crossfit(self):
        data,audit = {},{}
        for i,k in enumerate(['calibration','development','development-pairs']):
            d = training()
            d.ids += i*100
            data[k] = d,d.pred.astype(float)
            audit[k] = {'parity':{'verified':True}}
        report,raw = screen(data,audit)
        self.assertEqual(len(report['folds']),5)
        self.assertEqual(len(raw['development_product']),24)
        self.assertEqual(report['oof']['geometry']['protected']['all']['n'],24)
        json.dumps(report,default=encode,allow_nan=False)
