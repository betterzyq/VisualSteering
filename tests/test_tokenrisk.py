from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenrisk import active,YES


class TokenRisk(unittest.TestCase):
    def test_scope(self):
        self.assertEqual([active(dict(token=YES,margin=m,tie=m==0)) for m in [0,.01,1.5,1.51]],
                         [False,True,True,False])
