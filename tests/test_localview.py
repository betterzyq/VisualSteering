import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from localview import active


class LocalView(unittest.TestCase):
    def test_screen(self):
        self.assertEqual([active(dict(margin=m)) for m in [-2.,0.,.1,2.,2.1]],
                         [True,False,True,True,False])
