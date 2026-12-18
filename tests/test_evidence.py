import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class Evidence(unittest.TestCase):
    def test_coverage(self):
        from evidence.prepare import retained
        self.assertEqual(retained((0,0,4,1),8,4),.5)
        self.assertEqual(retained((1,0,1,2),4,8),0)
        self.assertEqual(retained((1,2,1,3),4,8),1)
