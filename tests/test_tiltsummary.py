from pathlib import Path
import unittest
from tiltsummary.combine import summarize
from tiltsummary.revis import OLD,FINAL
from tokennative.prepare import load,digest


class TestSummary(unittest.TestCase):
    def test_two_arms_two_protocols(self):
        docs = Path(__file__).resolve().parents[1]/'docs'
        a = docs/'token-selection/report.json'
        b = docs/'token-native/revis-results.json'
        self.assertEqual(digest(a),FINAL)
        self.assertEqual(digest(b),OLD)
        ref = load(b)
        new = load(b)
        new['arms']['tilt']['tokens'] = 75.
        rows = summarize(load(a),new,ref)
        self.assertEqual([r[1] for r in rows],[500]*4+[100]*4)
        self.assertEqual(rows[5][-2],106.99)
        self.assertEqual(rows[-1][-2],75.)
        self.assertTrue(all(r[8] is None for r in rows[4:]))
        self.assertTrue(all(r[8] is not None for r in rows[:4]))
        self.assertEqual([r[2] for r in rows],['base','fixed','hullu','tilt','base','fixed','revis','tilt'])
        new['arms']['revis']['tokens']=12
        with self.assertRaises(ValueError):
            summarize(load(a),new,ref)
