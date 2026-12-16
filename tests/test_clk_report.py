"""Check published aggregate denominators and decision without opening the archive."""
import json
from pathlib import Path
import unittest

from test_clk_fit import C
from clk.evaluate import decision
from clk.fit import CONFIG, GROUPS
from clk.data import digest


class PublishedAggregates(unittest.TestCase):
    def test_accounting(self):
        path = Path(__file__).resolve().parents[1]/'docs/cross-layer'
        r = json.loads((path/'aggregate.json').read_text())
        self.assertEqual(r['protocol_sha256'],digest(CONFIG))
        self.assertEqual(r['decision'],decision(r['development'],True))
        self.assertFalse(r['decision']['recommend_forward'])
        for split in ('oof','development','development-pairs'):
            section = r[split]
            counts = C['counts_TP_TN_FP_FN']['calibration' if split=='oof' else split]
            for variant in section['geometry'].values():
                for k,n in zip(GROUPS,counts):
                    self.assertEqual(sum(variant[k]['status'].values()),n)
                    m = section['metrics']['product']['yes' if k[1]=='P' else 'no']
                    self.assertEqual(variant[k]['triggered'],m['hits' if k[0]=='F' else 'false_triggers'])
                    self.assertEqual(variant[k]['triggered'],variant[k]['status'].get('over_budget',0))
                self.assertEqual(variant['all']['writable'],0)
            mm = section['mismatch']
            self.assertEqual(mm['available']+sum(mm['excluded'].values()),sum(counts))
        a = json.loads((path/'calibration-distances.json').read_text())
        self.assertEqual(a['all']['protected']['required']['n'],r['oof']['geometry']['protected']['all']['triggered'])
        self.assertGreater(a['errors']['protected']['lower']['min'],C['rho'])
