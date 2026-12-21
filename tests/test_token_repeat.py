from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenbench import digest,save
from tokenbench.newpool import annotation
from tokenbench.score import read
from tokenbench.rescore import first_edits,changes
from tokenbench.steer import select


class RepeatTests(unittest.TestCase):
    def test_forbid_other_splits(self):
        for name in ('instances_val2014','captions_val2014','test','../',''):
            with self.assertRaises(ValueError):
                annotation(Path('/nonexistent'),Path('/nonexistent'),name)

    def test_first_step(self):
        src = [dict(ids=[6,5,4,2])]
        e = dict(group=[10,5],status='ok',rescue=True,t=1)
        dst = [dict(ids=[6,10,2],events=[e])]
        self.assertEqual(first_edits(src,dst,'sphere'),{'restore_first':1})
        with self.assertRaises(ValueError):
            first_edits(src,dst,'suppress')
        dst[0]['ids'][0] = 8
        with self.assertRaises(ValueError):
            first_edits(src,dst,'sphere')

    def test_no_write_requires_matching_caption(self):
        src = [dict(ids=[6,2])]
        with self.assertRaises(ValueError):
            first_edits(src,[dict(ids=[6,4,2],events=[])],'sphere')

    def test_suppress_retains_weak_action(self):
        proposal = ([4,8],[4,3.5],set(),{4,8},True,{4:0,8:1},[-3.,3.1])
        self.assertEqual(select(*proposal,False),select(*proposal,True))
        self.assertEqual(select(*proposal,True),([8,4],False))

    def test_differences_have_consistent_sign(self):
        t = np.array([[2,2,1,1,2],[0,1,0,1,3],[0,2,0,1,4]])
        d = changes(t,t[::-1])
        self.assertEqual(d,dict(bad_removed=1,bad_added=1,hits_gained=2,hits_lost=2))

    def test_panel_manifest_and_hash(self):
        with TemporaryDirectory() as d:
            f = Path(d)
            save(f/'started.json',{})
            save(f/'0000.json',[dict(ids=[4,2],events=[])])
            save(f/'finished.json',dict(manifest='panel',signature={},seconds=1,peak=1,
                                         extra={},files={'0000.json':digest(f/'0000.json')}))
            self.assertEqual(len(read(f,n=1,manifest='panel')[0]),1)
            with self.assertRaises(ValueError):
                read(f,n=1)
            (f/'0000.json').write_text('[]')
            with self.assertRaises(ValueError):
                read(f,n=1,manifest='panel')

    def test_class_turnover_preserves_same_label_across_id_status(self):
        from tokenbench.coverage import turnover
        before = [{('cat','weak_with_id'):3,('dog','not_weak'):2}]
        after = [{('cat','weak_without_id'):2,('cow','class_unmapped'):1}]
        result = turnover(before,after)
        self.assertEqual(sum(result['removed'].values()),3)
        self.assertEqual(sum(result['added'].values()),1)

    def test_recovery_only_gate_does_not_modify_a_weak_source(self):
        import torch
        from tokenbench.steer import Editor
        editor = Editor.__new__(Editor)
        editor.head = torch.nn.Linear(128,128,bias=False)
        with torch.no_grad():
            editor.head.weight.copy_(torch.eye(128))
        editor.reject = set()
        editor.allow = {4,5,6}
        editor.vocab = {4:0,5:1}
        editor.articles = {3}
        editor.restore,editor.suppress = True,False
        editor.values = np.array([[-2,4],[-2,4]])
        h = torch.ones(2,128)
        h[:,5] = 3
        h[0,4] = h[1,6] = 3.25
        choices = h.argmax(-1).tolist()
        records = [dict(ids=[3],events=[]) for _ in range(2)]
        editor.step(h,h,choices,records,1)
        self.assertEqual(choices,[4,5])
        self.assertFalse(records[0]['events'])
        self.assertTrue(records[1]['events'][0]['rescue'])
