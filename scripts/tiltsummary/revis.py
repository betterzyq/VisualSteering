"""Independent, fixed-method transfer to the archived REVIS protocol."""
from pathlib import Path
import sys
from tokennative.prepare import digest,load,dump,check
from tokennative.revis_run import run,panel
from tokencoverage.risk import RiskPolicy
from tokenselection.panel import RISK
from tokenbeam import stamp

OLD = 'cd4f9c1cef89114f9b393e1cbb42a9d307d0c77e0b84bbe8578287c4fee921f8'
FINAL = 'e98bddac1e725a6d188a84aba8b173ea40679ea3056000c1ffd20846025c2a69'
SCORES = 'c0ef891f26c0ad4d3eda2b9cfab2ecf3833584d2cea566c9f065107acaf981a8'


def validate(old,final):
    check(digest(old/'revis/summary.json')==OLD and digest(final/'report.json')==FINAL,'Frozen results')
    native = load(final/'report.json')
    check(native['lock']['method']=='risk' and native['lock']['risk']==digest(final/'risk.json')==RISK,'Risk model')
    prior = load(old/'revis/summary.json')
    for arm in ('base','revis','tilt'):
        folder = old/'revis'/arm
        pred, = folder.glob('chair/*/chair_captions.jsonl')
        sig = prior['runs'][arm]
        check(load(folder/'done.json')==sig and digest(pred)==sig['captions'] and
              digest(pred.parent/'chair_captions_chair_results.json')==sig['metrics'],'Archived '+arm)
    check(digest(old/'revis/scores.npy')==SCORES,'Image scores')
    return native


def execute(root,prior,old,final,out):
    sig = stamp()
    native = validate(old,final)
    work = out/'revis'
    work.mkdir()
    for name in ('1','rows.json','questions.jsonl','scores.npy','vision.json','prepare.json','revis','base'):
        (work/name).symlink_to(old/'revis'/name)
    (out/'scoring').symlink_to(old/'scoring')
    rows = panel(work)
    previous = {r['sha'] for phase in ('pilot','extension') for r in load(prior/phase/'rows.json')}
    check(len(previous)==500 and not previous.intersection(r['sha'] for r in rows),'Overlap')
    dump(out/'lock.json',dict(signature=sig,old=OLD,native=FINAL,scores=SCORES,risk=RISK,n=len(rows)))
    applied = {}
    def make(model,processor,folder,work,name,meta):
        return RiskPolicy(model,processor,folder,work,name,applied,risk_file=final/'risk.json')
    run(root,prior,out,'tilt',policy_factory=make)
    check(applied==dict(load(final/'val/tilt.done.json')['signatures']['pilot'],scores=SCORES)
          and applied['risk']==native['lock']['risk'],'Matching fitted components')
    dump(out/'applied.json',applied)


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))
