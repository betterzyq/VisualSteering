"""Descriptive paired comparison to the previous locked rule. No parameter selection."""
from pathlib import Path
import sys
import numpy as np
from localview.extension import decisions
from localview.policy import Pool as Previous
from . import GROUPS,load,save,require
from .policy import Pool,predict,candidates


def compare(current,prior):
    cal = Pool(current,'calibration')
    plan = load(current/'lock.json')['plans']['risk']
    info = {}
    for g in GROUPS:
        t = Pool(current,g)
        rows = load(current/(g+'.json'))
        if g!='extension':
            prev = Previous(prior,g)
            require(np.array_equal(prev.ids,t.ids) and np.array_equal(prev.base,t.base)
                    and np.array_equal(prev.y,t.y),'Prior group')
            old = (prev.base==1)&prev.change['local_zoom_8']
        else:
            old = []
            for i,row in enumerate(rows):
                a = load(prior/'extension'/('trial-%04d.json'%i))
                require(a['index']==row['index'] and a['base']['token']==row['token'],'Order')
                choice = decisions(a).get('main')
                old.append(bool(choice and choice['safe'] and choice['token']!=row['token']))
            old = np.array(old)
        expected = load(prior/'paired-audit.json')[g]['main']['net']
        require(t.metric(old)['net']==expected,'Previous score')
        stats = dict(previous=t.metric(old),fixed44_minus_old=t.compare(t.changes['top44'],old),
            yes44_minus_old=t.compare(t.changes['top44']&(t.base==1),old))
        if g!='calibration' and plan:
            changed = candidates(t,plan)
            s = predict(cal,t,candidates(cal,plan),changed,plan,'top')[changed]
            stats['primary_scores'] = dict(n=len(s),minimum=float(s.min()) if len(s) else None,
                maximum=float(s.max()) if len(s) else None,accepted=int((s>plan['threshold']).sum()))
        info[g] = stats
    return info


if __name__=='__main__':
    current,prior = map(Path,sys.argv[1:])
    save(current/'diagnostics.json',compare(current,prior))
