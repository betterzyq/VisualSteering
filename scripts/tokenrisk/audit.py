"""Post-calibration comparisons. Reuse the very same margin-only score across all arms."""
from pathlib import Path
import sys
import numpy as np
from last31 import YES,NO
from . import C,GROUPS,stamp,save,load,digest,require,active
from .policy import Pool,apply
from .dense import possible,fit


def recount(folder,group,t,report,cal):
    work = folder/('calibration' if group=='calibration' else 'review')
    inputs = load(folder/(group+'.json'))
    plans = report['plans']['risk']
    risk = ~t.all
    for j,plan in enumerate(plans):
        hold = t.fold==j if group=='calibration' else t.all
        train = ~hold if group=='calibration' else cal.all
        risk[hold] = apply(cal,train,t,plan)[hold]
    correct = fixed = harmed = 0
    for i,r in enumerate(inputs):
        old = r['token']
        final = old
        if active(r):
            record = load(work/(group+'-%04d.json'%r['index']))
            for key,a in record['actions'].items():
                safe = (not a['tie'] and a['token'] in (YES,NO) and a['kl']<=C['kl']
                        and abs(a['mass_change'])<=C['mass'] and a['error']<=C['tol']
                        and (key=='add' or a['drift']<=C['tol']))
                require((safe and a['token']!=old)==t.changes[key][i],'Independent check')
            if risk[i]:
                plan = plans[t.fold[i] if group=='calibration' else 0]
                final = record['actions']['top'+plan['step']]['token']
                require(final!=old,'No transition')
        y = YES if r['truth']=='yes' else NO
        correct += int(final==y)
        fixed += int(final==y and old!=y)
        harmed += int(final!=y and old==y)
    require((correct,fixed,harmed)==tuple(report['metrics']['risk'][k] for k in
                                         ('correct','fixed','hurt')),'Primary counts')
    return dict(correct=correct,fixed=fixed,hurt=harmed)


def inspect(cal,t,group,plans,reference):
    gate = ~t.all
    for j,p in enumerate(plans):
        if p is None:
            continue
        require(p['kind']=='margin','Margin-only')
        hold = t.fold==j if group=='calibration' else t.all
        train = ~hold if group=='calibration' else cal.all
        sub = hold&t.active
        score = fit(cal,train,'margin',p['ridge'])(t.feat['top'][sub,:2])
        gate[sub] = score>p['threshold']
    arms = dict(direct=gate,top=gate&possible(t),random=gate&possible(t,True))
    for k in ('top44','add','full','shuffle','random44'):
        arms[k] = gate&t.changes[k]
    metrics = {k:t.metric(a) for k,a in arms.items()}
    require(all(metrics['top'][key]==reference[key] for key in metrics['top']),'Dense score mismatch')
    return dict(metrics=metrics,paired={k:t.compare(arms['top' if k in ('random','direct') else 'top44'],a)
                    for k,a in arms.items() if k not in ('top','top44')})


def run(folder):
    results = dict(signature=stamp())
    cal = Pool(folder,'calibration')
    prior = load(folder/'supplement-lock.json')
    supplement = load(folder/'supplement-review.json')
    require(digest(folder/'supplement-lock.json')==supplement['locked'],'Supplement lock')
    seen = set()
    for g in GROUPS:
        t = cal if g=='calibration' else Pool(folder,g)
        require(not seen.intersection(t.ids),'Disjoint images')
        seen.update(t.ids)
        report = load(folder/(g+'-report.json'))
        dense = prior['oof'] if g=='calibration' else supplement[g]
        result = inspect(cal,t,g,dense['plans']['margin'],dense['metrics']['margin'])
        result['primary_recount'] = recount(folder,g,t,report,cal)
        results[g] = result
    require(len(seen)==700,'Image count')
    save(folder/'attribution.json',results)


if __name__=='__main__':
    run(Path(sys.argv[1]))
