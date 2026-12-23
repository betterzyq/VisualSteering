"""Frozen protocol, image-wise DeCo accounting and comparative estimates."""
from pathlib import Path
import sys
import csv
import numpy as np
from tokennative.analyze import analyze
from tokennative.diagnose import compare
from tokennative.prepare import load,digest,dump,check
from .validate import REPORT
from .panel import RISK
from .choose import choose

ARMS = ('base','fixed','hullu','tilt')
PAIRS = [('tilt','base'),('tilt','fixed'),('tilt','hullu'),('fixed','base'),('hullu','base')]


def effective(scores):
    x,b,t = (scores[n] for n in ('tilt','base','fixed'))
    return (all(x[k]<min(b[k],t[k]) for k in ['CHAIRi','CHAIRs']) and
            x['Recall']>=b['Recall']-.01 and x['mean_words']>=.98*b['mean_words'])


def verify_runs(work,old):
    val = work/'val'
    lock = load(val/'locked.json')
    choice = load(work/'choice.json')
    check(digest(work/'choice.json')==lock['choice'] and
          lock['method']==choice['selected']==choose(choice['arms'],choice['edits']),'Model choice')
    check(digest(work/'risk.json')==lock['risk']==RISK and digest(val/'paths.yaml')==lock['config'],'Frozen inputs')
    check(digest(old/'report.json')==REPORT,'Reference comparison')
    archive = load(old/'report.json')
    check(load(val/'scoring/receipt.json')==archive['scorer'],'Scoring assets')
    for arm in ARMS:
        if arm!='hullu':
            done = load(val/(arm+'.done.json'))
            check(digest(val/(arm+'.jsonl'))==done['captions'] and done['images']==500 and
                  digest(val/(arm+'.steps.jsonl'))==done['steps'],'Completion records')
        if arm!='tilt':
            prior = archive['runs']['tilt' if arm=='fixed' else arm]
            check(prior['generated']==digest(val/(arm+'.jsonl')) and
                  prior['evaluated']==digest(val/'scoring'/(arm+'.json')),'Archived evaluation')
    fixed = load(val/'fixed.done.json')['signatures']
    selected = load(val/'tilt.done.json')
    check(selected['signatures']=={p:dict(sig,risk=RISK) for p,sig in fixed.items()},'Same frozen evidence')
    return lock,archive


def evaluate(prior,old,work):
    lock,archive = verify_runs(work,old)
    val = work/'val'
    result = analyze(prior,val,arms=ARMS,pairs=PAIRS)
    result['lock'] = lock
    flags = {}
    for arm in ARMS:
        rows = load(val/'scoring'/(arm+'.json'))['full_chair_output']['sentences']
        flags[arm] = np.array([bool(r['mscoco_hallucinated_words']) for r in rows])
    for name,index in [('combined',slice(None)),('pilot',slice(0,100)),('remaining',slice(100,None))]:
        panel = result[name]
        for arm in ['base','hullu','fixed']:
            check(panel['arms'][arm]==archive[name]['arms']['tilt' if arm=='fixed' else arm],'Historical metrics drift')
        panel['effective'] = effective(panel['arms'])
        panel['overlap'] = {arm:compare(flags['base'][index],flags['tilt'][index],flags[arm][index])
                            for arm in ['fixed','hullu']}
    return result


if __name__=='__main__':
    prior,old,work = map(Path,sys.argv[1:4])
    result = evaluate(prior,old,work)
    if sys.argv[4]=='check':
        check(result==load(work/'report.json'),'Recompute')
    else:
        dump(work/'report.json',result)
        with (work/'metrics.csv').open('x',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['panel','arm','n','CHAIRi_pct','CHAIRs_pct','Recall_pct','instance_recall_pct',
                             'mean_words','fixed_vs_base','introduced_vs_base'])
            for name in ('combined','pilot','remaining'):
                panel = result[name]
                for arm,x in panel['arms'].items():
                    d = panel['turnover'].get(arm+'_minus_base',{})
                    writer.writerow([name,arm,panel['n'],*[round(100*x[k],5) for k in
                                    ('CHAIRi','CHAIRs','Recall','instance_recall')],
                                    round(x['mean_words'],3),d.get('fixed',0),d.get('introduced',0)])
    print('Effective',result['combined']['effective'],'all three vs HulluEdit',result['combined']['passes'])
