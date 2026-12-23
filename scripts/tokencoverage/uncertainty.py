"""Exploratory image bootstrap. Re-select the equal candidate budget on each draw."""
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokenbeam import save,load,paths,digest,require
from tokenbeam.score import records
from tokencausal.measure import parser
from .audit import opportunities,summarize


def paired_budget(cases,n,errors,reps=10000):
    ranked = sorted(cases,key=lambda r:-r[1])
    idx = np.array([r[4] for r in ranked],dtype=int)
    weak = np.array([r[0]<-1 for r in ranked],dtype=bool)
    protected = np.array([r[3] for r in ranked],dtype=bool)
    seen = set()
    first = np.zeros(len(cases),dtype=bool)
    for i,row in enumerate(ranked):
        key = (row[4],row[5])
        if row[2] and row[6] and key not in seen:
            seen.add(key)
            first[i] = True
    # All events sharing an image-category have the same visual score.
    require(np.array_equal(errors,np.asarray(errors,int)) and len(errors)==n,'Pair counts')
    rng = np.random.default_rng(122319)
    samples = []
    for i in range(reps):
        copies = np.bincount(rng.integers(n,size=n),minlength=n)
        w = copies[idx]
        k = w[weak].sum()
        chosen = np.clip(k-w.cumsum()+w,0,w)
        require(chosen.sum()==k,'Equal budget')
        total = copies@errors
        if total>0:
            diff = chosen-w*weak
            samples.append([(diff@first)/total,(diff@protected)/n])
    return dict(replicates=len(samples),ci95=dict(zip(['confirmed_coverage_delta','instance_flags_per_image_delta'],
                np.quantile(samples,[.025,.975],axis=0).T.tolist())))


def run(root,stage,prior,work):
    seq = records(work,'base')[0]
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    ref = load(work/'references.json')
    require(ref['manifest']==digest(work/'rows.json'),'Reference order')
    parsed = [set(parse(tok.decode(s,skip_special_tokens=True).strip())[1]) for s in seq]
    errors = np.array([len(p.difference(r['union'])) for p,r in zip(parsed,ref['items'])])
    cases = opportunities(prior,load(work.parent/'risk.json'),np.load(work/'scores.npy'),seq,ref['items'],parsed)
    return dict(pairs=int(errors.sum()),audit=summarize(cases),bootstrap=paired_budget(cases,len(seq),errors))


if __name__=='__main__':
    work = Path(sys.argv[4])
    r = run(*map(Path,sys.argv[1:5]))
    if sys.argv[5]=='check':
        require(r==load(work/'uncertainty.json') and r['audit']==load(work/'results.json')['audit']['base'],'Audit drift')
    else:
        save(work/'uncertainty.json',r)
    print(r['bootstrap'])
