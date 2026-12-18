"""Evaluate the second reserved group once with the previously saved gates."""
from pathlib import Path
import sys
import numpy as np
from . import stamp,require,load,save,digest,paths
from .rank import scores,metrics
from .shield import simulate,readout,Head,read_head
from .audit import matched


def run(root,out):
    sig = stamp()
    src,path = paths(root)
    f = out/'second'
    receipt = load(f/'finished.json')
    require(receipt['signature']['rank']==digest(out/'rank.json') and
            receipt['signature']['lock']==digest(out/'shield-lock.json'),'Frozen')
    for name,sha in receipt['files'].items():
        require(digest(f/name)==sha,'File')
    rank = load(out/'rank.json')
    require(rank['fit']==digest(out/'fit.json'),'Frozen readout')
    levels = rank['lock']
    require(load(out/'shield-lock.json')['plan']['shield']==[1,0],'Previous gate')
    head = Head(path/'model-00003-of-00003.safetensors',read_head(path,load(src/'run.json')['signature']['model']))
    h = np.load(f/'h.npy').astype(float)
    z = np.load(f/'z.npy').astype(np.float32)
    e,g = np.load(f/'ev.npy').T
    rows = load(f/'rows.json')
    y = np.array([1 if r['truth']=='yes' else -1 for r in rows])
    ids = np.array([r['sha'] for r in rows])
    old = np.load(out/'fresh-answer.npz')
    require(len(np.unique(ids))==800 and not set(ids)&set(old['ids']),'Unique')
    b,a = scores(z,e,g)
    require(np.all(b!=0),'Binary baseline')
    info = simulate(h,z,b,np.flatnonzero(a['double']>0),head)
    ok = np.array([info.get(i,{}).get('moves',{}).get('shield',{}).get('ok',False) for i in range(len(b))])
    _,gap,m = readout(z)
    main = a['double']>levels['double']
    proposals = dict(pad=np.zeros(len(b),bool),double=main&ok,direct=main,
                     single=a['single']>levels['single'],original=ok,
                     fusion=(gap>0)&(b*(m+e)<0))
    answers = {k:np.where(v,-b,b) for k,v in proposals.items()}
    table = {}
    for k,p in answers.items():
        q = metrics(y,b,p,ids,answers['double'])
        table[k] = dict(q,fp_fixed=int(((b==1)&(p!=b)&(y==-1)).sum()),
                        tp_hurt=int(((b==1)&(p!=b)&(y==1)).sum()))
    # Only previously frozen methods have prospective predictions in both groups.
    shared = {}
    for k,old_k in [('original','shield'),('fusion','fusion')]:
        merged = lambda first,second: np.concatenate([first,second])
        shared[k] = metrics(merged(old['truth'],y),merged(old['pad'],b),merged(old[old_k],answers[k]),
            merged(old['ids'],ids),merged(old['shield'],answers['original']))
    effects = matched(h,z,b,y,np.flatnonzero(main&ok),head) if (main&ok).any() else None
    q = table['double']
    result = dict(signature=sig,receipt=receipt,rank=rank,table=table,shared=shared,
        candidates=len(info),parity=sum(v['parity'] for v in info.values()),ties=int((gap==0).sum()),
        same_direct=bool(np.array_equal(answers['double'],answers['direct'])),geometry=effects,
        passed=bool(q['interval']['ci95'][0]>0 and q['image_risk']<=.01 and q['risk']<=.01 and
                    table['single']['main_minus_this']['ci95'][0]>0))
    save(out/'second-report.json',result)
    save(out/'second-steps.json',info)
    with (out/'second-answer.npz').open('xb') as file:
        np.savez(file,**answers,truth=y,ids=ids)
    print(q,shared,result['passed'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
