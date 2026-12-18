"""A single image-level order statistic per evidence source, no threshold grid."""
from pathlib import Path
import sys
import numpy as np
from last31.metrics import bootstrap,count
from . import C,stamp,save,load,digest,require
from .shield import read_scores,readout,binary


def threshold(values,inverse,correct,train):
    n = len(np.unique(inverse[train]))
    image = np.zeros(inverse.max()+1)
    np.maximum.at(image,inverse,np.where(train&correct,values,0))
    k = (n+1)//100
    return float(np.sort(image)[-k]) if k else None


def scores(z,e,g):
    t,gap,m = readout(z)
    b = binary(t)
    valid = (gap>0)&(b!=0)&(abs(m)<=4)
    return b,dict(double=np.where(valid,np.minimum(-b*e,-b*g)-abs(m),0),
                  single=np.where(valid,-b*e-abs(m),0))


def metrics(y,b,p,ids,ref=None):
    q = count(y,b,p,b!=p,b!=p,np.zeros(len(y),bool))
    for k in ['ties','written','triggered']:
        q.pop(k)
    hurt = (y==b)&(p!=y)
    images = len(np.unique(ids))
    hits = len(np.unique(ids[hurt]))
    q.update(risk=q['hurt']/int((b==y).sum()),images=images,hurt_images=hits,
             image_risk=hits/images,interval=bootstrap(ids)((p==y).astype(int)-(b==y)))
    if ref is not None:
        q['main_minus_this'] = bootstrap(ids)((ref==y).astype(int)-(p==y))
    return q


def screen(prior,out):
    sig = stamp()
    rows = load(prior/'calibration.json')
    ids = np.array([r['sha'] for r in rows])
    y = np.array([1 if r['truth']=='yes' else -1 for r in rows])
    z = np.load(out/'calibration/calibration/z.npy')[:,0].astype(np.float32)
    b,a = scores(z,*read_scores(out,rows))
    unique,inv = np.unique(ids,return_inverse=True)
    require(len(unique)==300 and np.array_equal(b,np.load(out/'calibration-answer.npz')['pad']),'Pool')
    fold = np.random.default_rng(C['seed']).permutation(len(unique))[inv]%5
    info = load(out/'calibration-steps.json')
    allowed = np.array([info.get(str(i),{}).get('moves',{}).get('shield',{}).get('ok',False)
                        for i in range(len(rows))])
    lock,table = {},{}
    for name,s in a.items():
        lock[name] = threshold(s,inv,b==y,np.ones(len(b),bool))
        levels = [threshold(s,inv,b==y,fold!=k) for k in range(5)]
        act = (s>np.array(levels)[fold])
        if name=='double':
            act &= allowed
        table[name] = dict(metrics(y,b,np.where(act,-b,b),ids),fold_thresholds=levels)
    main = table['double']
    go = main['net']>=3 and main['risk']<=.01 and main['image_risk']<=.01
    r = dict(signature=sig,lock=lock,oof=table,passed=go,fit=digest(out/'fit.json'))
    save(out/'rank.json',r)
    print(go,lock,table)


if __name__=='__main__':
    screen(*map(Path,sys.argv[1:]))
