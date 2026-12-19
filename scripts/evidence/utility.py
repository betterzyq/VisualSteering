"""Post hoc comparison at matched change counts. Aggregates only."""
from pathlib import Path
import sys
import numpy as np
from . import require,load,digest,save,stamp
from last31.cache import readout,binary
from last31.metrics import bootstrap


def wilson(hits,n):
    z = 1.95996398454
    p = hits/n
    a = (p+z*z/(2*n))/(1+z*z/n)
    r = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [a-r,a+r]


def match(base,m,gap,e,k):
    values = -base*(m+e)
    eligible = np.flatnonzero((gap>0)&(values>0)&(base!=0))
    require(k<=len(eligible),'Insufficient flips')
    idx = eligible[np.argsort(-values[eligible],kind='stable')[:k]]
    result = base.copy()
    result[idx] *= -1
    return result


def read(out,g):
    folder = out/g
    receipt = load(folder/'finished.json')
    for name in ['z.npy','ev.npy']:
        require(digest(folder/name)==receipt['files'][name],'Inputs')
    a = np.load(out/(g+'-answer.npz'))
    z = np.load(folder/'z.npy').astype(np.float32)
    e = np.load(folder/'ev.npy')[:,0]
    t,gap,m = readout(z)
    b = binary(t)
    original = a['shield' if g=='fresh' else 'original']
    require(np.array_equal(b,a['pad']) and
        np.array_equal(np.where((gap>0)&(b*(m+e)<0),-b,b),a['fusion']),'Reproduce fusion')
    fixed = match(b,m,gap,e,int((original!=b).sum()))
    return dict(y=a['truth'],b=b,ids=a['ids'],original=original,fusion=a['fusion'],matched=fixed)


def evaluate(data):
    ids,y,b = data['ids'],data['y'],data['b']
    interval = bootstrap(ids)
    result = {}
    f,h = {},{}
    for key in ['original','fusion','matched']:
        p = data[key]
        f[key] = ((p==y)&(b!=y)).astype(int)
        h[key] = ((p!=y)&(b==y)).astype(int)
        result[key] = dict(changed=int((p!=b).sum()),fixed=int(f[key].sum()),hurt=int(h[key].sum()),
                 overlap=int(((p!=b)&(data['original']!=b)).sum()),utility={})
        for k in [1,2,4]:
            gain = f[key]-k*h[key]
            result[key]['utility'][str(k)] = dict(vs_base=interval(gain),
                 original_minus_method=interval(f['original']-k*h['original']-gain))
        result[key]['harms_saved_by_original'] = interval(h[key]-h['original'])
        result[key]['fixes_lost_by_original'] = interval(f[key]-f['original'])
    return result


def run(out):
    sig = stamp()
    blocks = [read(out,k) for k in ['fresh','second']]
    pool = {k:np.concatenate([a[k] for a in blocks]) for k in blocks[0]}
    require(len(np.unique(pool['ids']))==1600,'Images')
    table = load(out/'second-report.json')['table']
    results = dict(signature=sig,first=evaluate(blocks[0]),second=evaluate(blocks[1]),
        both=evaluate(pool),image_ci={k:wilson(v['hurt_images'],v['images']) for k,v in table.items()})
    save(out/'utility.json',results)
    print(results['both'],results['image_ci']['single'])


if __name__=='__main__':
    run(Path(sys.argv[1]))
