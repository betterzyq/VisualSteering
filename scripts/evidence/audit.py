"""Fixed matched controls and a nearest equal-radius solution for a fixed logit block."""
from pathlib import Path
import sys
import numpy as np
from safetensors import safe_open
from last31.metrics import disturbance,bootstrap
from last31.cache import readout,binary
from . import C,YES,NO,GROUPS,paths,stamp,require,load,save,digest
from .probe import class_index
from .training import M
from .shield import steps,Head,read_head


def conserve(h,rows,sign):
    """Set pair logsumexp and signed gap, leave other selected logits unchanged."""
    radius = np.linalg.norm(h)
    A = rows/np.sqrt(radius**2/len(h)+1.e-5)
    z = A@h
    total = np.logaddexp(z[0],z[1])
    target = z.copy()
    target[:2] = [total-np.logaddexp(0,-sign*.125),total-np.logaddexp(0,sign*.125)]
    q,r = np.linalg.qr(A.T,mode='reduced')
    offset = q@np.linalg.solve(r.T,target)
    rem = radius**2-offset@offset
    free = h-q@(q.T@h)
    if rem<0 or np.linalg.norm(free)<1.e-9:
        return None
    return offset+free*(np.sqrt(rem)/np.linalg.norm(free))


def image_test(rows,b,m,gap,y,out):
    obj = load(out/'study.json')
    weights = np.array(load(out/'fit.json')['weights'])
    scale = np.load(out/'scores.npy')[:M]*weights[:,0,None]+weights[:,1,None]
    cls = class_index(obj)
    names = {'Is there a '+name+' in the image?':cls[int(k)] for k,name in obj['categories'].items()}
    idx = np.array([names[r['text']] for r in rows])
    images,inverse = np.unique([r['sha'] for r in rows],return_inverse=True)
    random = np.random.default_rng(1221)
    costs = []
    require(load(out/'shield-lock.json')['plan']['shield']==[1,0],'Rule')
    for _ in range(200):
        donor = random.integers(M,size=len(images))[inverse]
        e,g = scale[donor,:,idx].T
        act = (gap>0)&(b!=0)&(abs(m)<=4)&(np.minimum(-b*e,-b*g)>abs(m))
        costs.append([int((act&(b!=y)).sum()),int((act&(b==y)).sum()),int((act*np.where(b==y,-1,1)).sum())])
    a = np.array(costs)
    return dict(fixed=float(a[:,0].mean()),hurt=float(a[:,1].mean()),net=float(a[:,2].mean()),
                net_quantiles=np.quantile(a[:,2],[.025,.5,.975]).tolist())


def matched(h,z,b,y,indices,head):
    rng = np.random.default_rng(1221)
    moves = {k:[] for k in ['axis','shield','random64','top8','pair','pair64']}
    with safe_open(head.path,framework='pt',device='cpu') as f:
        out = f.get_tensor('language_model.lm_head.weight').numpy()
        for i in indices:
            base = z[i].copy()
            base[[YES,NO]] = -np.inf
            top = np.argsort(-base,kind='stable')[:64]
            rnd = rng.choice(np.flatnonzero(np.isfinite(base)),64,replace=False)
            def matrix(index):
                return out[index].astype(float)*head.w.numpy()
            axis = -b[i]*head.axis
            main = steps(h[i],axis,matrix(top))
            for k in ('axis','shield'):
                moves[k].append(main.get(k))
            for k,ids in [('top8',top[:8]),('random64',rnd)]:
                moves[k].append(steps(h[i],axis,matrix(ids)).get('shield'))
            for k,n in [('pair',0),('pair64',64)]:
                moves[k].append(conserve(h[i],matrix([YES,NO]+top[:n].tolist()),-b[i]))
    measures = {}
    for k,acts in moves.items():
        x = np.stack([u if u is not None else h[i] for i,u in zip(indices,acts)]).astype('float16').astype(float)
        logits = head.vocab(x)
        t,gap,m = readout(logits)
        selected = (binary(t)==-b[indices])&(gap>0)
        a = [disturbance(z[i],q) for i,q in zip(indices,logits)]
        norm = np.linalg.norm(h[indices],axis=1)
        dist = np.linalg.norm(x-h[indices],axis=1)/norm
        drift = abs(np.linalg.norm(x,axis=1)/norm-1)
        kl = np.array([v['kl'] for v in a])
        mass = np.array([v['abs_mass_change'] for v in a])
        safe = selected&(drift<=.0005)&(dist<=.2)&(kl<=C['kl'])&(mass<=C['mass'])
        measures[k] = dict(safe=safe,kl=kl,mass=mass,drift=drift,chord=dist,
            gap_error=abs(m*b[indices]+.125),tv=np.array([v['tv'] for v in a]))
    common = np.logical_and.reduce([v['safe'] for v in measures.values()])
    result = {}
    for k,data in measures.items():
        m = data['safe']
        result[k] = dict(accepted=int(m.sum()),fixed=int((m&(b[indices]!=y[indices])).sum()),
            hurt=int((m&(b[indices]==y[indices])).sum()),
            mean={key:float(v[common].mean()) if common.any() else None for key,v in data.items() if key!='safe'})
    prob = np.exp(z[indices].astype(float)-z[indices].max(1)[:,None])
    other = 1-(prob[:,YES]+prob[:,NO])/prob.sum(1)
    deltas = measures['axis']['kl']-measures['shield']['kl']
    return dict(n=len(indices),common=int(common.sum()),lower_kl=int((common&(deltas>0)).sum()),
                mean_other=float(other.mean()),controls=result)


def run(root,prior,out,group):
    sig = stamp()
    require(group in (*GROUPS,'fresh'),'Group')
    src,path = paths(root)
    head = Head(path/'model-00003-of-00003.safetensors',read_head(path,load(src/'run.json')['signature']['model']))
    if group=='fresh':
        f = out/group
        rows = load(f/'rows.json')
        h,z = np.load(f/'h.npy'),np.load(f/'z.npy')
    else:
        f = out/('calibration' if group=='calibration' else 'review')/group
        rows = load(prior/(group+'.json'))
        h,z = np.load(f/'h.npy')[:,2,0],np.load(f/'z.npy')[:,0]
    h,z = h.astype(float),z.astype(np.float32)
    t,gap,m = readout(z)
    b = binary(t)
    a = np.load(out/(group+'-answer.npz'))
    require(np.array_equal(a['pad'],b) and np.array_equal(a['ids'],[r['sha'] for r in rows]),'Alignment')
    y = a['truth']
    info = matched(h,z,b,y,np.flatnonzero(a['direct']!=b),head)
    if group!='calibration':
        info['donor'] = image_test(rows,b,m,gap,y,out)
    info['signature'] = sig
    save(out/(group+'-effects.json'),info)
    print(group,info['n'],info['common'],info.get('donor'))


if __name__=='__main__':
    for g in sys.argv[4:]:
        run(*map(Path,sys.argv[1:4]),g)
