"""Tangent word protection followed by a closed-form margin crossing."""
from itertools import product
from pathlib import Path
import math
import sys
import numpy as np
from safetensors import safe_open
from last31.cache import binary, readout, read_head, Head
from last31.metrics import disturbance,bootstrap,count
from . import YES,NO,C,load,save,stamp,digest,require,GROUPS,paths
from .training import N
from .probe import class_index


def steps(h,axis,protect):
    radius = np.linalg.norm(h)
    x = h/radius
    a = axis*radius/math.sqrt(radius**2/len(x)+1.e-5)
    v = a-(a@x)*x
    proj = protect-(protect@x)[:,None]*x
    q = np.linalg.qr(proj.T,mode='reduced')[0]
    moves = {}
    for name,u in [('axis',v),('shield',v-q@(q.T@v))]:
        if np.linalg.norm(u)<1.e-9:
            continue
        u = u/np.linalg.norm(u)
        alpha,beta = a@x,a@u
        r = math.hypot(alpha,beta)
        if alpha>=0 or r<.125:
            continue
        angle = math.atan2(beta,alpha)-math.acos(.125/r)
        moves[name] = radius*(x*math.cos(angle)+u*math.sin(angle))
        if name=='shield':
            moves['add'] = radius*(x+u*math.sin(angle))
    return moves


def simulate(h,z,b,idx,head):
    if not len(idx):
        return {}
    old = head.vocab(h[idx])
    result,tasks = {},[]
    with safe_open(head.path,framework='pt',device='cpu') as f:
        output = f.get_tensor('language_model.lm_head.weight').numpy()
        for j,k in enumerate(idx):
            i = int(k)
            base = z[i].astype(float)
            base[[YES,NO]] = -np.inf
            top = np.argpartition(-base,63)[:64]
            protected = output[top].astype(float)*head.w.numpy()
            result[i] = dict(parity=bool(old[j].argmax()==z[i].argmax()),moves={})
            for name,u in steps(h[i],-b[i]*head.axis,protected).items():
                tasks.append((i,name,u.astype('float16').astype(float)))
    if not tasks:
        return result
    logits = head.vocab(np.stack([x for i,name,x in tasks]))
    for (i,name,x),new in zip(tasks,logits):
        drift = float(abs(np.linalg.norm(x)/np.linalg.norm(h[i])-1))
        distance = float(np.linalg.norm(x-h[i])/np.linalg.norm(h[i]))
        m = disturbance(z[i],new)
        token = int(new.argmax())
        is_flip = token==(YES if b[i]==-1 else NO) and (new==new[token]).sum()==1
        m.update(drift=drift,chord=distance,margin=float(new[YES]-new[NO]),
            flip=bool(is_flip),ok=bool(result[i]['parity'] and is_flip and distance<=.2
            and (drift<=.0005 or name=='add') and m['kl']<=C['kl'] and m['abs_mass_change']<=C['mass']))
        result[i]['moves'][name] = m
    return result


def supports(b,e,g):
    l,r = -b*e,-b*g
    return dict(shield=np.minimum(l,r),region=l,cls=r,blend=(l+r)/2)


def mask(a,margin,valid,rule):
    if rule is None:
        return np.zeros_like(valid)
    lam,tau = rule
    return valid&(a-lam*np.abs(margin)>tau)


def select(a,m,valid,right,train):
    best,plan = (0,0),None
    for rule in product([.5,1,2],[0,.5,1,2]):
        act = mask(a,m,valid,rule)&train
        hurt = int((act&right).sum())
        net = int(act.sum())-2*hurt
        if (net>0 and hurt<=C['risk']*int((right&train).sum()) and (net,-hurt)>best):
            best,plan = (net,-hurt),rule
    return plan


def read_scores(out,rows):
    study = load(out/'study.json')
    weights = load(out/'fit.json')
    require(digest(out/'scores.npy')==weights['scores'],'Scores')
    raw = np.load(out/'scores.npy')
    index = {r['image']:i for i,r in enumerate(study['items'][N:])}
    cls = class_index(study)
    names = {'Is there a '+name+' in the image?':cls[int(k)] for k,name in study['categories'].items()}
    x = np.stack([raw[index[r['image']],:,names[r['text']]] for r in rows])
    w = np.array(weights['weights'])
    return (x*w[:,0]+w[:,1]).T


def score(h,z,e,g,rows,head,locked):
    t,gap,m = readout(z)
    b = binary(t)
    y = np.array([1 if row['truth']=='yes' else -1 for row in rows])
    ids = np.array([row['sha'] for row in rows])
    original = binary(np.array([row['token'] for row in rows]))
    valid = (gap>0)&(b!=0)&(abs(m)<=4)
    support = supports(b,e,g)
    eligible = valid&(support['shield']>.5*abs(m))
    info = simulate(h,z,b,np.flatnonzero(eligible),head)
    def action(name):
        return np.array([info.get(i,{}).get('moves',{}).get(name,{}).get('ok',False)
                         for i in range(len(rows))])
    allow = action('shield')
    def train(subset):
        return {k:select(a,m,allow if k=='shield' else valid,b==y,subset) for k,a in support.items()}
    all_rows = np.ones(len(rows),bool)
    if locked is None:
        unique,inverse = np.unique(ids,return_inverse=True)
        fold = np.random.default_rng(C['seed']).permutation(len(unique))[inverse]%5
        frozen = train(all_rows)
        rules = [train(fold!=f) for f in range(5)]
    else:
        frozen,rules,fold = locked,[locked],np.zeros(len(rows),int)
    answers = dict(pad=b,center=original,region_only=np.where(e>0,1,-1),
                   cls_only=np.where(g>0,1,-1),fusion=np.where((gap>0)&(b*(m+e)<0),-b,b))
    for k,a in support.items():
        act = np.logical_or.reduce([(fold==f)&mask(a,m,valid,r[k]) for f,r in enumerate(rules)])
        if k=='shield':
            selected = act
            answers['direct'] = np.where(act,-b,b)
            for key in ['shield','axis','add']:
                answers[key] = np.where(act&action(key),-b,b)
        else:
            answers[k] = np.where(act,-b,b)
    identical = selected&allow&action('axis')&action('add')
    effects = {}
    for name in ['shield','axis','add']:
        a = [info[i]['moves'][name] for i in np.flatnonzero(identical)]
        effects[name] = {k:float(np.mean([v[k] for v in a])) if a else None
                         for k in ['kl','tv','abs_mass_change','drift','chord']}
    interval = bootstrap(ids)
    def metric(p,base,k):
        changed = p!=base
        ties = gap==0
        if k in ('region_only','cls_only'):
            ties = (e if k=='region_only' else g)==0
        if k=='center':
            ties = np.array([r['tie'] for r in rows])
        q = count(y,base,p,changed,changed,ties)
        q.pop('triggered')
        q.pop('written')
        q.update(risk=q['hurt']/int((base==y).sum()),interval=interval((p==y).astype(int)-(base==y)),
            fp_fixed=int(((base!=y)&(p==y)&(y==-1)).sum()),fn_fixed=int(((base!=y)&(p==y)&(y==1)).sum()))
        return q
    matched = int(identical.sum())
    stats = {k:metric(a,b,k) for k,a in answers.items()}
    strong = max(stats[k]['net'] for k in ['region','cls','blend','fusion'])
    q = stats['shield']
    cost = (matched>=5 and effects['shield']['kl']<=.75*effects['axis']['kl'] and
            q['net']>=stats['axis']['net'])
    go = q['net']>=3 and q['risk']<=.01 and (q['net']>strong or cost)
    metrics = dict(primary=stats,matched=matched,effects=effects,candidates=len(info),rules=rules,
        selected=int(selected.sum()),parity=sum(v['parity'] for v in info.values()),
        frozen=frozen,passed=go,comparisons={k:metric(answers['shield'],p,'shield') for k,p in answers.items()})
    return metrics,info,answers,y,ids


def run(root,prior,out,phase):
    sig = stamp()
    require(phase in ['calibration','review'],'Phase')
    src,path = paths(root)
    model = load(src/'run.json')['signature']['model']
    head = Head(path/'model-00003-of-00003.safetensors',read_head(path,model))
    receipt = load(out/phase/'finished.json')
    for group in (GROUPS[:1] if phase=='calibration' else GROUPS[1:]):
        file = out/phase/group
        for key,sha in receipt['files'][group].items():
            require(digest(file/key)==sha,'Feature source')
        require(digest(prior/(group+'.json'))==load(out/'audit.json')['groups'][group]['sha'],'Rows')
        rows = load(prior/(group+'.json'))
        h = np.load(file/'h.npy')[:,2,0].astype(float)
        z = np.load(file/'z.npy')[:,0].astype(np.float32)
        e,g = read_scores(out,rows)
        lock = None
        if phase=='review':
            lock = load(out/'shield-lock.json')
            require(lock['fit']==digest(out/'fit.json') and lock['signature']==sig,'Frozen shield')
            lock = lock['plan']
        r,info,answers,y,ids = score(h,z,e,g,rows,head,lock)
        r.update(signature=sig)
        if phase=='calibration':
            save(out/'shield-lock.json',dict(plan=r['frozen'],signature=sig,fit=digest(out/'fit.json')))
        save(out/(group+'-shield.json'),r)
        save(out/(group+'-steps.json'),info)
        with (out/(group+'-answer.npz')).open('xb') as f:
            np.savez(f,**answers,truth=y,ids=ids)
        print(group,r['primary']['shield'],r['matched'],r['passed'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
