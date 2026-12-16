"""Aggregate finite actions and evaluate selective policies on frozen receipts."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from last31.cache import binary
from last31.metrics import bootstrap, count
from . import CFG, digest, require, load, save, stamp
from .measure import choose, passes, ENDPOINTS
from .policy import features, nested, partition


def arr(rows,key):
    return np.array([r[key] for r in rows])


def truth(rows):
    return np.where(arr(rows,'truth')=='yes',1,-1)


def endpoints(rows,trials,key):
    items = [t['actions'][key] for t in trials]
    base = binary(arr(rows,'token'))
    ok = np.array([passes(t['base'],a) for t,a in zip(trials,items)],bool)
    require(all(a.get('safe',bool(b))==b for a,b in zip(items,ok)), 'Guard mismatch')
    actual = binary(arr(items,'token'))
    return items,ok,actual,np.where(ok,actual,base)


def action(rows,trials,key):
    items,ok,raw,final = endpoints(rows,trials,key)
    base = binary(arr(rows,'token'))
    y = truth(rows)
    delta = base*(arr(rows,'margin')-arr(items,'margin'))
    answer = dict(n=len(rows),eligible=int(ok.sum()),raw_changes=int((base!=raw).sum()),
                  raw_fixed=int(((base!=y)&(raw==y)).sum()),raw_hurt=int(((base==y)&(raw!=y)).sum()),
                  ties=int(arr(items,'tie').sum()),nonbinary=int((raw==0).sum()),
                  rounding=sum(a['status']!='ok' for a in items),
                  kl_blocks=int((arr(items,'kl')>CFG['max_kl']).sum()),
                  mass_blocks=int((arr(items,'abs_mass_change')>CFG['max_mass']).sum()),
                  opposite_median=float(np.median(delta)),opposite_count=int((delta>0).sum()),
                  opposite_yes=float(np.median(delta[base==1])),opposite_no=float(np.median(delta[base==-1])),
                  max_drift=float(arr(items,'drift').max()),
                  moves=Counter(arr(rows,'cohort')[final!=base].tolist()),
                  max_mass=float(arr(items,'abs_mass_change').max()))
    for metric in ('tv','kl','cosine','chord','abs_mass_change'):
        if metric in items[0]:
            a = arr(items,metric)
            answer[metric] = dict(median=float(np.median(a)),min=float(a.min()),max=float(a.max()))
    return answer


def screen(rows,trials,old,chosen):
    require(choose(rows,trials)==chosen and all(a['base']==b['base'] and
             a['stats']['rank']==b['features']['rank']==2 for a,b in zip(trials,old)), 'Prior mismatch')
    report = {'old4_'+k:action(rows,old,k) for k in ENDPOINTS}
    for k in trials[0]['actions']:
        if k!='swap':
            report[k] = action(rows,trials,k)
    if chosen:
        idx = [i for i,t in enumerate(trials) if 'swap' in t['actions']]
        subset = [rows[i] for i in idx]
        paired = [trials[i] for i in idx]
        report['matched'] = action(subset,paired,chosen)
        report['swap'] = action(subset,paired,'swap')
        report['swap_diff'] = int((endpoints(subset,paired,chosen)[-1]!=
                                   endpoints(subset,paired,'swap')[-1]).sum())
    return report


def evaluate(rows,trials):
    ids,text = arr(rows,'sha'),arr(rows,'text')
    y,base = truth(rows),binary(arr(rows,'token'))
    ties = arr([t['base'] for t in trials],'tie')
    fold = partition(ids)
    interval = bootstrap(ids)
    X = features(base,arr(rows,'margin'),trials)
    methods,predictions,details = {},{},{}
    mask = np.ones(len(y),bool)
    def record(name,proposed,ok,gate,thresholds=None,subset=mask):
        triggers = gate & ~ties
        write = triggers & ok
        p = np.where(write,proposed,base)
        m = count(*(v[subset] for v in (y,base,p,triggers,write,ties)))
        m['moves'] = Counter(arr(rows,'cohort')[subset&(p!=base)].tolist())
        m['risk'] = m['hurt']/int(((base==y)&subset).sum())
        m['thresholds'] = thresholds
        delta = (p==y).astype(int)-(base==y).astype(int)
        m['fold_net'] = [int(delta[(fold==j)&subset].sum()) for j in range(CFG['folds'])]
        m['interval'] = (interval if subset.all() else bootstrap(ids[subset]))(delta[subset])
        methods[name] = m
        predictions[name] = p
    record('baseline',base,mask,~mask)
    safe = {}
    for name in ('visual','shared','random'):
        details[name] = action(rows,trials,name)
        _,ok,raw,p = endpoints(rows,trials,name)
        safe[name] = p
        record(name+'_all',p,ok,mask)
    for name in ('main','margin','linear','direct','shared','random'):
        which = name if name in ('random','shared') else 'visual'
        _,ok,_,p = endpoints(rows,trials,which)
        if name=='direct':
            ok,p = ~ties,np.where(ties,base,-base)
        gate,scores,thresholds,matched,wrong = nested(X[:,:2] if name=='margin' else X,
                                              y,base,p,fold,ids,text,linear=name=='linear')
        record(name,p,ok,gate,thresholds)
        if name=='main':
            record('zero',p,ok,scores>0)
            record('matched',p,ok,gate,thresholds,matched)
            record('swap',p,ok,wrong,thresholds,matched)
            swapmask = matched.copy()
    comparison = {}
    for name in ('margin','linear','direct','shared','random','swap','random_all','shared_all'):
        sub = swapmask if name=='swap' else mask
        primary = 'visual_all' if name.endswith('_all') else 'main'
        p,q = predictions[primary],predictions[name]
        effect = (p==y).astype(int)-(q==y).astype(int)
        comparison[primary+'_minus_'+name] = dict(n=int(sub.sum()),different=int(((p!=q)&sub).sum()),
            **(interval if sub.all() else bootstrap(ids[sub]))(effect[sub]))
    main = methods['main']
    stop = main['net']<=0 or main['risk']>CFG['risk']
    return dict(actions=details,methods=methods,comparison=comparison,stop=stop,
                fold_images=[len(set(ids[fold==i])) for i in range(CFG['folds'])])


def report(folder,dest,failure=None):
    audit = load(folder/'audit.json')
    require(all(audit[k]==digest(folder/(k+'.json')) for k in ('split','prior')), 'Input hashes')
    rows = load(folder/'split.json')
    result = dict(audit=audit,analysis=stamp(),receipts={})
    seconds = 0.
    for phase in ('A','B'):
        root = folder/phase
        receipt = load(root/'finished.json')
        require(receipt['trials']==digest(root/'trials.json'),'Trials checksum')
        trials = load(root/'trials.json')
        sample = rows[phase]
        require(len(sample)==len(trials) and
                all(t['index']==r['index'] and t['base']['token']==r['token'] and
                    t['base']['margin']==r['margin'] for t,r in zip(trials,sample)), 'Row alignment')
        result['receipts'][phase] = receipt
        seconds += receipt['seconds']
        calls = Counter(receipt['used'])
        if phase=='A':
            result['A'] = screen(sample,trials,load(folder/'prior.json'),receipt['chosen'])
            if not receipt['chosen']:
                break
        else:
            result['B'] = evaluate(sample,trials)
    if failure:
        failed = load(failure/'A/failure.json')
        require(digest(failure/'A/mean.npy')==digest(folder/'A/mean.npy'),'Mean differs')
        result['recovery'] = dict(failed=failed,identical_mean=True)
        seconds += failed['seconds']
        calls.update(failed['used'])
    result['total'] = dict(seconds=seconds,calls=calls)
    save(dest,result)


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
