"""Supplement: estimate base-answer risk on all weak-margin cases, then require a real flip."""
from pathlib import Path
import sys
import numpy as np
from localview.policy import kernel_fit
from . import C,load,save,require,digest,stamp
from .policy import Pool

VARIANTS = ('difference','local','margin')


def design(pool,kind,swap=False):
    x,z = pool.feat['top'],pool.feat['random']
    if swap:
        x,z = z,x
    if kind=='margin':
        return x[:,:2]
    cols = [2,3,6,7,8]
    a = x[:,cols]
    if kind=='difference':
        a = a-z[:,cols]
    return np.column_stack((x[:,:2],a))


def possible(pool,swap=False):
    k = 'random' if swap else 'top'
    return pool.changes[k+'22']|pool.changes[k+'44']


def fit(pool,train,kind,ridge):
    taken = train&pool.active
    return kernel_fit(design(pool,kind)[taken],pool.reward[taken],'quadratic',ridge)


def choose(pool,train,kind):
    flips = train&possible(pool)
    cap = C['risk']*int((train&(pool.reward<0)).sum())
    best = (0,0)
    selected = None
    for ridge in C['ridge']:
        scores = np.full(len(pool.base),-1.)
        for f in np.unique(pool.fold[flips]):
            hold = pool.fold==f
            predict = fit(pool,train&~hold,kind,ridge)
            scores[flips&hold] = predict(design(pool,kind)[flips&hold])
        for tau in C['thresholds']:
            r = pool.reward[flips&(scores>tau)]
            rank = (int(r.sum()),-int((r<0).sum()))
            if -rank[1]<=cap and rank[0]>0 and rank>best:
                best = rank
                selected = dict(kind=kind,ridge=ridge,threshold=tau)
    return selected


def apply(pool,train,other,plan,swap=False):
    if not plan:
        return ~other.all
    pred = fit(pool,train,plan['kind'],plan['ridge'])
    return possible(other,swap)&(pred(design(other,plan['kind'],swap))>plan['threshold'])


def score(pool,other=None,plans=None):
    test = pool if other is None else other
    info,chosen,decisions = {},{},{}
    for k in VARIANTS:
        p,q = ~test.all,~test.all
        chosen[k] = []
        for f in (range(C['folds']) if other is None else [None]):
            train = pool.fold!=f if other is None else pool.all
            hold = ~train if other is None else other.all
            plan = choose(pool,train,k) if other is None else plans[k]
            chosen[k].append(plan)
            p[hold] = apply(pool,train,test,plan)[hold]
            if k=='difference':
                q[hold] = apply(pool,train,test,plan,True)[hold]
        decisions[k] = p
        if k=='difference':
            decisions['swapped'] = q
    for name,a in decisions.items():
        key = 'random' if name=='swapped' else 'top'
        small = int((a&test.changes[key+'22']).sum())
        info[name] = dict(test.metric(a),small=small,large=int(a.sum())-small)
    compare = {k:test.compare(decisions['difference'],v) for k,v in decisions.items() if k!='difference'}
    return dict(plans=chosen,metrics=info,comparisons=compare,available=test.metric(possible(test)))


def run(folder,mode):
    sig = stamp()
    cal = Pool(folder,'calibration')
    out = folder/'supplement-lock.json'
    if mode=='calibration':
        plans = {k:choose(cal,cal.all,k) for k in VARIANTS}
        result = dict(signature=sig,plans=plans,oof=score(cal),
                      prior=digest(folder/'lock.json'),measurement=digest(folder/'calibration/finished.json'))
        save(out,result)
        print(plans,result['oof']['metrics']['difference'])
    else:
        require(mode=='review','Mode')
        lock = load(out)
        require(lock['prior']==digest(folder/'lock.json') and
                lock['measurement']==digest(folder/'calibration/finished.json'),'Changed results')
        result = dict(signature=sig,locked=digest(out))
        for group in ('development','extension'):
            t = Pool(folder,group)
            require(not set(t.ids)&set(cal.ids),'Shared images')
            result[group] = score(cal,t,lock['plans'])
        save(folder/'supplement-review.json',result)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
