"""Image-blocked nested calibration. The outer test labels never enter its policy."""
import numpy as np
from clk.fit import mismatched
from . import CFG, require


def partition(images):
    unique,ix = np.unique(images,return_inverse=True)
    return np.random.default_rng(CFG['seed']).permutation(len(unique))[ix]%CFG['folds']


def features(base,margin,trials):
    evidence = np.array([[t['ev'][k] for k in ('uplift','level','peak','scale','mass','contrast')]
                         for t in trials])
    return np.column_stack((base,abs(margin),evidence,evidence*base[:,None]))


def fit(x,reward,linear=False):
    mu,sd = x.mean(0),x.std(0)
    def transform(z):
        return np.clip((z-mu)/np.where(sd>1e-10,sd,1.),-3,3)
    train = transform(x)
    def kernel(z):
        gram = z@train.T
        if linear:
            return gram
        return (1+gram)**2 / (1+(z*z).sum(1))[:,None] / (1+(train*train).sum(1))
    K = kernel(train)
    K.flat[::len(train)+1] += CFG['ridge']
    u,v = np.linalg.solve(K,np.column_stack((reward,np.ones(len(train))))).T
    b = u.sum()/v.sum()
    return lambda z: b+kernel(transform(z))@(u-b*v)


def select(scores,reward,correct):
    best = []
    for t in CFG['thresholds']:
        acts = reward[scores>t]
        hurt = int((acts<0).sum())
        net = int((acts>0).sum())-hurt
        if net>0 and hurt<=CFG['risk']*correct.sum():
            best.append((net,-hurt,t))
    return max(best)[2] if best else None


def nested(X,y,base,proposed,fold,ids,text,linear=False):
    reward = np.where(proposed==base,0,np.where(proposed==y,1,-CFG['harm_cost']))
    correct = y==base
    scores = np.zeros(len(y))
    gate = np.zeros(len(y),bool)
    wrong = gate.copy()
    matched = gate.copy()
    thresholds = []
    for k in range(CFG['folds']):
        val = fold==k
        train = ~val
        inner = np.full(len(y),np.nan)
        for j in range(CFG['folds']):
            if j==k:
                continue
            hold = fold==j
            idx = train&~hold
            inner[hold] = fit(X[idx],reward[idx],linear)(X[hold])
        require(np.isfinite(inner[train]).all(),'Incomplete inner scores')
        t = select(inner[train],reward[train],correct[train])
        thresholds.append(t)
        predict = fit(X[train],reward[train],linear)
        scores[val] = predict(X[val])
        pool = np.flatnonzero(val)
        l,r = mismatched(ids[val],text[val],base[val],CFG['seed']+k)
        l,r = pool[l],pool[r]
        matched[l] = True
        if t is not None:
            gate[val] = scores[val]>t
            donor = X[l].copy()
            donor[:,2:] = X[r,2:]
            wrong[l] = predict(donor)>t
    return gate,scores,thresholds,matched,wrong
