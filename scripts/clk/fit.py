"""Training-only pair construction and compact dual models. No model forward."""
from dataclasses import dataclass, fields
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/cross-layer-kernel.json'
C = json.loads(CONFIG.read_text())
GROUPS = {'TP': (1,1), 'TN': (-1,-1), 'FP': (-1,1), 'FN': (1,-1)}


@dataclass
class Training:
    ids: np.ndarray
    q: np.ndarray
    y: np.ndarray
    pred: np.ndarray
    x: np.ndarray
    h: np.ndarray

    def take(self, idx):
        return Training(*(getattr(self,f.name)[idx] for f in fields(self)))

    def group(self, name):
        y,p = GROUPS[name]
        return (self.y==y)&(self.pred==p)


def folds(ids):
    images = np.random.default_rng(C['seed']).permutation(np.unique(ids))
    for held in np.array_split(images,C['folds']):
        v = np.isin(ids,held)
        yield np.flatnonzero(~v),np.flatnonzero(v)


def mismatched(ids,q,pred,seed):
    """No ground truth argument. Singletons have no same-answer counterfactual."""
    rng = np.random.default_rng(seed)
    left,right = [],[]
    for text in np.unique(q):
        for p in (1,-1):
            idx = rng.permutation(np.flatnonzero((q==text)&(pred==p)))
            if len(idx)<2:
                continue
            if len(set(ids[idx]))!=len(idx):
                raise ValueError("Duplicate image for question")
            left.extend(idx)
            right.extend(np.roll(idx,1))
    return np.array(left,int),np.array(right,int)


@dataclass
class Pairs:
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray
    target: np.ndarray
    audit: dict


def build_pairs(d,seed,*,natural=False):
    rng = np.random.default_rng(seed)
    n = len(d.ids)
    weight = np.zeros(n)
    for name in GROUPS:
        mask = d.group(name)
        if not mask.any():
            raise ValueError(f'Empty natural group {name}')
        weight[mask] = .25/mask.sum()
    if not np.all(weight>0):
        raise ValueError("Nonbinary labels")
    cells,stats = [],[]
    for text in ([] if natural else np.unique(d.q)):
        idx = np.flatnonzero(d.q==text)
        blocks = []
        for y,p in GROUPS.values():
            left = idx[d.y[idx]==y]
            right = idx[d.pred[idx]==p]
            i,j = np.repeat(left,len(right)),np.tile(right,len(left))
            keep = d.ids[i]!=d.ids[j]
            blocks.append(np.column_stack((i[keep],j[keep])))
        if any(len(a)==0 for a in blocks):
            continue
        table = {}
        for name,block in zip(GROUPS,blocks):
            pair = rng.permutation(block)[:C['cross_cap_per_cell']]
            cells.append(pair)
            table[name] = dict(available=len(block),used=len(pair),
                               x_images=len(np.unique(d.ids[pair[:,0]])),
                               h_images=len(np.unique(d.ids[pair[:,1]])),
                               union_images=len(np.unique(d.ids[pair])))
        stats.append(table)
    if not natural and not cells:
        raise ValueError("No complete cross-image questions")
    i = j = np.arange(n)
    if cells:
        cross = C['cross_mass']
        rows = np.vstack(cells)
        i,j = np.r_[i,rows[:,0]],np.r_[j,rows[:,1]]
        weight = np.r_[(1-cross)*weight,
                       np.concatenate([np.full(len(a),cross/len(cells)/len(a)) for a in cells])]
    audit = dict(questions=len(set(d.q)),covered=len(stats),cells_by_question=stats,
                 uncovered_images=len(set(d.ids)-set(d.ids[np.r_[i[n:],j[n:]]])),
                 natural_rows=n,cross_rows=len(i)-n,
                 natural_counts={k:int(d.group(k).sum()) for k in GROUPS})
    return Pairs(i,j,len(i)*weight,d.y[i]*d.pred[j],audit)


def standardize(a):
    mu = a.mean(axis=0)
    scale = np.sqrt(((a-mu)**2).sum(axis=1).mean())
    if not scale>0:
        raise ValueError("Invalid RMS")
    return (a-mu)/scale,mu,scale


def kernel(name,A,D):
    if name in ('product','natural'):
        return (1+A)*(1+D)
    if name=='late':
        return 1+D
    if name=='additive':
        return 1+A+D
    if name=='quadratic':
        return (1+A+D)**2
    raise KeyError(name)


@dataclass
class Boundary:
    name: str
    X: np.ndarray
    Z: np.ndarray
    mx: np.ndarray
    sx: float
    mh: np.ndarray
    sh: float
    i: np.ndarray
    j: np.ndarray
    alpha: np.ndarray

    def score(self,x,h):
        """Batch of natural activations only. Return raw scores and dB/dh for product."""
        A = (((x-self.mx)/self.sx)@self.X.T)[:,self.i]
        D = (((h-self.mh)/self.sh)@self.Z.T)[:,self.j]
        B = kernel(self.name,A,D)@self.alpha
        g = None
        if self.name in ('product','natural'):
            # Sum coefficients for repeated late-layer rows before multiplying Z.
            coeff = np.zeros((len(h),len(self.Z)))
            np.add.at(coeff.T,self.j,((1+A)*self.alpha).T)
            g = (coeff@self.Z)/self.sh
        return B,g


def fit(d,seed):
    X,mx,sx = standardize(d.x)
    Z,mh,sh = standardize(d.h)
    A,D = X@X.T,Z@Z.T
    cross = build_pairs(d,seed)
    natural = build_pairs(d,seed,natural=True)
    models,regs = {},{}
    for name in C['kernels']:
        a = natural if name=='natural' else cross
        K = kernel(name,A[np.ix_(a.i,a.i)],D[np.ix_(a.j,a.j)])
        reg = float(K.diagonal().mean())
        K[np.diag_indices(len(K))] += reg/a.w
        alpha = np.linalg.solve(K,a.target)
        models[name] = Boundary(name,X,Z,mx,sx,mh,sh,a.i,a.j,alpha)
        regs[name] = reg
    return models,dict(cross.audit,regularization=regs,sx=sx,sh=sh)


def span(rows,width,cap):
    if not len(rows):
        return np.empty((width,0)),0
    norm = np.linalg.norm(rows,axis=1)
    ok = norm>1e-12
    if not ok.any():
        return np.empty((width,0)),0
    _,s,vt = np.linalg.svd(np.asarray(rows)[ok]/norm[ok,None],full_matrices=False)
    rank = int((s>s[0]*C['rank_rtol']).sum())
    return vt[:min(rank,cap)].T,rank


def build_edit(raw,P):
    U,rank = span(raw-(raw@P)@P.T,len(P),C['edit_rank'])
    U = np.linalg.qr(U-P@(P.T@U))[0]
    return U,rank


def bases(d,seed):
    protect,edit,counts = [],[],[]
    for text in np.unique(d.q):
        masks = {k:(d.q==text)&d.group(k) for k in GROUPS}
        counts.append({k:int(m.sum()) for k,m in masks.items()})
        for pos,neg,out in [('TP','FP',protect),('FN','TN',protect),('TP','TN',edit)]:
            if masks[pos].any() and masks[neg].any():
                out.append(d.h[masks[pos]].mean(0)-d.h[masks[neg]].mean(0))
    width = d.h.shape[1]
    P,rank = span(protect,width,C['protection_rank'])
    random = np.linalg.qr(np.random.default_rng(seed).normal(size=P.shape))[0]
    raw = np.array(edit).reshape(-1,width)
    report = dict(counts_by_question=counts,protect_rows=len(protect),edit_rows=len(edit),
                  protect_effective_rank=rank,protect_rank=P.shape[1],variants={})
    result = {}
    for name,p in [('protected',P),('none',P[:,:0]),('random',random)]:
        u,r = build_edit(raw,p)
        result[name] = p,u
        report['variants'][name] = dict(edit_effective_rank=r,edit_rank=u.shape[1],
                                       orthogonality=np.linalg.norm(p.T@u))
    report['testable'] = bool(P.shape[1] and result['protected'][1].shape[1]>=2)
    return result,report


def stability(d,seed):
    ids = np.random.default_rng(seed).permutation(np.unique(d.ids))
    sides = [bases(d.take(np.isin(d.ids,subset)),seed)[0]['protected']
             for subset in np.array_split(ids,2)]
    out = {}
    for key,a,b in zip(('P','U'),*sides):
        s = np.linalg.svd(a.T@b,compute_uv=False)
        ranks = [a.shape[1],b.shape[1]]
        out[key] = dict(ranks=ranks,cosines=s.tolist(),
                        overlap=float(s@s/max(ranks)) if min(ranks) else None)
    return out
