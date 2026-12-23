"""Estimate unsupported, caption-only and instance support for one word-start token."""
from pathlib import Path
import sys
import math
import numpy as np
from evidence.probe import class_index
from tokenbench import ROWS,SCORES
from tokenbench.steer import LEX
from tokencausal import POOL,FIT
from tokenbeam import load,save,digest,require,stamp
from tokenbeam.policy import Policy
from tokenbeam.run import CONTEXT


def lexical(prior):
    require(digest(prior/'lex.json')==LEX and digest(prior/'context.json')==CONTEXT,'Token maps')
    vocab = {int(t):v['idx'] for t,v in load(prior/'lex.json').items()}
    context = {int(p):{int(t):k for t,k in a.items()} for p,a in load(prior/'context.json').items()}
    return vocab,context


def events(ids,vocab,context):
    seen = set()
    for pos,t in enumerate(ids):
        c = vocab.get(t,context.get(ids[pos-1] if pos else -1,{}).get(t))
        if c is not None:
            yield t,c,pos,c in seen
            seen.add(c)


def features(e,pos,repeated):
    # The two score tails saturate separately. Position uses only the current prefix.
    return [1.,min(6.,max(-6.,float(e))),min(5.,abs(float(e))),pos/32.-1.,float(repeated)]


def estimate(samples):
    from scipy.optimize import minimize
    from scipy.special import log_softmax
    tokens = sorted({t for t,*_ in samples})
    tid = {t:i+85 for i,t in enumerate(tokens)}
    x = np.zeros((len(samples),85+len(tokens)))
    y = np.eye(3)[[v[-1] for v in samples]]
    for i,(t,c,e,pos,seen,_) in enumerate(samples):
        x[i,:5] = features(e,pos,seen)
        x[i,5+c] = 1.
        x[i,tid[t]] = .5
    reg = np.ones((x.shape[1],1))
    reg[0] = .01

    def objective(flat):
        w = flat.reshape(-1,3)
        logp = log_softmax(x@w,axis=1)
        loss = -(y*logp).sum()+.5*(reg*w*w).sum()
        grad = x.T@(np.exp(logp)-y)+reg*w
        return loss,grad.ravel()
    fit = minimize(objective,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=500,ftol=1.e-11))
    require(fit.success,'Risk fit')
    w = fit.x.reshape(-1,3)
    return dict(common=w[:5].tolist(),category=w[5:85].tolist(),
                token={str(t):(.5*w[j]).tolist() for t,j in tid.items()},
                counts=y.sum(0).astype(int).tolist())


def fit(stage,e,old,prior,out):
    sig = stamp()
    require(digest(old/'rows.json')==ROWS and digest(old/'scores.npy')==SCORES and
            digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==load(stage/'pool.json')['inputs']['labels.json']
            and digest(e/'fit.json')==FIT and digest(e/'study.json')==load(e/'vision.json')['study'],'Fit archives')
    study = load(e/'study.json')
    indices = class_index(study)
    labels = {indices[int(k)]:name for k,name in study['categories'].items()}
    vocab,context = lexical(prior)
    truth = load(stage/'labels.json')
    samples = []
    count = 0
    for row,ev in zip(load(old/'rows.json'),np.load(old/'scores.npy')):
        if row['split']!='fit':
            continue
        count+=1
        ref = truth[str(row['id'])]
        for t,c,pos,seen in events(row['ids'][:64],vocab,context):
            y = 2 if labels[c] in ref['instances'] else int(labels[c] in ref['union'])
            samples.append((t,c,ev[c],pos,seen,y))
    require(count==631,'Fit images only')
    model = estimate(samples)
    save(out/'risk.json',dict(model=model,signature=sig,labels=labels,fit=count))
    print(model['counts'],digest(out/'risk.json'))


class Predictor:
    def __init__(self,model):
        self.common = np.array(model['common'])
        self.cat = np.array(model['category'])
        self.token = {int(t):np.array(a) for t,a in model['token'].items()}

    def odds(self,t,c,e,pos,repeated):
        a,b,d = features(e,pos,repeated)@self.common+self.cat[c]+self.token.get(t,0.)
        return float(a-np.logaddexp(b-math.log(2.),d))


def penalty(r):
    # Negative log supported mass, with unsupported odds inflated by three.
    return min(4.,math.log1p(3.*math.exp(min(r,10.)))) if r>-math.log(3.) else 0.


class RiskPolicy(Policy):
    def __init__(self,model,proc,folder,work,name,sig,*,risk_file=None):
        super().__init__(model,proc,folder,work,name,sig)
        f = risk_file if risk_file is not None else work.parent/'risk.json'
        self.predict = Predictor(load(f)['model'])
        sig['risk'] = digest(f)

    def propose(self,top,scores,seen,article,vocab,ev,pos):
        if top[0] not in self.allow:
            return None
        cost = {}
        for rank,t in enumerate(top):
            c = vocab.get(t)
            if c is not None and ev[c]<3 and t in self.allow and scores[0]-scores[rank]<=5:
                cost[t] = penalty(self.predict.odds(t,c,ev[c],pos,c in seen))
        weak = any(cost.get(t) for t in top[:3])
        if not weak and not (article and top[0] not in vocab):
            return None
        ids,weights = [],[]
        for t,s in zip(top,scores):
            gap = scores[0]-s
            if t not in self.allow or gap>5:
                continue
            c = vocab.get(t)
            ids.append(t)
            boost = c is not None and ev[c]>=3 and c not in seen and gap<=1.5
            weights.append(1.5 if boost else -cost.get(t,0.) if weak else 0.)
        if len(ids)>=2 and max(weights)!=min(weights):
            return ids,weights


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
