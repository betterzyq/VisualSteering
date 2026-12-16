"""Held-out error discrimination and offline geometry, never edited answer metrics."""
from collections import Counter
import numpy as np
from numpy.linalg import norm

from .fit import C, GROUPS, fit, bases, mismatched, stability
from .geometry import replay


def summary(values):
    x = np.asarray(values,float)
    if not x.size:
        return {'n':0}
    return dict(n=x.size,mean=x.mean(),min=x.min(),q05=np.quantile(x,.05),
                median=np.median(x),q95=np.quantile(x,.95),max=x.max())


def train(d,seed):
    models,stats = fit(d,seed)
    subspaces,base_stats = bases(d,seed)
    correct = d.y==d.pred
    prior = {q:(correct[d.q==q].sum()+1)/((d.q==q).sum()+2) for q in np.unique(d.q)}
    prior[None] = (correct.sum()+1)/(len(d.y)+2)
    model = dict(models=models,bases=subspaces,prior=prior,training_images=set(d.ids))
    audit = dict(fit=stats,bases=base_stats,half_refit=stability(d,seed))
    return model,audit


def measure(model,d,signed,seed):
    if model['training_images']&set(d.ids):
        raise ValueError('Training image in validation')
    prior = model['prior']
    scores = dict(margin=abs(signed),question=np.array([prior.get(q,prior[None]) for q in d.q]))
    for name,boundary in model['models'].items():
        scores[name],grad = boundary.score(d.x,d.h)
        if name=='product':
            g = grad
    i,j = mismatched(d.ids,d.q,d.pred,seed)
    wrong = np.full(len(d.q),np.nan)
    wrong[i] = model['models']['product'].score(d.x[j],d.h[i])[0]
    return scores,g,wrong


def cutoffs(d,scores):
    result = {}
    for k,v in scores.items():
        q = np.quantile(v[d.y==d.pred],C['correct_quantile'])
        result[k] = min(0.,q) if k in C['kernels'] else q
    return result


def metrics(d,values,cut):
    # Ascending compatibility = descending risk. Use score blocks for tied AP.
    result = {}
    for name,p in [('yes',1),('no',-1)]:
        mask = d.pred==p
        v = values[mask]
        error = d.y[mask]!=p
        bad,good = v[error],v[~error]
        hits,fp = int((bad<cut).sum()),int((good<cut).sum())
        a = dict(errors=len(bad),correct=len(good),hits=hits,false_triggers=fp,
                 tpr=hits/len(bad) if len(bad) else None,fpr=fp/len(good) if len(good) else None,
                 auroc=None,auprc=None)
        if len(bad) and len(good):
            diff = bad[:,None]-good[None,:]
            a['auroc'] = (diff<0).mean()+.5*(diff==0).mean()
            _,block = np.unique(v,return_inverse=True)
            pos = np.bincount(block[error],minlength=block.max()+1)
            precision = pos.cumsum()/np.bincount(block).cumsum()
            a['auprc'] = (pos@precision)/len(bad)
        result[name] = a
    macro = {}
    for key in ['auroc','auprc','tpr','fpr']:
        terms = [result[k][key] for k in ['yes','no']]
        macro[key] = None if None in terms else float(np.mean(terms))
    return dict(result,macro=macro)


def cosine(a,b):
    z = norm(a)*norm(b)
    return np.clip(a@b/z,-1,1) if z>1e-20 else None


def pair_cosines(g):
    v = g[norm(g,axis=1)>1e-12]
    u = v/norm(v,axis=1,keepdims=True)
    a = (u@u.T)[np.triu_indices(len(v),1)]
    return dict(cosine=summary(a),absolute=summary(abs(a)),
                fraction_abs_ge_099=float((abs(a)>=.99).mean()) if a.size else None)


def geometric_summary(rows):
    status = Counter(r['status'] for r in rows)
    triggered = len(rows)-status['no_trigger']
    real = [r['exact'] for r in rows if 'exact' in r]
    fp = [r['fp16'] for r in rows if 'fp16' in r]
    written = [r['fp16'] for r in rows if r['status']=='writable']
    def describe(entries):
        return {k:summary([v[k] for v in entries]) for k in (entries[0] if entries else [])}
    return dict(n=len(rows),status=status,triggered=triggered,exact_proposals=len(real),
                sphere_reachable=len(real)+status['over_budget'],
                sphere_rate=(len(real)+status['over_budget'])/triggered if triggered else None,
                writable=len(written),writable_rate=len(written)/triggered if triggered else None,
                exact=describe(real),fp16=describe(fp),written=describe(written),
                fp16_violations=Counter(k for r in rows for k in r.get('violations',[])),
                roundtrip=summary([r['roundtrip'] for r in rows]),
                energy=summary([r['energy'] for r in rows]),
                trigger_energy=summary([r['energy'] for r in rows if r['status']!='no_trigger']),
                retained_after_P=summary([r['retained'] for r in rows]),
                projected_vs_none=summary([r['projected_cos'] for r in rows if r.get('projected_cos') is not None]),
                write_vs_none=summary([r['write_cos'] for r in rows if r.get('write_cos') is not None]),
                changes_vs_none=Counter(r['change'] for r in rows))


def geometry(d,score,g,tau,parts):
    logs = {k:[None]*len(score) for k in ('protected','none','random')}
    for indices,subspaces in parts:
        for i in indices:
            h = d.h[i]
            energy = max(1e-30,g[i]@g[i])
            deltas,proj = {},{}
            for k,(P,U) in subspaces.items():
                out,r = replay(h,g[i],score[i],tau,P,U,protect=k!='none')
                proj[k] = U@(U.T@g[i])
                deltas[k] = out-h
                r.update(energy=norm(proj[k])**2/energy,retained=1-norm(P.T@g[i])**2/energy)
                logs[k][i] = r
            for k in subspaces:
                r = logs[k][i]
                changed = norm(deltas[k]-deltas['none'])>1e-12
                r.update(write_cos=cosine(deltas[k],deltas['none']),
                         projected_cos=cosine(proj[k],proj['none']),
                         change='different' if changed else 'same')
    groups = {k:np.flatnonzero(d.group(k)) for k in GROUPS}
    groups['all'] = np.arange(len(score))
    report = {}
    for k,rows in logs.items():
        report[k] = {name:geometric_summary([rows[i] for i in ids]) for name,ids in groups.items()}
        report[k]['writable_errors'] = sum(report[k][c]['writable'] for c in ['FP','FN'])
        report[k]['writable_correct'] = sum(report[k][c]['writable'] for c in ['TP','TN'])
    return report


def diagnostic(d,scores,g,wrong,cuts,parts):
    if not all(np.isfinite(v).all() for v in [*scores.values(),g]):
        raise ValueError('Invalid score')
    m = np.isfinite(wrong)
    sub = d.take(m)
    B,cut = scores['product'],cuts['product']
    mm = dict(available=int(m.sum()),excluded={k:int((~m&d.group(k)).sum()) for k in GROUPS},
              original=metrics(sub,B[m],cut),mismatch=metrics(sub,wrong[m],cut))
    geom = geometry(d,B,g,-cut,parts)
    groups = {k:d.group(k) for k in GROUPS}
    groups.update(yes=d.pred==1,no=d.pred==-1)
    return dict(metrics={k:metrics(d,v,cuts[k]) for k,v in scores.items()},
                raw_scores={k:{c:summary(v[d.group(c)]) for c in GROUPS} for k,v in scores.items()},
                mismatch=mm,geometry=geom,gradient={k:pair_cosines(g[idx]) for k,idx in groups.items()},
                max_possible_accuracy_gain=geom['protected']['writable_errors']/len(B))


def decision(dev,verified):
    a = dev['geometry']['protected']
    auc = {k:v['macro']['auroc'] for k,v in dev['metrics'].items()}
    mm = dev['mismatch']
    base,wrong = [mm[k]['macro']['auroc'] for k in ('original','mismatch')]
    complete = (verified and None not in (base,wrong) and
                all(auc.get(k) is not None for k in C['kernels']+['margin','question']))
    criteria = dict(verified=bool(complete),enough_errors=a['writable_errors']>=C['min_writable_errors'],
                    more_errors=a['writable_errors']>a['writable_correct'],
                    beats_late=auc['product']>auc['late'],beats_margin=auc['product']>auc['margin'],
                    mismatch_drop=base is not None and wrong is not None and base>wrong)
    return dict(criteria=criteria,recommend_forward=all(criteria.values()))
