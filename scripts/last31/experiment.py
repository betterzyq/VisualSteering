"""Reproduce the old gate, then independently fit last-block directions by image fold."""
from dataclasses import replace
import numpy as np
from numpy.linalg import norm

from clk.data import require
from clk.evaluate import summary
from clk.fit import fit, folds, bases, mismatched, GROUPS
from clk.geometry import drift
from . import F
from .control import reachable, budget_step
from .metrics import evaluate


def mean_gradient(model,training_x):
    # The gradient is affine in the early state. Evaluate its mean without scoring train labels.
    x = (training_x.mean(0)-model.mx)/model.sx
    weights = (1+model.X[model.i]@x)*model.alpha
    return np.bincount(model.j,weights,minlength=len(model.Z))@model.Z/model.sh


def reproduce(d,raw):
    fold = np.zeros(len(d.y),int)
    score = np.full(len(d.y),np.nan)
    splits = []
    for k,(t,v) in enumerate(folds(d.ids),1):
        require(not (set(d.ids[t])&set(d.ids[v])) and not fold[v].any(),'Leakage')
        fold[v] = k
        splits.append((k,t,v))
        models,_ = fit(d.take(t),F['seed']+k)
        score[v] = models['product'].score(d.x[v],d.h[v])[0]
    require(np.all(fold>0) and np.isfinite(score).all(),'Fold coverage')
    gate = score < -F['tau']
    wrong = d.y!=d.pred
    counts = [int(gate.sum()),int((gate&wrong).sum()),int((gate&~wrong).sum())]
    require(counts==F['expected_gate'],'Old trigger counts')
    check = dict(counts=counts,old_npz=raw.is_file())
    if raw.is_file():
        with np.load(raw,allow_pickle=False) as f:
            stored = f['oof_product']
        check['max_abs_error'] = abs(stored-score).max()
        require(check['max_abs_error']<=F['gate_atol'] and np.array_equal(gate,stored < -F['tau']),
                'Old score discrepancy')
    return fold,splits,score,gate,check


def directions(d,H,signed,head,splits,gate):
    n = len(d.y)
    late = replace(d,h=H)
    match = np.zeros(n,bool)
    G,means,wrong = (np.zeros_like(H) for _ in range(3))
    results,space,reach = [],{},{}
    for k,t,v in splits:
        seed = F['seed']+k
        train,held = late.take(t),late.take(v)
        model = fit(train,seed)[0]['product']
        variants,audit = bases(train,seed)
        require(audit['testable'] and all(a['edit_rank']>=2 and a['orthogonality']<1e-8
                for a in audit['variants'].values()),'Invalid ranks')
        # Natural held-out gradients. Verify the affine score increment on a fixed direction.
        B,G[v] = model.score(held.x,held.h)
        u = variants['protected'][1][:,0]
        change = model.score(held.x,held.h+u)[0]-B
        err = abs(change-G[v]@u).max()
        require(err<1e-10,'Gradient error')
        for p in (1,-1):
            means[v[held.pred==p]] = mean_gradient(model,train.x[train.pred==p])
        i,j = mismatched(held.ids,held.q,held.pred,seed)
        require(np.all(held.ids[i]!=held.ids[j]) and np.all(held.q[i]==held.q[j]) and
                np.all(held.pred[i]==held.pred[j]),'Bad mismatch')
        match[v[i]] = True
        # This kernel's gradient depends only on x. Reindex natural gradients, keeping h fixed.
        wrong[v[i]] = G[v[j]]
        for idx in v:
            space[idx] = variants
            if gate[idx] and signed[idx]!=0:
                reach[idx] = reachable(H[idx],variants['protected'][1],head.axis,head.eps)
        results.append(dict(fold=k,train_images=len(set(train.ids)),held_images=len(set(held.ids)),
                  max_gradient_error=err,protected_rank=audit['protect_rank'],
                  effective_rank=audit['protect_effective_rank'],variants=audit['variants'],
                  match_pool=len(i),eligible_match_triggers=int(gate[v[i]].sum())))
        print('Fitted held-out directions',k,flush=True)
    return space,G,means,wrong,match,results,reach


def screen(d,H,signed,head,logits,raw):
    fold,splits,B,gate,check = reproduce(d,raw)
    print('Original OOF gate verified',flush=True)
    space,G,means,wrong,available,stats,reach = directions(d,H,signed,head,splits,gate)
    matched = available&gate
    mag = abs(signed)<F['margin_threshold']
    plans = dict(baseline=np.zeros_like(gate),main=gate,axis=gate,mean=gate,none=gate,random=gate,
                 linear=gate,margin=mag,mismatch=matched,flip=gate,flip_eligible=gate&(signed!=0))
    steps = {k:{} for k in plans}
    logs = {k:[{'status':'outside_gate'} for _ in d.y] for k in plans if not k.startswith('flip')}
    for i in np.flatnonzero(gate|mag):
        h = H[i]
        variants = space[i]
        original = variants['protected'][0]
        length = 0.
        for name,records in logs.items():
            if not plans[name][i]:
                continue
            if signed[i]==0:
                records[i] = dict(status='original_tie')
                continue
            P,U = variants.get(name,variants['protected'])
            grad = {'axis':-np.sign(head.axis@h)*head.axis,'mean':means[i],
                    'mismatch':wrong[i]}.get(name,G[i])
            out,r = budget_step(h,P,U,grad,length=length if name=='linear' else None)
            if name=='main':
                length = r.get('proposal',{}).get('step',0.)*norm(h)
            if name=='axis':
                r.update(continuous=reach[i])
                if 'proposal_gain' in r:
                    peak = (r['proposal_gain']-abs(head.axis@h))/np.sqrt(np.mean(h*h)+head.eps)
                    require(abs(peak-reach[i]['opposite_max'])<1e-8,'Continuous cap maximum')
            change = out-h
            r.update(actual=drift(h,out,P,U),kernel_gain=G[i]@change,
                     true_P_drift=norm(original.T@change)/norm(h))
            records[i] = r
            if r['status']=='written':
                steps[name][i] = change
            else:
                require(np.array_equal(out,h),'Reject must be identity')
    report = evaluate(d,fold,H,signed,logits,head,plans,steps,gate,matched,logs)
    report.update(gate=check,fold_checks=stats,matched=dict(available=int(available.sum()),
                  matched=int(matched.sum()),excluded_same_question_prediction_singletons={
                  c:int((d.group(c)&gate&~available).sum()) for c in GROUPS}),
                  continuous={},gate_intersection={})
    for name,mask in [('all',np.ones_like(gate)),('errors',d.y!=d.pred),('correct',d.y==d.pred)]:
        ids = [i for i in reach if mask[i]]
        report['continuous'][name] = dict(n=len(ids),crosses=sum(reach[i]['crosses'] for i in ids),
            opposite_max=summary([reach[i]['opposite_max'] for i in ids]),
            fp16_crosses=sum(logs['axis'][i]['margin_after']*signed[i]<0 for i in ids),
            fp16_ties=sum(logs['axis'][i]['margin_after']==0 for i in ids))
        report['gate_intersection'][name] = dict(product=int((gate&mask).sum()),margin=int((mag&mask).sum()),
                                                  shared=int((mag&gate&mask).sum()))
    details = [dict(row=i,fold=fold[i],oof=B[i],base=d.pred[i],label=d.y[i],
                    matched=bool(matched[i]),methods={k:r[i] for k,r in logs.items()}) for i in range(len(d.y))]
    return report,details
