"""Paired full-vocabulary endpoints and fixed-prediction image bootstrap."""
from collections import Counter
import numpy as np
from numpy.linalg import norm

from clk.evaluate import summary
from clk.fit import GROUPS
from . import F,YES,NO
from .cache import binary,readout


def safe(a,b):
    return float(a/b) if b else None


def count(y,base,p,trigger,written,tied):
    old,new = base==y,p==y
    fixed = int((new&~old).sum())
    hurt = int((old&~new).sum())
    tp,called,positive = int(((p==1)&new).sum()),int((p==1).sum()),int((y==1).sum())
    return dict(n=len(y),triggered=int(trigger.sum()),written=int(written.sum()),
                changed=int((p!=base).sum()),fixed=fixed,hurt=hurt,net=fixed-hurt,
                correct=int(new.sum()),accuracy=safe(new.sum(),len(y)),yes_precision=safe(tp,called),
                yes_recall=safe(tp,positive),f1=safe(2*tp,called+positive),yes_rate=safe(called,len(y)),
                ties=int(tied.sum()),nonbinary=int((p==0).sum()))


def grouped(d,fold,p,t,w,ties,subset):
    groups = dict(all=np.ones(len(p),bool),yes=d.pred==1,no=d.pred==-1)
    groups.update({k:d.group(k) for k in GROUPS})
    groups.update({f'fold_{j}':fold==j for j in range(1,F['folds']+1)})
    scores = {}
    for k,mask in groups.items():
        m = mask&subset
        scores[k] = count(d.y[m],d.pred[m],p[m],t[m],w[m],ties[m])
    return scores


def bootstrap(ids):
    images,index = np.unique(ids,return_inverse=True)
    draws = np.random.default_rng(F['seed']).integers(0,len(images),(F['bootstrap'],len(images)))
    def interval(delta):
        per_image = np.bincount(index,weights=delta,minlength=len(images))
        samples = per_image[draws].sum(1)
        return dict(net=int(delta.sum()),ci95=np.quantile(samples,F['ci']).tolist())
    return interval


def disturbance(before,after,yes=YES,no=NO):
    def distribution(logits):
        x = logits.astype(float)
        x -= x.max()
        v = np.exp(x)
        total = v.sum()
        v[[yes,no]] = 0
        mass = v.sum()
        return v/mass,mass/total,x-np.log(mass)
    p,a,l = distribution(before)
    q,b,r = distribution(after)
    return dict(tv=.5*abs(p-q).sum(),kl=p@(l-r),mass_change=b-a,abs_mass_change=abs(b-a))


def compare(answers,base,delta,mask,other,interval,steps):
    i = (answers['main']!=base)&mask
    j = (answers[other]!=base)&mask
    cos,differences = [],[]
    for n in np.flatnonzero(mask):
        if n in steps['main'] and n in steps[other]:
            a,b = steps['main'][n],steps[other][n]
            cos.append(a@b/(norm(a)*norm(b)))
            differences.append(norm(a-b)/norm(a))
    return dict(rows=int(mask.sum()),main_changes=int(i.sum()),other_changes=int(j.sum()),
                both=int((i&j).sum()),union=int((i|j).sum()),jaccard=safe((i&j).sum(),(i|j).sum()),
                answer_differences=int(((answers['main']!=answers[other])&mask).sum()),
                movement_cosine=summary(cos),relative_difference=summary(differences),
                main_minus_other=interval((delta['main']-delta[other])*mask))


def evaluate(d,fold,H,signed,old_logits,head,plans,steps,gate,match,details):
    base = d.pred
    n = len(base)
    raw0,gap0,m0 = readout(old_logits)
    zero,all_rows = np.zeros(n,bool),np.ones(n,bool)
    # Batch only changed activations. Every method starts from the identical cached row.
    keys = [(k,i) for k in steps for i in steps[k]]
    edited = np.array([H[i]+steps[k][i] for k,i in keys])
    outputs = {}
    if keys:
        logits = head.vocab(edited)
        two = head.two(edited)
        raw,gap,mg = readout(logits)
        for j,key in enumerate(keys):
            i = key[1]
            outputs[key] = (raw[j],gap[j],mg[j],two[j],disturbance(old_logits[i],logits[j]))
    report,answers,delta = {},{},{}
    interval = bootstrap(d.ids)
    for k,t in plans.items():
        w = np.zeros(n,bool)
        ids,gap,margin,tworow = raw0.copy(),gap0.copy(),m0.copy(),signed.copy()
        stats = []
        for i in steps[k]:
            ids[i],gap[i],margin[i],tworow[i],dist = outputs[k,i]
            w[i] = True
            details[k][i]['nontarget'] = dist
            stats.append(dist)
        assert not (w&(~t|(signed==0))).any()
        assert np.array_equal(ids[~w],raw0[~w]) and np.array_equal(margin[~w],m0[~w])
        tie = gap==0
        predicted = binary(ids)
        p = np.where(tie,base,predicted)
        binary_only = np.where(tworow==0,base,np.sign(tworow)).astype(int)
        if k in ('flip','flip_eligible'):
            p = np.where(t,-base,base)
            predicted = p
            tie = zero
        answers[k] = p
        delta[k] = (p==d.y).astype(int)-(base==d.y).astype(int)
        group = lambda pred,ties,subset: grouped(d,fold,pred,t,w,ties,subset)
        item = dict(primary=group(p,tie,all_rows),net_interval=interval(delta[k]),
                    matched=group(p,tie,match),matched_interval=interval(delta[k]*match))
        if k in ('flip','flip_eligible'):
            item['counterfactual_only'] = True
            report[k] = item
            continue
        item.update(raw_argmax=group(predicted,tie,all_rows),
                    two_row=group(binary_only,tworow==0,all_rows),
                    original_ties_triggered=int((t&(signed==0)).sum()),
                    new_top_ties=int((w&tie).sum()),new_margin_ties=int((w&(tworow==0)).sum()),
                    margin_discrepancies=int((margin!=tworow).sum()),
                    max_margin_error=abs(margin-tworow).max(),
                    two_vs_vocab=int((p!=binary_only).sum()),
                    stored_nonbinary_top=int((predicted==0).sum()),
                    signed_margin_delta_written=summary(((margin-m0)*d.y)[w]),
                    signed_margin_improvements=int(((margin-m0)*d.y>0).sum()),
                    top_gap_written=summary(gap[w]),initial_gap_written=summary(gap0[w]),
                    nontarget={name:summary([v[name] for v in stats])
                               for name in ['tv','kl','mass_change','abs_mass_change']})
        for i in range(n):
            details[k][i].update(trigger=bool(t[i]),written=bool(w[i]),first_before=raw0[i],
                first_after=ids[i],margin_before=m0[i],margin_after=margin[i],two_after=tworow[i],
                gap_before=gap0[i],gap_after=gap[i],answer_after=p[i],tie=bool(tie[i]))
            if not w[i]:
                assert p[i]==base[i]
        rows = [v for v in details[k] if v['trigger']]
        item['status'] = Counter(v['status'] for v in rows)
        item['violations'] = Counter(reason for v in rows for reason in v.get('violations',[]))
        item['geometry'] = {part:{key:summary([v[part][key] for v in rows if part in v])
            for key in ['step','norm','protection','complement']} for part in ['proposal','candidate','actual']}
        item['gains'] = {key:summary([v[key] for v in rows if key in v])
                         for key in ['proposal_gain','candidate_gain','actual_gain','kernel_gain',
                                     'quantization','true_P_drift']}
        report[k] = item
    paired = {k:compare(answers,base,delta,match if k=='mismatch' else all_rows,k,interval,steps)
              for k in plans if k!='main'}
    main = report['main']['primary']['all']
    recall_loss = report['baseline']['primary']['all']['yes_recall']-main['yes_recall']
    criteria = dict(net_at_least_six=main['net']>=F['next_min_net'],
                    recall_preserved=recall_loss<=F['next_max_recall_loss']+1e-12,
                    beats_axis=paired['axis']['main_minus_other']['net']>0,
                    beats_mean=paired['mean']['main_minus_other']['net']>0)
    return dict(methods=report,paired=paired,decision=dict(positive_net=main['net']>0,
                recall_loss=recall_loss,criteria=criteria,consider_cpu_development=all(criteria.values()),
                matched_differences=paired['mismatch']['answer_differences']))
