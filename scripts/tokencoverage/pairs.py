"""Follow the base model's unique image-category errors through both trajectories."""
from collections import Counter
from .risk import lexical,events,Predictor,penalty


def compare(groups,base,tilt,risk):
    counts = {}
    for pair in base:
        group = groups.get(pair,'unmapped')
        count = counts.setdefault(group,Counter())
        count['initial']+=1
        left,right = pair not in tilt,pair not in risk
        count['removed_tilt']+=int(left)
        count['removed_risk']+=int(right)
        count['removed_both']+=int(left and right)
    return dict(groups=counts,new_tilt=len(tilt-base),new_risk=len(risk-base),
                shared_new=len((tilt&risk)-base))


def breakdown(prior,model,ev,base_ids,refs,parsed):
    pred = Predictor(model['model'])
    vocab,ctx = lexical(prior)
    def errors(name):
        return {(i,label) for i,(cats,r) in enumerate(zip(parsed[name],refs))
                for label in cats.difference(r['union'])}
    groups = {}
    for i,(seq,v) in enumerate(zip(base_ids,ev)):
        flags = {}
        for t,c,pos,repeat in events(seq,vocab,ctx):
            label = model['labels'][str(c)]
            e = v[c]
            old,new = flags.get(label,(False,False))
            flags[label] = (old or e < -1, new or (e<3 and penalty(pred.odds(t,c,e,pos,repeat))>0))
        for label,(old,new) in flags.items():
            groups[i,label] = ('both' if new else 'tilt_only') if old else ('risk_only' if new else 'neither')
    return compare(groups,errors('base'),errors('tilt'),errors('risk'))
