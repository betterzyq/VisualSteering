"""Post-hoc descriptive checks only. No new thresholds, actions or eligibility rules."""
from pathlib import Path
import sys
import numpy as np
from . import load, save, require, digest, stamp
from .report import arr, binary, endpoints, truth, partition, features, nested


def describe(x):
    return dict(zip(('min','q25','median','q75','max'),np.quantile(x,[0,.25,.5,.75,1]).tolist()))


def concordance(score,fix,harm):
    """Pairwise order between corrected and broken answers. Higher = more likely to fix."""
    delta = score[fix,None]-score[harm][None,:]
    return float((np.sign(delta).mean()+1)/2) if delta.size else None


def inspect(folder,aggregate,out):
    summary = load(aggregate)
    require(summary['audit']['split']==digest(folder/'split.json') and
            summary['receipts']['B']['trials']==digest(folder/'B/trials.json'),'Wrong sample')
    rows,trials = load(folder/'split.json')['B'],load(folder/'B/trials.json')
    base,y = binary(arr(rows,'token')),truth(rows)
    ties = arr([t['base'] for t in trials],'tie')
    margin = arr(rows,'margin')
    ids,text = arr(rows,'sha'),arr(rows,'text')
    items,ok,_,p = endpoints(rows,trials,'visual')
    random = endpoints(rows,trials,'random')[-1]
    X = features(base,margin,trials)
    gate,score,thresholds,_,_ = nested(X,y,base,p,partition(ids),ids,text)
    require(summary['B']['methods']['main']['thresholds']==thresholds,'Different policy')
    mask = gate&ok
    changed = base!=p
    require(int(mask.sum())==summary['B']['methods']['main']['written'],'Mismatch')
    correction = changed&(p==y)
    damage = changed&(p!=y)
    shift = base*(margin-arr(items,'margin'))
    result = dict(analysis=stamp(),both_changed=int((changed&(random!=base)).sum()),
                  only_random=int((~changed&(random!=base)).sum()),
                  only_visual=int((changed&(random==base)).sum()),
                  images_with_change=len(set(ids[changed])),
                  images_fixed=len(set(ids[correction])),images_hurt=len(set(ids[damage])),
                  common_shift_corr=float(np.corrcoef(shift,base*(margin-arr(
                      endpoints(rows,trials,'random')[0],'margin')))[0,1]),
                  stats={},ordering={})
    for name,m in [('fixed',correction),('hurt',damage),('unmodified',~changed),
                   ('written',mask),('positive', (score>0)&ok),('baseline_ties',ties)]:
        result['stats'][name] = dict(n=int(m.sum()),originally_wrong=int((m&(base!=y)).sum()),
               changes=int((m&changed).sum()),score=describe(score[m]),margin=describe(abs(margin[m])),
               response=describe(shift[m]),remaining=describe((abs(margin)-shift)[m]))
    for name,m in [('all',~ties),('yes',base==1),('no',base==-1)]:
        entry = dict(fixes=int((m&correction).sum()),harm=int((m&damage).sum()))
        for key,z in [('kernel',score),('weaker_margin',-abs(margin)),
                      ('less_support_from_image',-base*X[:,2])]:
            entry[key] = concordance(z,m&correction,m&damage)
        result['ordering'][name] = entry
    save(out,result)


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
