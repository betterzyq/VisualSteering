"""Post-hoc paired discordances stratified by original caption CHAIR status."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
from .prepare import check,load,dump


def compare(bad,x,y):
    # Only binary hallucination status, not general caption quality.
    def table(mask,first,second):
        a = int((mask & first & ~second).sum())
        b = int((mask & second & ~first).sum())
        return dict(total=int(mask.sum()),tilt_only=a,other_only=b,both=int((mask & first & second).sum()),
            neither=int((mask & ~first & ~second).sum()),
            exploratory_p=binomtest(a,a+b).pvalue if a+b else 1.)
    return dict(fixed=table(bad,~x,~y),introduced=table(~bad,x,y))


def report(out):
    def status(arm):
        s = load(out/'scoring'/(arm+'.json'))['full_chair_output']['sentences']
        return np.array([bool(row['mscoco_hallucinated_words']) for row in s])
    a,b,c = map(status,('base','tilt','hullu'))
    official = load(out/'report.json')
    results = {}
    for name,idx in [('combined',slice(None)),('remaining',slice(100,None))]:
        res = compare(a[idx],b[idx],c[idx])
        for action,block in res.items():
            for side,arm in [('tilt','tilt'),('other','hullu')]:
                check(block[side+'_only']+block['both']==
                     official[name]['turnover'][arm+'_minus_base'][action],'Disagreement counts')
        results[name] = res
    return results


if __name__=='__main__':
    out = Path(sys.argv[1])
    results = report(out)
    if sys.argv[2]=='check':
        check(load(out/'diagnostic.json')==results,'Discordance')
    else:
        dump(out/'diagnostic.json',results)
    print(results)
