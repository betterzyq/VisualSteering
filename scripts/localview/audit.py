"""Recount locked outcomes directly from first-token records, independently of policy fitting."""
from pathlib import Path
import sys
import numpy as np
from last31.metrics import bootstrap
from last31 import YES, NO
from . import load,save,paths,digest,require,C
from .extension import inputs
from .refine import verify_lock


def changed(t,a):
    if a is None:
        return False
    valid = (a['token'] in (YES,NO) and not a['tie'] and a['status']=='ok'
             and a['kl']<=C['kl'] and abs(a['mass_change'])<=C['mass'])
    require(valid==a['safe'],'Guard')
    return valid and t['token']!=a['token']


def compare(ids,truth,local,random,adaptive):
    q = np.array([r for r in truth],int)
    delta = np.where(q==1,-1,1)
    local,random,adaptive = [np.asarray(x,dtype=bool) for x in (local,random,adaptive)]
    interval = bootstrap(ids)
    return dict(common_changed=int((local&random).sum()),local_only=int((local&~random).sum()),
                random_only=int((random&~local).sum()),
                local_minus_random=interval(delta*(local.astype(int)-random.astype(int))),
                main=interval(delta*local),adaptive=interval(delta*adaptive),
                corrected_and_harmed={k:[int((a&(delta==s)).sum()) for s in [1,-1]]
                                      for k,a in [('main',local),('random_main',random),('adaptive',adaptive)]})


def audit(base,folder,out):
    verify_lock(folder)
    source,_ = paths(base)
    extension = inputs(source,folder)
    results = {}
    seen = set()
    for group in ('calibration','development','extension'):
        extra = group=='extension'
        rows = extension if extra else load(folder/(group+'.json'))
        ids,truth,local,random,adaptive = [],[],[],[],[]
        if not extra:
            index = load(folder/group/'index.json')
            require(digest(folder/group/'index.json')==load(folder/group/'finished.json')['index'],'Index')
            edits = iter(load(folder/'refinement'/(group+'.json')))
        for i,r in enumerate(rows):
            if extra:
                t = load(folder/group/('trial-%04d.json'%i))
                require(t['index']==i+600,'Extension row')
                orig = t['base']
                key = r['image_id']
                label = r['label']
                branch = t['regions'].get('local')
                sec = t['actions'].get('local_adaptive')
            else:
                orig = dict(token=r['token'],margin=r['margin'],tie=r['margin']==0)
                label,key = r['truth'],r['sha']
                f = 'item-%04d.json'%i
                if f in index:
                    require(index[f]==digest(folder/group/f),'Item')
                    t = load(folder/group/f)
                    require(t['index']==i and t['base']==orig,'Alignment')
                    branch = t['views']['local']
                    sec = next(edits)['local'].get('secant')
                else:
                    t,branch,sec = dict(actions={}),None,None
            ids.append(key)
            truth.append(orig['token']==(YES if label=='yes' else NO))
            m = orig['margin']
            allow = orig['token']==YES and not orig['tie'] and 0<m<=C['gap']
            for name,arr in [('local',local),('random',random)]:
                k = name+('_8' if extra else '_zoom_8')
                arr.append(allow and changed(orig,t['actions'][k]))
            agree = False
            if branch:
                z = branch['zoom']['margin']
                agree = m*(m+z)<0 and m*(z-branch['erase']['margin'])<0
            adaptive.append(agree and changed(orig,sec))
        if not extra:
            require(next(edits,None) is None and not seen.intersection(ids),'Overlap')
            seen.update(ids)
        result = compare(np.asarray(ids),truth,local,random,adaptive)
        if group in ('extension','development'):
            archive = load(folder/(group+'-report.json'))
            if extra:
                expected = archive['metrics']
            else:
                expected = dict(main=archive['policies']['main'],random_main=archive['policies']['same_gate_random'],
                                adaptive=load(folder/'refinement-report.json')[group]['metrics']['adaptive'])
            for k,pair in result['corrected_and_harmed'].items():
                require([expected[k]['fixed'],expected[k]['hurt']]==pair,'Count')
            require(sum(truth)==(expected['main']['correct']-expected['main']['net']),'Baseline')
        results[group] = result
    save(out,results)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
