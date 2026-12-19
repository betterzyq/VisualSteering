"""Recount predictions by image. Write only public group statistics."""
from pathlib import Path
import sys
import numpy as np
from last31.metrics import bootstrap,count
from . import GROUPS,load,save,require


def check(out,group):
    r = load(out/(group+'-shield.json'))
    with np.load(out/(group+'-answer.npz'),allow_pickle=False) as data:
        a = {k:data[k] for k in data.files}
    b,y = a['pad'],a['truth']
    ids,n = np.unique(a['ids'],return_counts=True)
    require(np.all(n==2) and len(ids)*2==len(y),'Pairs')
    for key in r['primary']:
        p = a[key]
        require(np.isin(p,[-1,1]).all(),'Binary')
        actual = count(y,b,p,p!=b,p!=b,np.zeros_like(b,bool))
        require(all(actual[k]==r['primary'][key][k] for k in ('n','accuracy','fixed','hurt','net','f1')),'Recount')
    require(np.array_equal(a['direct'],a['axis']) and
            np.array_equal(a['direct'],a['shield']) and
            np.array_equal(a['direct'],a['add']),'Report differences explicitly if controls change')
    return a


def aggregate(blocks):
    data = {k:np.concatenate([a[k] for a in blocks]) for k in blocks[0]}
    ids,b,y = data.pop('ids'),data['pad'],data.pop('truth')
    require(len(np.unique(ids))*2==len(ids),'Cross-group separation')
    interval = bootstrap(ids)
    result = {}
    for key,p in data.items():
        m = count(y,b,p,p!=b,p!=b,np.zeros_like(b,bool))
        for k in ['triggered','written','ties']:
            m.pop(k)
        loss = ((p!=y)&(b==y)).astype(int)
        gain = ((p==y)&(b!=y)).astype(int)
        m['risk'] = m['hurt']/int((b==y).sum())
        m['utility'] = {str(c):int((gain-c*loss).sum()) for c in (1,2,4)}
        m['net_interval'] = interval(gain-loss)
        m['shield_minus_method'] = interval((data['shield']==y).astype(int)-(p==y))
        m['hurt_minus_shield'] = interval(loss-((data['shield']!=y)&(b==y)))
        m['fp_fixed'] = int((gain*(b==1)).sum())
        m['fn_fixed'] = int((gain*(b==-1)).sum())
        m['tp_hurt'] = int((loss*(b==1)).sum())
        m['tn_hurt'] = int((loss*(b==-1)).sum())
        result[key] = m
    return result


def merged_cost(out,groups):
    blocks = [load(out/(g+'-effects.json')) for g in groups]
    sizes = np.array([b['common'] for b in blocks])
    require(sizes.sum()>0,'Matched subset')
    control = {}
    for method in blocks[0]['controls']:
        metrics = [b['controls'][method]['mean'] for b in blocks]
        control[method] = {k:float(np.average([x[k] for x in metrics],weights=sizes)) for k in metrics[0]}
    return dict(n=int(sizes.sum()),controls=control,lower_kl=sum(b['lower_kl'] for b in blocks),
        other_mass=float(np.average([b['mean_other'] for b in blocks],weights=[b['n'] for b in blocks])))


def run(out,dest):
    groups = list(GROUPS)+['fresh']
    blocks = [check(out,g) for g in groups]
    require(len(set(np.concatenate([b['ids'] for b in blocks])))==1500,'1500 images')
    report = dict(visibility=load(out/'audit.json')['calibration_visibility'],views={},shield={},diagnosis={})
    for g in groups:
        if g!='fresh':
            row = load(out/(g+'-report.json'))
            row.pop('receipt')
            report['views'][g] = row
        report['shield'][g] = load(out/(g+'-shield.json'))
        report['diagnosis'][g] = load(out/(g+'-effects.json'))
    for key,subset in [('historical',[1,2]),('prospective',[3]),('review',[1,2,3])]:
        report[key] = dict(scores=aggregate([blocks[i] for i in subset]),
                           costs=merged_cost(out,[groups[i] for i in subset]))
    bill = {}
    for key in ['vision','fit','review/finished','fresh/finished']:
        obj = load(out/(key+'.json'))
        bill[key] = {k:v for k,v in obj.items() if k in
            ('seconds','peak','images','prefills','vision','total','used','weights','gpu','signature','history','scale_accuracy')}
    report['accounting'] = bill
    extra = load(out/'second-report.json')
    with np.load(out/'second-answer.npz',allow_pickle=False) as b:
        require(not set(b['ids'])&set(np.concatenate([a['ids'] for a in blocks])),'New images')
        for k,m in extra['table'].items():
            right = b['truth']==b[k]
            original = b['truth']==b['pad']
            require(m['correct']==int(right.sum()) and m['hurt_images']==len(np.unique(b['ids'][~right&original])),
                    'Second recount')
    extra['receipt'].pop('files')
    report['second'] = extra
    report['utility'] = load(out/'utility.json')
    save(dest,report)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
