"""Choose exactly one version on a separate train set before native validation."""
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokenbench.rescore import references
from tokenbeam import paths,require,save,load,digest
from tokenbeam.score import records
from tokencausal.measure import totals,caption,parser,paired
from .panel import SIZE,RISK


def choose(arms,edits):
    a,b = arms['protected'],arms['risk']
    x,y = edits['protected'],edits['risk']
    safe = (x['introduced']<y['introduced'] and x['fixed']>=y['fixed'] and
            a['chair_i']<=b['chair_i'] and a['chair_s']<=b['chair_s'] and a['recall']>=b['recall'])
    return 'protected' if safe else 'risk'


def score(root,stage,out):
    work = out/'train'
    rows = digest(work/'rows.json')
    refs = load(work/'references.json')
    require(refs['manifest']==rows==load(work/'prepare.json')['rows'] and len(refs['items'])==SIZE,'Panel')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    data,streams,arms,edits,runs = {},{},{},{},{}
    for name in ['base','risk','protected']:
        ids,sig = records(work,name)
        require(len(ids)==SIZE and sig['signature']['stationary'] and sig['signature']['batch']==8,'Batches')
        if name!='base':
            require(sig['signature']['risk']==RISK and sig['signature']['scores']==digest(work/'scores.npy'),'Risk')
        runs[name] = sig
        streams[name] = ids
        data[name] = np.stack([caption(seq,r,tok,parse)[0] for seq,r in zip(ids,refs['items'])])
        arms[name] = totals(data[name])
        diff = data[name][:,2]-data['base'][:,2]
        edits[name] = dict(fixed=int((diff<0).sum()),introduced=int((diff>0).sum()))
    boot = paired(data,np.arange(SIZE),pairs=[('protected','risk'),('risk','base'),('protected','base')])
    d = data['protected'][:,2]-data['risk'][:,2]
    changed = sum(a!=b for a,b in zip(streams['risk'],streams['protected']))
    return dict(arms=arms,edits=edits,paired=boot,selected=choose(arms,edits),runs=runs,
                protected_vs_risk=dict(changed=changed,fixed=int((d<0).sum()),hurt=int((d>0).sum())),
                reference=digest(work/'references.json'))


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    if sys.argv[4]=='references':
        references(root,stage,out/'train',panel=digest(out/'train/rows.json'),n=SIZE,planned=0)
    else:
        result = score(root,stage,out)
        if sys.argv[4]=='check':
            require(load(out/'choice.json')==result,'Recompute')
        else:
            save(out/'choice.json',result)
        for name,a in result['arms'].items():
            print(name,a['h'],a['mentions'],*[round(a[k]*100,3) for k in ('chair_i','chair_s','recall')],
                  result['edits'][name],result['runs'][name]['stats'])
        print(result['protected_vs_risk'],result['selected'])
