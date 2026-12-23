"""Score only completed training trajectories. Report conditional gains and harms."""
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser,caption,totals,paired
from tokenbench.rescore import references
from tokenbeam import save,load,require,digest,paths
from tokenbeam.components import turnover
from tokenbeam.score import records
from .panel import SIZES
from .audit import audit
from .pairs import breakdown


def gate(arms,changes):
    a,b = arms['risk'],arms['tilt']
    x,y = changes['risk_minus_base'],changes['tilt_minus_base']
    return (x['fixed']>y['fixed'] and x['introduced']<=y['introduced'] and
            a['chair_i']<b['chair_i'] and a['chair_s']<b['chair_s'] and a['recall']>=b['recall'])


def evaluate(root,stage,prior,work,n,panel):
    ref = load(work/'references.json')
    require(ref['manifest']==panel and len(ref['items'])==n,'References')
    refs = ref['items']
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    model = work.parent/'risk.json'
    stats = dict(arms={},runs={},changes={},audit={},panel=panel,
                 reference_hash=digest(work/'references.json'),risk=digest(model))
    table,streams,hits,classes = {},{},{},{}
    for name in ('base','tilt','risk'):
        seq,meta = records(work,name)
        require(meta['signature']['batch']==8 and meta['signature']['stationary'],'Batch controls')
        if name!='base':
            require(meta['signature']['scores']==digest(work/'scores.npy'),'Evidence')
        if name=='risk':
            require(meta['signature']['risk']==digest(model),'Mechanism')
        data = [caption(s,r,tok,parse) for s,r in zip(seq,refs)]
        streams[name] = seq
        hits[name] = [h for _,h in data]
        parsed = [set(parse(tok.decode(s,skip_special_tokens=True).strip())[1]) for s in seq]
        classes[name] = parsed
        table[name] = np.stack([v for v,_ in data])
        counts = totals(table[name])
        counts['union_hits'] = sum(len(p.intersection(r['union'])) for p,r in zip(parsed,refs))
        counts['union_size'] = sum(len(r['union']) for r in refs)
        counts['union_recall'] = counts['union_hits']/counts['union_size']
        counts['unsupported_pairs'] = sum(len(p.difference(r['union'])) for p,r in zip(parsed,refs))
        stats['arms'][name] = counts
        stats['runs'][name] = meta
        stats['audit'][name] = audit(prior,load(model),np.load(work/'scores.npy'),seq,refs,parsed)
    stats['errors'] = breakdown(prior,load(model),np.load(work/'scores.npy'),streams['base'],refs,classes)
    pairs = [('risk','tilt'),('tilt','base'),('risk','base')]
    stats['paired'] = paired(table,np.arange(n),pairs=pairs)
    for new,old in pairs:
        diff = table[new][:,2]-table[old][:,2]
        stats['changes'][new+'_minus_'+old] = dict(turnover(hits[new],hits[old]),
              fixed=int((diff<0).sum()),introduced=int((diff>0).sum()),
              changed=sum(a!=b for a,b in zip(streams[new],streams[old])))
    stats['passes'] = gate(stats['arms'],stats['changes'])
    return stats


if __name__=='__main__':
    root,stage,prior,work = map(Path,sys.argv[1:5])
    n = SIZES[work.name]
    panel = digest(work/'rows.json')
    require(load(work/'prepare.json')['rows']==panel and len(load(work/'rows.json'))==n,'Panel')
    if sys.argv[5]=='references':
        references(root,stage,work,panel=panel,n=n,planned=0)
    else:
        result = evaluate(root,stage,prior,work,n,panel)
        if sys.argv[5]=='check':
            require(load(work/'results.json')==result,'Recompute')
        else:
            save(work/'results.json',result)
        for name,v in result['arms'].items():
            print(name,v['h'],v['mentions'],*[round(v[k]*100,2) for k in ('chair_i','chair_s','recall','union_recall')],
                  round(v['tokens'],2),result['runs'][name]['stats'].get('accepted',0))
        print(result['changes'],result['passes'])
