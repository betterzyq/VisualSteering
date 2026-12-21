"""Paired assessment of the energy guard using fixed training references only."""
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser,caption,totals,paired
from tokenbench.replicate import PANEL
from . import save,load,require,digest,paths
from .components import turnover
from .energy import ARMS
from .score import records,expand

REF = 'a19c24ffcfa6a43ecd7f670b8a3df4fdcd675b50eea33f5f2f60e0b761c636fc'


def eligible(arms):
    a,b = arms['keep'],arms['reverse']
    dominated = b['chair_i']<=a['chair_i'] and b['chair_s']<=a['chair_s'] and b['recall']>=a['recall']
    return expand(dict(tilt=a,base=arms['tilt'])) and not dominated


def evaluate(root,stage,work,folder):
    ref = load(work/'references.json')
    require(digest(work/'references.json')==REF and ref['manifest']==PANEL and
            digest(folder/'rows.json')==PANEL and len(ref['items'])==120,'Training references')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    table,streams,hits = {},{},{}
    report = dict(arms={},runs={},changes={})
    for arm in ARMS:
        seqs,meta = records(folder,arm)
        require(len(seqs)==120 and all('###' not in tok.decode(s) for s in seqs),'Responses')
        if arm in ('keep','reverse'):
            v = meta['stats']
            require(v.get('accepted',0)==v.get('nondecrease' if arm=='keep' else 'decrease',0),
                    'Guard sign')
        data = [caption(ids,r,tok,parse) for ids,r in zip(seqs,ref['items'])]
        table[arm] = np.stack([v for v,_ in data])
        hits[arm] = [h for _,h in data]
        streams[arm] = seqs
        report['runs'][arm] = meta
        report['arms'][arm] = totals(table[arm])
    pairs = [('keep','tilt'),('keep','reverse'),('tilt','base'),('keep','base'),('reverse','base')]
    report['paired'] = paired(table,np.arange(120),pairs=pairs)
    for left,right in pairs:
        a,b = table[left],table[right]
        report['changes'][left+'_minus_'+right] = dict(turnover(hits[left],hits[right]),
            changed=sum(x!=y for x,y in zip(streams[left],streams[right])),
            fixed=int((a[:,2]<b[:,2]).sum()),hurt=int((a[:,2]>b[:,2]).sum()))
    report['eligible'] = eligible(report['arms'])
    return report


if __name__=='__main__':
    root,stage,work,method = map(Path,sys.argv[1:5])
    report = evaluate(root,stage,work,method/'train_energy')
    path = method/'train_energy/results.json'
    if sys.argv[5]=='check':
        require(report==load(path),'Recompute')
    else:
        save(path,report)
    for name,v in report['arms'].items():
        print(name,v['h'],v['mentions'],*[round(v[k]*100,2) for k in ('chair_i','chair_s','recall')],
              round(v['tokens'],2),report['runs'][name]['stats'].get('accepted',0))
    print('eligible',report['eligible'])
