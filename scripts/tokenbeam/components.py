"""Pilot-only secondary ablations. Report true class turnover without cancellation."""
from pathlib import Path
import json
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser,caption,totals,paired
from . import paths,load,save,require,ARMS,AUX
from .score import references,records,evaluate


def turnover(new,old):
    gained = [len(x-y) for x,y in zip(new,old)]
    lost = [len(y-x) for x,y in zip(new,old)]
    return dict(gained=sum(gained),lost=sum(lost),gained_on=sum(x>0 for x in gained),
                lost_on=sum(x>0 for x in lost),both=sum(x*y>0 for x,y in zip(gained,lost)))


def components(root,stage,out,phase):
    pilot = phase=='components'
    folders = [out/'pilot'] if pilot else [out/'pilot',out/'extension']
    names = ('base','tilt')+AUX if pilot else ARMS
    result = evaluate(root,stage,out,'pilot',names=names) if pilot else {}
    official = load(out/('pilot' if pilot else 'combined')/'results.json')
    rows = [r for f in folders for r in load(f/'rows.json')]
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    refs = references(root,stage,rows,parse)
    hit,table,seqs = {},{},{}
    for name in names:
        seqs[name] = [x for f in folders for x in records(f,name)[0]]
        data = [caption(ids,ref,tok,parse) for ids,ref in zip(seqs[name],refs)]
        table[name] = np.stack([v for v,_ in data])
        hit[name] = [s for _,s in data]
        target = (official if name in ARMS else result)['arms'][name]
        require(all(target[k]==v for k,v in totals(table[name]).items()),'Primary scores')
    if pilot:
        result['paired'] = paired(table,np.arange(len(rows)),pairs=[('tilt',n) for n in AUX])
    else:
        path = root/'outputs/visualsteering/stage6-shared/chair/manifest.jsonl'
        old = {json.loads(line)['image_sha256'] for line in path.read_text().splitlines()}
        keep = np.array([r['sha'] not in old for r in rows]) & (np.arange(len(rows))>=100)
        result['remaining_without_stage6'] = {k:totals(v[keep]) for k,v in table.items()}
    for key,cut in [('all',slice(None))]+([] if pilot else [('remaining',slice(100,None))]):
        result[key] = {}
        for name in names:
            if name=='tilt':
                continue
            v = turnover(hit['tilt'][cut],hit[name][cut])
            a,b = table['tilt'][cut],table[name][cut]
            require(v['gained']-v['lost']==int((a[:,4]-b[:,4]).sum()),'True categories')
            result[key][name] = dict(v,fixed=int((a[:,2]<b[:,2]).sum()),hurt=int((a[:,2]>b[:,2]).sum()),
                changed=sum(x!=y for x,y in zip(seqs['tilt'][cut],seqs[name][cut])))
    return result


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    phase = sys.argv[4]
    require(phase in ('components','retention'),'Phase')
    result = components(root,stage,out,phase)
    file = out/('pilot' if phase=='components' else 'combined')/(phase+'.json')
    if sys.argv[5]=='check':
        require(load(file)==result,'Recompute')
    else:
        save(file,result)
    print(result['all'])
