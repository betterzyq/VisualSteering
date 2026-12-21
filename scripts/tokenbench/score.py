"""Train-only post-generation evaluation. Publish aggregates, never image records."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal import POOL
from tokencausal.measure import caption, parser, totals, paired
from . import load, save, stamp, paths, require, digest, ROWS, MANIFEST

PRIMARY = ['base','hullu','revis','revis31','sphere']
ARMS = PRIMARY+['selective','transfer']


def read(folder,*,n=325,manifest=MANIFEST):
    receipt = load(folder/'finished.json')
    require(receipt['manifest']==manifest and receipt['signature']==load(folder/'started.json'),'Run')
    data = []
    for start in range(0,n,12):
        f = folder/f'{start:04d}.json'
        require(digest(f)==receipt['files'][f.name],'Digest')
        records = load(f)
        require(len(records)==min(12,n-start),'Batch')
        for r in records:
            require(0<len(r['ids'])<=128 and 2 not in r['ids'][:-1],'EOS')
            for event in r['events']:
                accepted = event['status']=='ok'
                require(r['ids'][event['t']]==event['group'][int(not accepted)],'Online action')
        data.extend(records)
    return data,{k:receipt[k] for k in ('seconds','peak','extra','signature')}


def diagnostics(rows):
    events = [e for r in rows for e in r['events']]
    accepted = [e for e in events if e['status']=='ok']
    common = [e for e in accepted if e['axis']['win']]
    return dict(status=dict(Counter(e['status'] for e in events)),writes=len(accepted),
                images=sum(any(e['status']=='ok' for e in r['events']) for r in rows),
                rescue=sum(e['rescue'] for e in accepted),multiple=sum(len(e['group'])>2 for e in accepted),
                common=len(common),joint_means={name:{k:float(np.mean([e[name][k] for e in common]))
                for k in ['kl','drift','chord','eos']} for name in ['axis','main']} if common else {},
                max_guard={k:max(e['main'][k] for e in accepted) for k in ['kl','drift','chord','eos']} if accepted else {})


def evaluate(root,stage,old,out,names):
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
            load(stage/'pool.json')['inputs']['labels.json'],'Train-only labels')
    require(digest(old/'rows.json')==ROWS and digest(old/'live-input.json')==MANIFEST,'Input')
    rows = load(old/'rows.json')
    data = load(old/'live-input.json')['images']
    require(all(rows[r['idx']]['sha']==r['sha'] and rows[r['idx']]['split']!='fit' for r in data),'Ordering')
    labels = load(stage/'labels.json')
    cases = [rows[r['idx']] for r in data]
    groups = [r['component'] for r in cases]
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    streams,runs = {},{}
    for name in names:
        streams[name],runs[name] = read(out/name)
    result = dict(runs=runs,components=len(set(groups)),arms={},paired={},changes={})
    if 'sphere' in names:
        result['actions'] = {n:diagnostics(streams[n]) for n in names if n not in PRIMARY[:4]}
    for horizon in ('full','prefix64','equal'):
        table = {}
        for name,stream in streams.items():
            counts = []
            if horizon=='equal' and name not in PRIMARY:
                continue
            for i,(r,record) in enumerate(zip(cases,stream)):
                limit = 128 if horizon=='full' else 64
                if horizon=='equal':
                    limit = min(len(s[i]['ids'])-int(s[i]['ids'][-1]==2) for k,s in streams.items() if k in PRIMARY)
                    require(limit>0,'Empty')
                v,_ = caption(record['ids'][:limit],labels[str(r['id'])],tok,parse)
                counts.append(v)
            table[name] = np.stack(counts)
        result['arms'][horizon] = {}
        for name,v in table.items():
            m = totals(v)
            p,q = 1-m['chair_i'],m['recall']
            m['harmonic'] = 2*p*q/max(p+q,1e-10)
            result['arms'][horizon][name] = m
            print(horizon,name,*[round(m[k]*100,3) for k in ['chair_i','chair_s','recall','harmonic']],
                  round(m['tokens'],2),m['h'],m['mentions'],flush=True)
        if 'sphere' in names:
            pairs = [('sphere',n) for n in table if n in PRIMARY[:4]]
            if 'selective' in table:
                pairs.extend(('selective',n) for n in PRIMARY)
            if 'transfer' in table:
                pairs.append(('transfer','revis'))
            result['paired'][horizon] = paired(table,groups,pairs=pairs)
            if horizon=='full':
                for name in names:
                    delta = table['sphere']-table[name]
                    result['changes'][name] = dict(
                        images_different=sum(a['ids']!=b['ids'] for a,b in zip(streams[name],streams['sphere'])),
                        bad_removed=int((delta[:,2]<0).sum()),bad_added=int((delta[:,2]>0).sum()),
                        hits_gained=int(delta[:,4].clip(min=0).sum()),hits_lost=int((-delta[:,4]).clip(min=0).sum()))
    return result


if __name__=='__main__':
    args = list(map(Path,sys.argv[1:5]))
    result = evaluate(*args,sys.argv[5:] or ARMS)
    if not sys.argv[5:]:
        save(args[-1]/'aggregate.json',result)
