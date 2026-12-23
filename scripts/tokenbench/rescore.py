"""Replicate CHAIR on new training images with no validation annotation I/O."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from stage2_data import image_id
from tokencausal import POOL
from tokencausal.measure import caption, parser, totals, paired
from . import paths, load, save, require, digest
from .score import diagnostics, read, PRIMARY
from .newpool import annotation, N
from .replicate import ARMS, PANEL, SCORE
from .export import tables


def references(root,stage,out,*,panel=PANEL,n=N,planned=6):
    require(digest(stage/'pool.json')==POOL and digest(out/'rows.json')==panel,'Panel')
    meta = load(stage/'pool.json')
    require(digest(root/'DATA/coco2014-annotations/annotations_trainval2014.zip')==
            meta['scorer']['annotations_archive_sha256'],'Annotation source')
    require(digest(stage/'labels.json')==meta['inputs']['labels.json'],'Prior training references')
    parse = parser(root,stage)
    labels = parse.__wrapped__.__self__.inverse_synonym_dict
    keys = [image_id(r['image']) for r in load(out/'rows.json')]
    objects = {k:set() for k in keys}
    data = annotation(root,stage,'instances')
    cats = {c['id']:labels[c['name']] for c in data['categories']}
    for a in data['annotations']:
        if a['image_id'] in objects:
            objects[a['image_id']].add(cats[a['category_id']])
    del data
    union = {k:set(v) for k,v in objects.items()}
    counts = Counter()
    for a in annotation(root,stage,'captions')['annotations']:
        k = a['image_id']
        if k in union:
            union[k].update(parse(a['caption'])[1])
            counts[k]+=1
    require(len(objects)==n and all(objects.values()) and min(counts[k] for k in keys)>=5,'References')
    previous = load(stage/'labels.json')
    result = []
    for k in keys:
        v = dict(instances=sorted(objects[k]),union=sorted(union[k]),planned=str(k) in previous)
        if v['planned']:
            require(all(v[x]==previous[str(k)][x] for x in ['instances','union']),'Scorer drift')
        result.append(v)
    require(sum(r['planned'] for r in result)==planned,'Plan count')
    save(out/'references.json',dict(manifest=panel,items=result))
    print('Training references complete',len(result))


def first_edits(base,stream,mode):
    counters = Counter()
    for src,row in zip(base,stream):
        changed = [e for e in row['events'] if e['status']=='ok']
        require(len(row['events'])<=6 and all(not e['rescue'] for e in row['events'] if mode=='suppress'),
                'Policy')
        if not changed:
            require(src['ids']==row['ids'],'Unexplained trajectory')
            counters['identical']+=1
            continue
        first = changed[0]
        t = first['t']
        require(src['ids'][:t]==row['ids'][:t] and src['ids'][t]==first['group'][1]
                and row['ids'][t]==first['group'][0] and src['ids'][t]!=row['ids'][t],'First divergence')
        counters['restore_first' if first['rescue'] else 'weak_first']+=1
    return dict(counters)


def changes(a,b):
    d = a-b
    return dict(bad_removed=int((d[:,2]<0).sum()),bad_added=int((d[:,2]>0).sum()),
                hits_gained=int(d[:,4].clip(min=0).sum()),hits_lost=int((-d[:,4]).clip(min=0).sum()))


def evaluate(root,stage,out):
    require(digest(out/'rows.json')==PANEL and digest(out/'scores.npy')==SCORE,'Inputs')
    result = dict(runs={},arms={},paired={},changes={},actions={})
    complete = load(out/'complete.json')
    result['complete'] = complete
    ref = load(out/'references.json')
    require(ref['manifest']==PANEL and len(ref['items'])==N,'References')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    streams = {}
    for name in ARMS:
        require(digest(out/name/'finished.json')==complete['files'][name],'Finished')
        stream,meta = read(out/name,n=N,manifest=PANEL)
        streams[name] = stream
        result['runs'][name] = meta
        if name in ('sphere','suppress'):
            result['actions'][name] = dict(diagnostics(stream),first=first_edits(streams['base'],stream,name))
    for horizon in ['full','prefix48','prefix64','equal','unplanned']:
        table = {}
        names = PRIMARY if horizon=='equal' else ARMS
        for name in names:
            counts = []
            for i,r in enumerate(ref['items']):
                if horizon=='unplanned' and r['planned']:
                    continue
                limit = {'prefix48':48,'prefix64':64}.get(horizon,128)
                if horizon=='equal':
                    limit = min(len(streams[n][i]['ids'])-int(streams[n][i]['ids'][-1]==2) for n in PRIMARY)
                    require(limit>0,'Empty prefix')
                ids = streams[name][i]['ids'][:limit]
                counts.append(caption(ids,r,tok,parse)[0])
            table[name] = np.stack(counts)
        result['arms'][horizon] = {k:totals(v) for k,v in table.items()}
        pairs = [('sphere',k) for k in table if k!='sphere']
        result['paired'][horizon] = paired(table,np.arange(len(table['base'])),pairs=pairs)
        if horizon=='full':
            result['changes'] = {k:changes(table['sphere'],table[k]) for _,k in pairs}
    m = result['arms']['full']
    result['direction'] = m['sphere']['chair_i']<m['base']['chair_i'] and m['sphere']['chair_s']<m['base']['chair_s'] and m['sphere']['recall']>=m['base']['recall']-.01
    result['joint'] = {k:all(m['sphere'][v]<m[k][v] for v in ('chair_i','chair_s')) and
                       m['sphere']['recall']>=m[k]['recall'] for k in ['hullu','revis','revis31']}
    return result


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[2:])
    if sys.argv[1]=='references':
        references(root,stage,out)
    elif sys.argv[1]=='score':
        obj = evaluate(root,stage,out)
        save(out/'aggregate.json',obj)
        tables(obj,out)
        print(obj['direction'],obj['joint'])
    else:
        require(evaluate(root,stage,out)==load(out/'aggregate.json'),'Recomputation')
        print('Reproduced all scores')
