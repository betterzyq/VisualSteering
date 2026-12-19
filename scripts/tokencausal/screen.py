"""Use frozen visual scores and never query a future token to decide when to act."""
import sys
import time
from pathlib import Path
import json
from collections import Counter
from PIL import Image
import torch
import numpy as np
from evidence.collect import square
from evidence.encode import vision,pool
from evidence.probe import Presence,class_index
from . import load,save,stamp,require,digest,paths,source,groups,POOL,FIT,REVISION


def prepare(root,s,e,out):
    sig = stamp()
    require(digest(s/'pool.json')==POOL and digest(e/'fit.json')==FIT,'Source')
    for name,key in load(s/'pool.json')['inputs'].items():
        require(digest(s/name)==key,'Pinned stage 10 pool')
    require(digest(e/'study.json')==load(e/'vision.json')['study'] and
            digest(e/'presence.pt')==load(e/'fit.json')['model'],'Detector')
    _,model = paths(root)
    c = load(s/'1/run.json')['model']['model']
    require(c['revision']==REVISION,'Model')
    for f,v in c['shards'].items():
        require(digest(model/f)==v,'Shard')
    study = load(e/'study.json')
    excluded = set(load(e/'hashes.json'))|set(study['exclude'])
    names = {r['image'] for r in study['items']}
    for g in ['fresh','second']:
        for r in load(e/g/'queries.json'):
            excluded.add(r['sha'])
            names.add(r['image'])
    cls = class_index(study)
    labels = {n:cls[int(k)] for k,n in study['categories'].items()}
    vocab = {k:dict(label=v['label'],idx=labels[v['label']]) for k,v in load(s/'vocabulary.json').items()}
    rows,hashes,ids = [],set(),set()
    for i in range(1,6):
        f = s/str(i)
        require(digest(f/'results.jsonl')==load(f/'coverage.json')['sha256'],'Archive')
        require(load(f/'run.json')['model']['model']==c,'Baseline model')
        for line in (f/'results.jsonl').read_text().splitlines():
            r = json.loads(line)
            key = r['image_sha256']
            if key in excluded or r['image'] in names:
                continue
            require(r['block']==i and r['status']=='ok' and r['image'].startswith('train2014/'),'Case')
            require(digest(source(s,r))==key and key not in hashes and r['image_id'] not in ids,'Isolation')
            ids.add(r['image_id'])
            hashes.add(key)
            ids0 = r['caption']['ids']
            require(len(ids0)<=128 and 2 not in ids0[:-1],'Sequence')
            rows.append(dict(block=i,image=r['image'],sha=key,id=r['image_id'],split=r['split'],
                component=r['component'],ids=ids0))
    counts = Counter(r['split'] for r in rows)
    require(counts==dict(fit=631,calibration=177,validation=148) and len(vocab)==83,'Selection')
    require(not {r['component'] for r in groups(rows,'fit')}&
            {r['component'] for r in groups(rows,'review')},'Components')
    out.mkdir(parents=True)
    save(out/'rows.json',rows)
    save(out/'vocab.json',vocab)
    meta = dict(signature=sig,counts=counts,total=len(rows),vocab=len(vocab),classes=len(set(v['label'] for v in vocab.values())),
                rows=digest(out/'rows.json'),lex=digest(out/'vocab.json'))
    save(out/'prepare.json',meta)
    print(meta)


@torch.no_grad()
def encode(root,s,e,out):
    sig = stamp()
    rows = load(out/'rows.json')
    require(len(rows)<=1100 and digest(out/'rows.json')==load(out/'prepare.json')['rows'],'Rows')
    _,path = paths(root)
    prep = load(path/'preprocessor_config.json')
    t = time.monotonic()
    vis = vision(path)
    net = Presence()
    net.load_state_dict(torch.load(e/'presence.pt',map_location='cpu',weights_only=True))
    net = net.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    avg,std = [torch.tensor(prep['image_'+k],device='cuda') for k in ['mean','std']]
    w = np.array(load(e/'fit.json')['weights'])
    values = []
    for i in range(0,len(rows),32):
        pixels = []
        for r in rows[i:i+32]:
            with Image.open(source(s,r)) as im:
                pixels.append(np.array(square(im.convert('RGB'),prep['image_mean']).resize(
                    (336,336),Image.Resampling.BICUBIC)))
        p = ((torch.from_numpy(np.stack(pixels)).cuda().float()/255.-avg)/std).permute(0,3,1,2)
        z = net(pool(vis(p.contiguous().half()).last_hidden_state).float()).cpu().numpy()
        values.append(z[:,0]*w[0,0]+w[0,1])
    v = np.concatenate(values)
    require(v.shape==(len(rows),80) and np.isfinite(v).all(),'Presence')
    with (out/'scores.npy').open('xb') as f:
        np.save(f,v)
    stats = dict(signature=sig,n=len(rows),time=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
                 scores=digest(out/'scores.npy'))
    save(out/'vision.json',stats)
    print(stats)


def first(ids,vocab,v,threshold):
    for t,token in enumerate(ids):
        item = vocab.get(str(token))
        if item and v[item['idx']]<threshold:
            return t
    return None


def indicators(rows,vocab,values,truth,threshold):
    weak = good = hits = fp = 0
    for r,v in zip(rows,values):
        supported = set(truth[str(r['id'])]['union'])
        for x in r['ids']:
            if str(x) in vocab:
                if vocab[str(x)]['label'] in supported:
                    good+=1
                else:
                    weak+=1
        j = first(r['ids'],vocab,v,threshold)
        if j is not None:
            fp += int(vocab[str(r['ids'][j])]['label'] in supported)
            hits += 1
    return dict(unsupported=weak,supported=good,alarms=hits,correct=hits-fp,false=fp,
                fpr=fp/max(1,good),precision=(hits-fp)/max(1,hits),recall=(hits-fp)/max(1,weak))


def screen(stage,out):
    sig = stamp()
    rows = load(out/'rows.json')
    fit = groups(rows,'fit')
    vocab = load(out/'vocab.json')
    values = np.load(out/'scores.npy')[[i for i,r in enumerate(rows) if r['split']=='fit']]
    labels = load(stage/'labels.json')
    table = {str(t):indicators(fit,vocab,values,labels,t) for t in [-1,-2,-3,-4]}
    candidates = [(a['correct'],-a['false'],int(t)) for t,a in table.items()
        if a['fpr']<=.01 and a['precision']>=.65 and a['correct']>=12]
    best = max(candidates)[2] if candidates else None
    result = dict(signature=sig,table=table,threshold=best,scores=digest(out/'scores.npy'))
    if best is not None:
        result['wrong_image'] = indicators(fit,vocab,np.roll(values,1,axis=0),labels,best)
        result['constant'] = indicators(fit,vocab,np.broadcast_to(np.median(values,axis=0),values.shape),labels,best)
    save(out/'screen.json',result)
    print(result)


if __name__=='__main__':
    {'prepare':prepare,'encode':encode,'screen':screen}[sys.argv[1]](*map(Path,sys.argv[2:]))
