"""Audit visibility on the calibration split only, outside the inference pipeline."""
from collections import Counter
from pathlib import Path
import json
import sys
from zipfile import ZipFile
import numpy as np
from last31.cache import verify_model
from tokenrisk.policy import Pool
from . import C,ROOT,GROUPS,YES,paths,save,load,stamp,require,digest


def retained(box,w,h):
    x,y,bw,bh = box
    left,top = max(w-h,0)/2,max(h-w,0)/2
    dx = max(0,min(x+bw,w-left)-max(x,left))
    dy = max(0,min(y+bh,h-top)-max(y,top))
    return dx*dy/(bw*bh)


def visibility(root,rows,inv):
    file = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    require(digest(file)==load(ROOT/'configs/stage2.json')['sources']['coco_annotations_sha256'],'Annotations')
    with ZipFile(file) as f:
        ann = json.loads(f.read('annotations/instances_train2014.json'))
    sizes = {i['id']:(i['width'],i['height']) for i in ann['images']}
    names = {i['id']:i['name'] for i in ann['categories']}
    targets = {(inv[r['image']]['image_id'],r['text']):r['token']==YES for r in rows if r['truth']=='yes'}
    best = {}
    for a in ann['annotations']:
        idx = a['image_id']
        key = idx,'Is there a '+names[a['category_id']]+' in the image?'
        if key in targets and a['area']>0 and not a['iscrowd']:
            best[key] = max(best.get(key,0),retained(a['bbox'],*sizes[idx]))
    require(len(best)==len(targets)==300,'Training labels')
    return {label:dict(n=len(r),outside=sum(x==0 for x in r),under_half=sum(x<.5 for x in r),
                       full=sum(x>=.999999 for x in r))
            for label,flag in [('TP',True),('FN',False)] for r in [[v for k,v in best.items() if targets[k]==flag]]}


def prepare(root,previous,out):
    sig = stamp()
    out.mkdir(parents=True)
    require(digest(previous/'audit.json')==C['prior'],'Old audit')
    for p,sha in zip(('calibration','review'),C['prior_receipts']):
        require(digest(previous/p/'finished.json')==sha,'Old receipt')
    src,model = paths(root)
    inv = load(src/'images.json')
    stats,images,ids = {},set(),set()
    for group in GROUPS:
        t = Pool(previous,group)
        rows = load(previous/(group+'.json'))
        mapping = {}
        for r in rows:
            sha = r['sha']
            if sha not in mapping:
                key = inv[r['image']]['image_id']
                require(sha not in images and key not in ids and digest(src/'images'/r['image'])==sha,'Image')
                ids.add(key)
                mapping[sha] = key
        images.update(mapping)
        old = load(previous/(group+'-report.json'))
        for name in ['top44','random44']:
            require(t.metric(t.changes[name])==old['fixed'][name],'Prior metrics')
        keep = {str(r['index']):[k for k in ['top44','random44'] if t.changes[k][i]]
                for i,r in enumerate(rows)}
        save(out/(group+'-recheck.json'),keep)
        stats[group] = dict(images=len(mapping),n=len(rows),recheck=sum(bool(k) for k in keep.values()),
                            local=t.metric(t.changes['top44'])['net'],sha=digest(previous/(group+'.json')),
                            calls=digest(out/(group+'-recheck.json')))
    require(len(images)==len(ids)==700,'Group size')
    geo = visibility(root,load(previous/'calibration.json'),inv)
    print(stats,geo,flush=True)
    verify_model(src,model)
    save(out/'audit.json',dict(signature=sig,groups=stats,calibration_visibility=geo,unique_images=len(images)))


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
