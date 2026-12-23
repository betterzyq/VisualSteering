"""Select a new train-only panel before computing any predictions."""
import hashlib
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile
from stage2_data import image_id
from tokencausal import FIT, POOL, REVISION
from tokencausal.screen import encode
from . import load, save, stamp, paths, require, digest, source
from .steer import LEX

N = 120
SEED = 1221


def annotation(root,stage,name):
    require(name in ('instances','captions') and digest(stage/'pool.json')==POOL,'Train-only')
    file = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    with ZipFile(file) as z:
        return json.loads(z.read(f'annotations/{name}_train2014.json'))


def exclusions(root,stage,e):
    src,_ = paths(root)
    study = load(e/'study.json')
    names = {r['image'] for r in study['items']}
    hashes = set(load(e/'hashes.json')) | set(study['exclude']) | set(load(stage/'excluded.json'))
    for group in ['fresh','second']:
        for r in load(e/group/'queries.json'):
            names.add(r['image'])
            hashes.add(r['sha'])
    previous = [src,stage.parent/'stage9',stage.parent/'data9-smoke',stage.parent/'s10-smoke/1']
    previous.extend(stage/str(i) for i in range(1,6))
    for parent in previous:
        for name,item in load(parent/'images.json').items():
            if name.startswith('train2014/'):
                names.add(name)
                hashes.add(item['sha256'])
    revis = root/'visualsteering-upstream/Revis/data/coco_pope_calibration_merged.jsonl'
    ids = {image_id(json.loads(line)['image']) for line in revis.read_text().splitlines() if line}
    ids.update(image_id(n) for n in names)
    return ids,hashes


def prepare(root,stage,e,old,out,archive,*,n=N,seed=SEED,exclude=None):
    sig = stamp()
    require(digest(stage/'pool.json')==POOL and digest(e/'fit.json')==FIT and digest(old/'lex.json')==LEX,'Fit')
    require(digest(e/'study.json')==load(e/'vision.json')['study'] and
            digest(e/'presence.pt')==load(e/'fit.json')['model'],'Detector')
    require(digest(root/'DATA/coco2014-annotations/annotations_trainval2014.zip')==
            load(stage/'pool.json')['scorer']['annotations_archive_sha256'],'Annotations')
    spec = load(stage/'1/run.json')['model']['model']
    require(spec['revision']==REVISION,'Model revision')
    for f,sha in spec['shards'].items():
        require(digest(paths(root)[1]/f)==sha,'Shard')
    excluded,hashes = exclusions(root,stage,e) if exclude is None else exclude
    raw = annotation(root,stage,'instances')
    names = {a['id']:'train2014/'+a['file_name'] for a in raw['images']}
    pool = sorted({a['image_id'] for a in raw['annotations']}-excluded)
    del raw
    random.Random(seed).shuffle(pool)
    require(archive.name=='train2014.zip','Training images')
    (out/'1/images/train2014').mkdir(parents=True)
    rows = []
    before = len(hashes)
    with ZipFile(archive) as z:
        for key in pool:
            name = names[key]
            require(name.startswith('train2014/COCO_train2014_') and image_id(name)==key,'Image id')
            data = z.read(name)
            sha = hashlib.sha256(data).hexdigest()
            if sha in hashes:
                continue
            row = dict(sha=sha,image=name,block=1,idx=len(rows))
            with source(out,row).open('xb') as f:
                f.write(data)
            rows.append(row)
            hashes.add(sha)
            if len(rows)==n:
                break
    require(len(rows)==n and len(hashes)==before+n,'Overlap')
    save(out/'rows.json',rows)
    meta = dict(signature=sig,rows=digest(out/'rows.json'),excluded_ids=len(excluded),excluded_hashes=before,
                candidates=len(pool),n=n,seed=seed,model=REVISION,lex=LEX,detector=FIT)
    save(out/'prepare.json',meta)
    print(meta,flush=True)


if __name__=='__main__':
    root,stage,e,old,out,archive = map(Path,sys.argv[1:])
    prepare(root,stage,e,old,out,archive)
    encode(root,out,e,out)
