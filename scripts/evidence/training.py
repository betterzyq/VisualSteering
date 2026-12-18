"""Training-only weak supervision. Never opens a validation annotation or image."""
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import random
import sys
import json
from stage2_data import image_id,make_questions
from . import paths,ROOT,load,save,stamp,require,digest,GROUPS

N,M,R = 24576,2048,800
SEED = 1220


def make(root,prior,out,reserve=False):
    sig = stamp()
    src,_ = paths(root)
    ann = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    revis = root/'visualsteering-upstream/Revis/data/coco_pope_calibration_merged.jsonl'
    hashes = load(ROOT/'configs/stage2.json')['sources']
    require(digest(ann)==hashes['coco_annotations_sha256'] and
            digest(revis)==hashes['revis_calibration_sha256'],'Data sources')
    with ZipFile(ann) as z:
        data = json.loads(z.read('annotations/instances_train2014.json'))
    categories = {a['id']:a['name'] for a in data['categories']}
    names = {a['id']:a['file_name'] for a in data['images']}
    present,positive = defaultdict(set),defaultdict(set)
    for a in data['annotations']:
        idx,k = a['image_id'],a['category_id']
        present[idx].add(k)
        if a['area']>0 and not a['iscrowd']:
            positive[idx].add(k)
    del data
    inv = {k:v for k,v in load(src/'images.json').items() if k.startswith('train2014/')}
    banned = {v['image_id'] for v in inv.values()}
    require(len(banned)==800,'Archive')
    banned.update(image_id(json.loads(r)['image']) for r in revis.read_text().splitlines() if r)
    rng = random.Random(SEED)
    ids = rng.sample(sorted(set(positive)-banned),N+M+R)
    require(len(set(ids))==len(ids) and not banned.intersection(ids),'Split')
    counts,context = Counter(),defaultdict(Counter)
    for i in ids[:N+M]:
        counts.update(present[i])
        for k in present[i]:
            context[k].update(present[i]-{k})
    def qa(label,keys):
        return make_questions(label,keys,names,categories,present,positive,context,counts,rng,8)
    items = []
    for i in ids[:N+M]:
        items.append(dict(image='train2014/'+names[i],labels=sorted(present[i])))
    check = qa('scale',ids[N:N+M])
    if reserve:
        obj = load(out/'study.json')
        require(obj['items'][:N+M]==items and obj['check']==check and obj['reserved']==ids[N+M:],'Partition')
        if reserve=='rank':
            pool = sorted(set(positive)-banned-set(ids))
            rng = random.Random(1222)
            return qa('rank',rng.sample(pool,R))
        return qa('fresh',ids[N+M:])
    seen = set()
    for group in GROUPS:
        for row in load(prior/(group+'.json')):
            if row['image'] not in seen:
                items.append(dict(image=row['image'],sha=row['sha']))
                seen.add(row['image'])
    require(len(seen)==700 and seen<=inv.keys(),'Old pool')
    save(out/'study.json',dict(signature=sig,categories=categories,items=items,check=check,
        exclude=[v['sha256'] for v in inv.values()],seed=SEED,reserved=ids[N+M:]))
    print(len(items),len(check),digest(out/'study.json'))


if __name__=='__main__':
    make(*map(Path,sys.argv[1:]))
