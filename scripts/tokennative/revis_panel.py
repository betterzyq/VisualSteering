"""Fixed new CHAIR panel for a separate REVIS protocol."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile
from .prepare import check,load,digest,dump,PANEL

REVIS = '75f4d29d402d4c1c4dbb2c69e88e3aa50cd0c9cc'


def verify_revis(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    check(git('rev-parse','HEAD')==REVIS and not git('status','--porcelain'),'REVIS source')
    check(digest(repo/'vector/llava15_none_image.pt')==
          'c130a713856860fdb1f8f1819dff253f84445c4629172502670bd3395905fd4b','REVIS vector')


def prepare(root,prior,out,archive):
    repo = root/'visualsteering-upstream/Revis'
    verify_revis(repo)
    check(digest(prior/'sampling.json')==PANEL,'Earlier sampling')
    old = root/'outputs/visualsteering'
    stage = old/'stage2-coco-llava'
    earlier = load(stage/'images.json')
    blocked = set(earlier)|set(load(prior/'sampling.json'))
    seen = {v['sha256'] for v in earlier.values()}
    for f in [old/'stage6-shared/chair/manifest.jsonl',stage/'manifests/pope-test.jsonl']:
        for line in f.read_text().splitlines():
            row = json.loads(line)
            blocked.add(row['image'])
            if 'image_sha256' in row:
                seen.add(row['image_sha256'])
    for part in ['pilot','extension']:
        seen.update(r['sha'] for r in load(prior/part/'rows.json'))
    e = old/'consistent-evidence/r20261219-01'
    seen.update(load(e/'hashes.json'))
    seen.update(load(e/'study.json')['exclude'])
    paths = ['val2014/'+r['file_name'] for r in load(out/'DATA/annotations/captions_val2014.json')['images']]
    check(len(paths)==len(set(paths))==40504,'Validation split')
    pool = [x for x in paths if x not in blocked]
    sample = random.Random(1223).sample(pool,100)
    work = out/'revis'
    (work/'1/images/val2014').mkdir(parents=True)
    rows = []
    with ZipFile(archive) as z, (work/'questions.jsonl').open('x') as q:
        for j,x in enumerate(sample):
            check(Path(x).parent==Path('val2014') and x.startswith('val2014/COCO_val2014_'),'Image name')
            data = z.read(x)
            sha = hashlib.sha256(data).hexdigest()
            check(sha not in seen,'Duplicate content')
            seen.add(sha)
            with (work/'1/images'/x).open('xb') as f:
                f.write(data)
            rows.append(dict(idx=j,block=1,image=x,sha=sha))
            print(json.dumps(dict(image=x,image_id=int(Path(x).stem.split('_')[-1]))),file=q)
    dump(work/'rows.json',rows)
    receipt = dict(rows=digest(work/'rows.json'),questions=digest(work/'questions.jsonl'),
                   n=len(rows),pool=len(pool),seed=1223,source=REVIS)
    dump(work/'prepare.json',receipt)
    print(receipt)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
