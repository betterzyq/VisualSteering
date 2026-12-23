"""Prepare links to checked validation images without changing the upstream tree."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
import yaml

UPSTREAM = '6bc38b2a89dcae5be5681b949bf2b1272ad291d4'
PANEL = 'f71ac5c59c7a9002e5cb0a538a047abc41296e6dff81b6fb060db199c6bdaf4a'


def check(condition,what):
    if not condition:
        raise ValueError(what)


def load(p):
    return json.loads(p.read_text())


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as source:
        for chunk in iter(lambda:source.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,sort_keys=True)
        f.write('\n')


def verify(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    check(git('rev-parse','HEAD')==UPSTREAM and not git('status','--porcelain'),'HulluEdit source')


def setup(root,prior,out,repo):
    verify(repo)
    arch = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    old = root/'outputs/visualsteering/stage6-hulluedit'
    model = root/'models/llava-v1.5-7b'
    digest_info = load(old/'native-model-digests.json')
    check(all([p.stat().st_size,p.stat().st_mtime_ns]==digest_info['stats'][name]
              for name in digest_info['stats'] for p in [model/name]),'Weights')
    check(digest(prior/'sampling.json')==PANEL,'Image order')
    data = out/'DATA'
    (data/'val2014').mkdir(parents=True)
    (data/'annotations').mkdir()
    with ZipFile(arch) as z:
        z.extract('annotations/captions_val2014.json',data)
    names = []
    for phase in ['pilot','extension']:
        p = prior/phase
        check(digest(p/'rows.json')==load(p/'prepare.json')['rows'],'Panel files')
        for r in load(p/'rows.json'):
            name = r['image']
            src = p/'1/images'/name
            check(Path(name).parent==Path('val2014') and digest(src)==r['sha'],'Image')
            (data/name).symlink_to(src)
            names.append(name)
    check(names==load(prior/'sampling.json') and len(set(names))==500,'Identical panel')
    config = repo/'configs/chair_llava15_7b_nullu.yaml'
    cfg = yaml.safe_load(config.read_text())
    cfg.update(model_name=str(model),coco_root=str(data),output_dir=str(out))
    (out/'paths.yaml').write_text(yaml.safe_dump(cfg))
    from hulluedit.datasets.chair_dataset import build_chair_dataset
    items = build_chair_dataset(split=cfg['split'],data_root=str(data),sampling=cfg['sampling'],
                                num_samples=cfg['num_samples'],seed=cfg['seed'])
    check([str(data/name) for name in names]==[i['image_path'] for i in items],'COCO API order')
    dump(out/'setup.json',dict(source=UPSTREAM,config=digest(config),panel=PANEL,n=len(names),
        weights=digest_info['sha256'],paths=digest(out/'paths.yaml'),generator=digest(repo/'hulluedit/eval/generate_chair_captions.py')))


if __name__=='__main__':
    setup(*map(Path,sys.argv[1:]))
