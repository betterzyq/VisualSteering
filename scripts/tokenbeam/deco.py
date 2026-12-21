"""Re-score exactly the saved generations through HulluEdit's DeCo interface."""
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import importlib.util
import json
import os
import sys
import nltk
import numpy as np
from transformers import AutoTokenizer
from stage2_data import image_id
from tokencausal import POOL
from tokencausal.measure import paired,parser
from . import paths,require,digest,save,load,ARMS
from .run import ORDER
from .score import records

DECO = '162c462c9058c6ac91ca134ce8dbde215218b87ff67cc0fadc88de60e5991d14'
WRAPPER = '2f06e33983d49c09e1dc9f14f634fc5d9f138995f4bf79b14331b75df7331421'
PACKAGES = {
    'corpora/wordnet.zip':'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59',
    'taggers/averaged_perceptron_tagger_eng.zip':'6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b'
}


def engine(root,external):
    script = root/'visualsteering-upstream/HulluEdit/hulluedit/eval/eval_chair.py'
    data = external/'verified'
    require(digest(script)==WRAPPER and digest(external/'chair.py')==DECO,'Scorers')
    for name,sha in PACKAGES.items():
        require(digest(data/name)==sha,'NLTK')
    with ZipFile(data/'taggers/averaged_perceptron_tagger_eng.zip') as z:
        for k in z.namelist():
            if k.endswith('.json'):
                require(z.read(k)==(data/'taggers'/k).read_bytes(),'Tagger')
    nltk.data.path[:] = [str(data),str(root/'visualsteering-upstream/Revis/utils')]
    spec = importlib.util.spec_from_file_location('hullu_eval',script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = mod.load_chair_class(str(external))
    require(digest(Path(sys.modules[cls.__module__].__file__))==DECO,'DeCo origin')
    return mod,cls


def restrict(root,stage,folder,keys):
    # CHAIR builds a separate dictionary per image. Keep every annotation of those IDs.
    archive = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    require(digest(stage/'pool.json')==POOL and
            digest(archive)==load(stage/'pool.json')['scorer']['annotations_archive_sha256'],'COCO')
    with ZipFile(archive) as z:
        for task in ['captions','instances']:
            source = task+'_val2014.json'
            data = json.loads(z.read('annotations/'+source))
            data['images'] = [a for a in data['images'] if a['id'] in keys]
            data['annotations'] = [a for a in data['annotations'] if a['image_id'] in keys]
            require(len(data['images'])==len(keys),'Images')
            save(folder/source,data)
            # DeCo requires train metadata even on a val-only panel.
            save(folder/(task+'_train2014.json'),dict(data,images=[],annotations=[]))
            del data


def counts(row):
    gt = set(row['mscoco_gt_words'])
    words = row['mscoco_generated_words']
    h = len(row['mscoco_hallucinated_words'])
    require(h==sum(w not in gt for w in words),'Reference count')
    return [h,len(words),int(h>0),1,len(gt & set(words)),len(gt),len(row['words']),0,0,0,0]


def aggregate(table):
    h,n,s,m,k,g,w = table.sum(0)[:7].tolist()
    return dict(CHAIRi=h/n,CHAIRs=s/m,Recall=k/g,Len=.01*w/m)


def report(table,mask):
    data = {k:v[mask] for k,v in table.items()}
    pairs = [('tilt',k) for k in data if k!='tilt']
    boot = paired(data,np.arange(mask.sum()),pairs=pairs)
    return dict(n=int(mask.sum()),arms={k:aggregate(v) for k,v in data.items()},
                paired={k:{m:d[m] for m in ('chair_i','chair_s','recall')} for k,d in boot.items()})


def evaluate(root,stage,out,phase):
    folders = [out/'pilot'] if phase=='pilot' else [out/'pilot',out/'extension']
    rows = [r for f in folders for r in load(f/'rows.json')]
    keys = [image_id(r['image']) for r in rows]
    n = len(rows)
    require(phase in ['pilot','combined'] and n==(100 if phase=='pilot' else 500)
            and len(set(keys))==n and digest(out/'sampling.json')==ORDER
            and [r['image'] for r in rows]==load(out/'sampling.json')[:n],'Panel')
    path = root/'outputs/visualsteering/stage6-shared/chair/manifest.jsonl'
    old = {json.loads(line)['image_sha256'] for line in path.read_text().splitlines()}
    fresh = np.array([r['sha'] not in old for r in rows])
    parser(root,stage)  # checks the pinned tokenizer data
    mod,cls = engine(root,out/'external')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    table = {}
    with TemporaryDirectory(dir=out) as t,open(os.devnull,'w') as silent:
        folder = Path(t)
        restrict(root,stage,folder,set(keys))
        with redirect_stdout(silent):
            scorer = mod.build_chair_evaluator(cls,str(folder),set(keys))
        for arm in ARMS:
            seqs = [x for f in folders for x in records(f,arm)[0]]
            file = folder/(arm+'.jsonl')
            with file.open('x') as stream:
                for k,ids in zip(keys,seqs):
                    cap = tok.decode(ids,skip_special_tokens=True).strip()
                    print(json.dumps(dict(image_id=k,caption=cap)),file=stream)
            with redirect_stderr(silent):
                result = scorer.compute_chair(str(file),'image_id','caption')
            require([r['image_id'] for r in result['sentences']]==keys,'Order')
            table[arm] = np.array([counts(r) for r in result['sentences']])
            scores = aggregate(table[arm])
            require(scores==result['overall_metrics'],'DeCo totals')
            print(arm,*[round(100*v,2) for v in scores.values()],flush=True)
    ans = {phase:report(table,np.ones(n,bool)), 'without_stage6':report(table,fresh),
           'deco':DECO,'hulluedit':WRAPPER,'nltk':nltk.__version__}
    if phase=='combined':
        ans['remaining'] = report(table,np.arange(n)>=100)
        ans['remaining_without_stage6'] = report(table,(np.arange(n)>=100)&fresh)
        require(report(table,np.arange(n)<100)==load(out/'pilot/deco.json')['pilot'],'Pilot changed')
    return ans


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    phase = sys.argv[4]
    dest = out/phase/'deco.json'
    result = evaluate(root,stage,out,phase)
    if sys.argv[5]=='check':
        require(result==load(dest),'Recompute')
    else:
        save(dest,result)
