"""Build one DeCo cache from the complete COCO 2014 annotations for the official CLI."""
from contextlib import redirect_stdout
import os
from pathlib import Path
import pickle
import sys
from zipfile import ZipFile
from tokenbeam.deco import engine,DECO,WRAPPER
from tokencausal import POOL
from tokencausal.measure import parser
from .prepare import check,digest,load,dump


def build(root,prior,out,stage):
    archive = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    check(digest(stage/'pool.json')==POOL and digest(archive)==
          load(stage/'pool.json')['scorer']['annotations_archive_sha256'],'Annotations')
    parser(root,stage)
    mod,cls = engine(root,prior/'external')
    tmp = out/'scoring'
    tmp.mkdir()
    with ZipFile(archive) as z:
        for task in ('instances','captions'):
            for split in ('train','val'):
                z.extract(f'annotations/{task}_{split}2014.json',tmp)
    print('Annotations ready',flush=True)
    with open(os.devnull,'w') as silent,redirect_stdout(silent):
        scorer = mod.build_chair_evaluator(cls,str(tmp/'annotations'),None)
    cache = tmp/'chair.pkl'
    with cache.open('xb') as f:
        pickle.dump(scorer,f)
    dump(tmp/'receipt.json',dict(annotations=digest(archive),deco=DECO,wrapper=WRAPPER,
                                 cache=digest(cache),images=len(scorer.imid_to_objects)))
    print('Complete',len(scorer.imid_to_objects),flush=True)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
