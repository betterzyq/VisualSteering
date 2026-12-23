"""Exclude all previous development rows before drawing any images."""
from pathlib import Path
import sys
import shutil
from stage2_data import image_id
from tokenbeam import load,require,digest

SIZE = 128
RISK = 'e6a6e59a8f4cf30901fdf36429b226f022eda0775ab50b5d66f8877d362ee495'
OLD = '0c6d8516a59175cecef88be3f0192d4ae55d591199e392930d81dd979ce517e4'


def prepare(root,stage,e,old,previous,last,out,archive):
    from tokenbench import newpool
    from tokenbench.replicate import PANEL
    from tokencausal.screen import encode
    require(digest(previous/'rows.json')==PANEL and digest(last/'fresh/rows.json')==OLD and
            digest(last/'risk.json')==RISK,'Prior inputs')
    require(digest(stage/'labels.json')==load(stage/'pool.json')['inputs']['labels.json'],'Planned IDs')
    history = load(previous/'rows.json')+load(last/'fresh/rows.json')
    excluded,hashes = newpool.exclusions(root,stage,e)
    excluded.update(map(int,load(stage/'labels.json')))
    excluded.update(image_id(r['image']) for r in history)
    hashes.update(r['sha'] for r in history)
    folder = out/'train'
    newpool.prepare(root,stage,e,old,folder,archive,n=SIZE,seed=122320,exclude=(excluded,hashes))
    shutil.copyfile(last/'risk.json',out/'risk.json')
    encode(root,folder,e,folder)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
