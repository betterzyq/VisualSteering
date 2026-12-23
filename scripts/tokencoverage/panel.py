"""Select only unexposed training images and encode with the frozen vision head."""
from pathlib import Path
import sys
from stage2_data import image_id
from tokenbench import newpool
from tokenbench.replicate import PANEL
from tokenbeam import load,require,digest
from tokencausal.screen import encode

SIZES = {'fresh':240, 'confirm':320}


def prepare(root,stage,e,old,previous,work,archive,phase):
    require(digest(previous/'rows.json')==PANEL,'Earlier sample')
    require(digest(stage/'labels.json')==load(stage/'pool.json')['inputs']['labels.json'],'All planned IDs')
    history = load(previous/'rows.json')
    if phase=='confirm':
        require(load(work/'fresh/results.json')['passes'],'First stage failed')
        history += load(work/'fresh/rows.json')
    excluded,hashes = newpool.exclusions(root,stage,e)
    excluded.update(map(int,load(stage/'labels.json')))
    excluded.update(image_id(r['image']) for r in history)
    hashes.update(r['sha'] for r in history)
    out = work/phase
    newpool.prepare(root,stage,e,old,out,archive,n=SIZES[phase],seed=122319+int(phase=='confirm'),
                    exclude=(excluded,hashes))
    encode(root,out,e,out)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:8]),sys.argv[8])
