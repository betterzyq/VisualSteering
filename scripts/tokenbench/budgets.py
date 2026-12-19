"""Post hoc prefix sensitivity, never an online stopping rule."""
import csv
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser, caption, totals
from tokencausal import POOL
from . import paths, digest, require, load, ROWS, MANIFEST
from .score import read, PRIMARY


def run(root,stage,old,out):
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
            load(stage/'pool.json')['inputs']['labels.json'],'Training references')
    require(digest(old/'rows.json')==ROWS and digest(old/'live-input.json')==MANIFEST,'Inputs')
    labels = load(stage/'labels.json')
    rows = load(old/'rows.json')
    info = [rows[r['idx']] for r in load(old/'live-input.json')['images']]
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    parse = parser(root,stage)
    streams = {n:read(out/n)[0] for n in PRIMARY}
    keys = ['chair_i','chair_s','recall','tokens','words','mentions','h','true','bad_images']
    with (out/'budgets.csv').open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['prefix','arm']+keys)
        for stop in range(16,129,16):
            for n,stream in streams.items():
                m = totals(np.stack([caption(r['ids'][:stop],labels[str(q['id'])],tok,parse)[0]
                                      for r,q in zip(stream,info)]))
                writer.writerow([stop,n]+[m[k] for k in keys])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
