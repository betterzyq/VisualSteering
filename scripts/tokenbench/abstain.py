"""Count weak source reliability once per fit image, never per repetition."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from tokencausal import POOL
from . import load, save, stamp, require, digest, ROWS, SCORES
from .steer import LEX


def rejected(flags):
    return sorted(int(k) for k,v in flags.items() if (3+sum(v))/(4+len(v))<.6)


def fit(stage,old,out):
    sig = stamp()
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
            load(stage/'pool.json')['inputs']['labels.json'],'Labels')
    require(digest(old/'rows.json')==ROWS and digest(old/'scores.npy')==SCORES and
            digest(out/'lex.json')==LEX,'Inputs')
    v = load(out/'lex.json')
    e = np.load(old/'scores.npy')
    labels = load(stage/'labels.json')
    flags = defaultdict(list)
    for i,r in enumerate(load(old/'rows.json')):
        if r['split']!='fit':
            continue
        for k in set(map(str,r['ids'])) & v.keys():
            if e[i,v[k]['idx']] < -1:
                flags[k].append(int(v[k]['label'] not in labels[str(r['id'])]['union']))
    save(out/'abstain.json',dict(signature=sig,ids=rejected(flags),counts={
         k:[len(v),sum(v)] for k,v in flags.items()}))
    print(rejected(flags))


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
