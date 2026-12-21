"""Post-hoc error counts only. Never used by generation or gate selection."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser
from evidence.probe import class_index
from . import load,save,require,paths,digest
from .score import records,references


def analyze(root,stage,e,out):
    study = load(e/'study.json')
    require(digest(e/'study.json')==load(e/'vision.json')['study'],'Category order')
    keys = class_index(study)
    index = {v:keys[int(k)] for k,v in study['categories'].items()}
    vocab = {x['idx'] for x in load(out/'lex.json').values()}
    for v in load(out/'context.json').values():
        vocab.update(v.values())
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    fs = [out/'pilot',out/'extension']
    for f in fs:
        require(digest(f/'scores.npy')==load(f/'vision.json')['scores'],'Scores')
    ev = np.concatenate([np.load(f/'scores.npy') for f in fs])
    refs = references(root,stage,[r for f in fs for r in load(f/'rows.json')],parse)
    result = {'class_count':len(vocab)}
    miss = {}
    def group(counter):
        agg = Counter()
        for (i,c),n in counter.items():
            k = index[c]
            agg['total']+=n
            agg['outside' if k not in vocab else 'weak' if ev[i,k]<-1 else 'not_weak']+=n
            if ev[i,k]>=3:
                agg['high_score']+=n
        return dict(agg)
    official = load(out/'combined/results.json')
    for name in ('base','tilt','hullu','revis'):
        seq = [s for f in fs for s in records(f,name)[0]]
        miss[name] = Counter((i,c) for i,ids in enumerate(seq)
                  for c in parse(tok.decode(ids,skip_special_tokens=True).strip())[1]
                  if c not in refs[i]['union'])
        result[name] = group(miss[name])
        require(official['arms'][name]['h']==result[name]['total'],'Complete observed errors')
    for a,b in [('tilt','base'),('hullu','base'),('hullu','tilt'),('tilt','hullu')]:
        result[a+'_only_vs_'+b] = group(miss[a]-miss[b])
    def ids(k):
        return {i for i,c in miss[k]}
    base = ids('base')
    t,h = ids('tilt'),ids('hullu')
    result['images'] = dict(base_bad=len(base),both_fixed=len(base-t-h),neither_fixed=len(base&t&h),
        only_tilt_fixed=len((base-t)&h),only_hullu_fixed=len((base-h)&t),
        both_spoiled=len((t&h)-base),only_tilt_spoiled=len(t-h-base),only_hullu_spoiled=len(h-t-base))
    return result


if __name__=='__main__':
    root,stage,e,out = map(Path,sys.argv[1:5])
    result = analyze(root,stage,e,out)
    file = out/'combined/errors.json'
    if sys.argv[5]=='check':
        require(load(file)==result,'Recompute')
    else:
        save(file,result)
    print(result)
