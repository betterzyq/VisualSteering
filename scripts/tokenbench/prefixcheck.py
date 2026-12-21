"""Fit-only diagnostic of one preceding token as an ambiguity cue."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import sys
from transformers import AutoTokenizer
from tokencausal.measure import parser
from . import ROWS,load,save,require,digest,paths
from .fit import lexicon


def occurrences(rows,tok,parse):
    for r in rows:
        if r['split']!='fit':
            continue
        pieces = tok.convert_ids_to_tokens(r['ids'])
        for i,x in enumerate(pieces):
            if not x.startswith('▁') or not x[1:].isalpha():
                continue
            w = x[1:]
            for y in pieces[i+1:]:
                if not y.isalpha():
                    break
                w+=y
            c = parse(w.lower())[1]
            yield (r['component'],r['ids'][i-1] if i else -1,r['ids'][i],c[0] if len(c)==1 else None)


def crossfit(samples,labels):
    groups = sorted(set(x[0] for x in samples))
    random.Random(1221).shuffle(groups)
    assignment = {k:j%5 for j,k in enumerate(groups)}
    counts = Counter()
    for fold in range(5):
        raw,ctx = defaultdict(Counter),defaultdict(Counter)
        for comp,prev,t,c in samples:
            if assignment[comp]!=fold:
                raw[t][c]+=1
                ctx[(prev,t)][c]+=1
        main = lexicon(raw,labels)
        extra = lexicon(ctx,labels)
        for comp,prev,t,c in samples:
            if assignment[comp]!=fold:
                continue
            counts['category_pieces']+=int(c in labels)
            entry = main.get(str(t))
            kind = 'plain'
            if entry is None:
                entry = extra.get(str((prev,t)))
                kind = 'additional'
            if entry:
                counts[kind+'_matched']+=1
                counts[kind+'_correct']+=int(entry['label']==c)
    return dict(counts)


def run(root,stage,old,out):
    require(digest(old/'rows.json')==ROWS,'Fit')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    parse = parser(root,stage)
    labels = {k:i for i,k in enumerate(sorted(set(parse.__wrapped__.__self__.inverse_synonym_dict.values())))}
    samples = list(occurrences(load(old/'rows.json'),tok,parse))
    result = crossfit(samples,labels)
    for name in ('truck','handbag','vase','car'):
        t = tok.encode(name,add_special_tokens=False)[0]
        c = Counter(x[-1] for x in samples if x[2]==t)
        result[name] = dict(n=sum(c.values()),matched=c[name])
    save(out/'prefixcheck.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
