"""Only the fit archive contributes completed words. Online lookup uses one ID."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser
from tokencausal import POOL
from evidence.probe import class_index
from . import load, save, stamp, paths, require, digest, ROWS, SCORES


def learn(rows,tok,parse):
    counts = defaultdict(Counter)
    for row in rows:
        if row['split']!='fit':
            continue
        ids = row['ids']
        pieces = tok.convert_ids_to_tokens(ids)
        for j,x in enumerate(pieces):
            if not x.startswith('▁') or not x[1:].isalpha():
                continue
            word = x[1:]
            for p in pieces[j+1:]:
                if not p.isalpha():
                    break
                word += p
            category = parse(word.lower())[1]
            counts[ids[j]][category[0] if len(category)==1 else None] += 1
    return counts


def lexicon(counts,labels):
    vocab = {}
    for key,c in counts.items():
        n = sum(c.values())
        label,hits = c.most_common(1)[0]
        if label in labels and hits>=2 and hits>=.85*n:
            vocab[str(key)] = dict(idx=labels[label],label=label,hits=hits,n=n)
    return vocab


def run(root,stage,e,old,out):
    sig = stamp()
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
            load(stage/'pool.json')['inputs']['labels.json'],'Labels')
    require(digest(old/'rows.json')==ROWS and digest(old/'scores.npy')==SCORES,'Pool')
    require(digest(e/'study.json')==load(e/'vision.json')['study'],'Study')
    study = load(e/'study.json')
    mapping = class_index(study)
    labels = {v:mapping[int(k)] for k,v in study['categories'].items()}
    rows = load(old/'rows.json')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    counts = learn(rows,tok,parser(root,stage))
    vocab = lexicon(counts,labels)
    scores = np.load(old/'scores.npy')
    truth = load(stage/'labels.json')
    stats = {}
    for threshold in [-3,-2,-1.5,-1,-.5,0,.5,1,2,3]:
        a = Counter()
        for i,r in enumerate(rows):
            if r['split']!='fit':
                continue
            lab = truth[str(r['id'])]
            for t in r['ids']:
                item = vocab.get(str(t))
                if item is None or scores[i,item['idx']]>=threshold:
                    continue
                a['mentions'] += 1
                a['unsupported'] += item['label'] not in lab['union']
                a['instance'] += item['label'] in lab['instances']
        stats[str(threshold)] = dict(a)
    save(out/'lex.json',vocab)
    meta = dict(signature=sig,tokens=len(vocab),classes=len(set(x['idx'] for x in vocab.values())),
                stats=stats,sha=digest(out/'lex.json'))
    save(out/'fit.json',meta)
    print(meta)
    print(' '.join(tok.convert_ids_to_tokens(int(x)) for x in vocab))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
