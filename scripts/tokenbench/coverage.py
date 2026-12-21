"""Post hoc class coverage on two panels. Never imported during generation."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser
from . import digest,load,save,paths,require,SCORES,ROWS,MANIFEST
from .score import read
from .steer import LEX
from .replicate import N,PANEL,SCORE


def classify(label,by_class,ev,appeared):
    if label not in by_class:
        return 'class_unmapped'
    if ev[by_class[label]]>=-1:
        return 'not_weak'
    return 'weak_with_id' if label in appeared else 'weak_without_id'


def turnover(before,after):
    removed,added = Counter(),Counter()
    for a,b in zip(before,after):
        for (label,kind),n in a.items():
            removed[kind]+=max(0,n-sum(m for (k,_),m in b.items() if k==label))
        for (label,kind),n in b.items():
            added[kind]+=max(0,n-sum(m for (k,_),m in a.items() if k==label))
    return dict(removed=dict(removed),added=dict(added))


def counts(stream,refs,ev,vocab,tok,parse):
    by_class = {v['label']:v['idx'] for v in vocab.values()}
    stats,images = Counter(),[]
    for r,q,s in zip(stream,refs,ev):
        appeared = {vocab[str(k)]['label'] for k in r['ids'] if str(k) in vocab}
        text = tok.decode(r['ids'],skip_special_tokens=True).strip()
        image = Counter()
        for c in parse(text)[1]:
            if c not in q['union']:
                kind = classify(c,by_class,s,appeared)
                stats[kind]+=1
                image[c,kind]+=1
        images.append(image)
    return dict(stats),images


def run(root,stage,old,bench,out):
    require(digest(old/'scores.npy')==SCORES and digest(old/'rows.json')==ROWS and
            digest(old/'live-input.json')==MANIFEST and digest(bench/'lex.json')==LEX and
            digest(out/'scores.npy')==SCORE and digest(out/'rows.json')==PANEL,'Sources')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    vocab = load(bench/'lex.json')
    refs = load(stage/'labels.json')
    allrows = load(old/'rows.json')
    idx = [r['idx'] for r in load(old/'live-input.json')['images']]
    original = [refs[str(allrows[i]['id'])] for i in idx]
    result = {}
    for key,folder,n,sha,items,ev in [
        ('review',bench,325,MANIFEST,original,np.load(old/'scores.npy')[idx]),
        ('repeat',out,N,PANEL,load(out/'references.json')['items'],np.load(out/'scores.npy'))]:
        result[key],images = {},{}
        for name in ('base','sphere'):
            stream,_ = read(folder/name,n=n,manifest=sha)
            require(len(stream)==len(items)==len(ev)==n,'Alignment')
            result[key][name],images[name] = counts(stream,items,ev,vocab,tok,parse)
        result[key]['turnover'] = turnover(images['base'],images['sphere'])
    save(out/'class-shifts.json',result)
    print(result)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
