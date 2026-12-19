"""First-divergence checks. Completion and ground truth are for evaluation only."""
from collections import Counter
from pathlib import Path
import sys
from transformers import AutoTokenizer
from tokencausal.measure import parser
from tokencausal import POOL
from . import paths, digest, require, load, save, ROWS, MANIFEST
from .score import read
from .steer import LEX


def word(tok,ids,t):
    pieces = tok.convert_ids_to_tokens(ids[t:])
    text = pieces[0].lstrip('▁')
    for p in pieces[1:]:
        if not p.isalpha():
            break
        text += p
    return text.lower()


def run(root,stage,old,out):
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
            load(stage/'pool.json')['inputs']['labels.json'],'Training references')
    require(digest(old/'rows.json')==ROWS and digest(old/'live-input.json')==MANIFEST and
            digest(out/'lex.json')==LEX,'Inputs')
    labels = load(stage/'labels.json')
    rows = load(old/'rows.json')
    info = [rows[r['idx']] for r in load(old/'live-input.json')['images']]
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    lex = load(out/'lex.json')
    parse = parser(root,stage)
    result = {}
    for name,parent in [('sphere','base'),('selective','base'),('transfer','revis')]:
        a,_ = read(out/parent)
        b,_ = read(out/name)
        counter = Counter()
        for src,dst,r in zip(a,b,info):
            ref = labels[str(r['id'])]
            before,after = src['ids'],dst['ids']
            event = next((e for e in dst['events'] if e['status']=='ok'),None)
            if not event:
                require(before==after,'Unexplained divergence')
                counter['identical']+=1
                continue
            t = event['t']
            require(before[:t]==after[:t] and before[t]==event['group'][1] and
                    after[t]==event['group'][0]!=before[t],'Common prefix')
            left,right = [parse(tok.decode(seq,skip_special_tokens=True))[1] for seq in [before,after]]
            change = sum(x not in ref['union'] for x in left)-sum(x not in ref['union'] for x in right)
            kind = 'restore' if event['rescue'] else 'weak'
            counter[kind]+=1
            counter[kind+'_net_h_removed']+=change
            if event['rescue']:
                k = lex[str(after[t])]['label']
                counter['restore_hits_instance'] += int(k in ref['instances'] and k in right)
            else:
                k = lex[str(before[t])]['label']
                counter['source_word_match'] += int(k in parse(word(tok,before,t))[1])
                counter['source_category_in_caption'] += int(k in left)
                counter['source_unverified_in_caption'] += int(k in left and k not in ref['union'])
                counter['source_supported_in_caption'] += int(k in left and k in ref['union'])
                counter['source_category_removed'] += int(k in left and k not in right)
        result[name] = dict(counter)
    save(out/'audit.json',result)
    print(result)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
