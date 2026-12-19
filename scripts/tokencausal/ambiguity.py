"""Single-token abstention on already observed paired branches, fit labels only."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from . import digest,load,save,stamp,groups,paths,require
from .measure import paired,parser,caption,totals
from .boundary import end


def reject(used,fragments):
    return {t for t,n in used.items() if n>=3 and 2*fragments[t]>n}


def pairs(out,g):
    work = out/g
    receipt = load(work/'finished.json')
    for key,sha in sorted(receipt['files'].items()):
        require(digest(work/key)==sha,'Trial')
        row = load(work/key)
        if g=='live':
            yield from ((r['base'],r['one'],r['events'][0]['t'] if r['events'] and r['events'][0]['status']=='ok' else None) for r in row)
        elif row['status']=='ok':
            yield int(key.split('.')[0]),(row['clean'],row['activation'],row['pos'])


def token_at_change(old,new):
    return next((i for i,(x,y) in enumerate(zip(old,new)) if x!=y),None)


def run(root,stage,out):
    sig = stamp()
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    used,fragments = Counter(),Counter()
    for _,(old,new,p) in pairs(out,'fit'):
        require(p==token_at_change(old,new),'Logged position')
        used[old[p]]+=1
        fragments[old[p]]+=int(end(tok.convert_ids_to_tokens(old),p) is False)
    rejected = reject(used,fragments)
    parse = parser(root,stage)
    truth = load(stage/'labels.json')
    rows = groups(load(out/'rows.json'),'review')
    report = dict(signature=sig,training=dict(tokens=len(used),rejected=len(rejected),
                  excluded=sum(used[k] for k in rejected),excluded_fragments=sum(fragments[k] for k in rejected)))
    for group in ['review','live']:
        if group=='review':
            edits = dict(pairs(out,group))
            paths_by_row = [edits.get(r['id'],(r['ids'],r['ids'],None)) for r in rows]
        else:
            paths_by_row = list(pairs(out,group))
        require(len(paths_by_row)==len(rows),'Coverage')
        table = {k:[] for k in ['base','one','abstain']}
        stats = Counter()
        for r,(base,one,p) in zip(rows,paths_by_row):
            require(p==token_at_change(base,one),'Logged position')
            require(p is not None or base==one,'First decision')
            # The first changed token IS the only edit site for the single-write policy.
            skip = p is not None and base[p] in rejected
            chosen = base if skip else one
            if p is not None:
                stats['actions']+=1
                is_fragment = end(tok.convert_ids_to_tokens(base),p) is False
                stats['fragments']+=int(is_fragment)
                stats['skipped']+=int(skip)
                stats['skipped_fragment']+=int(skip and is_fragment)
            for key,seq in [('base',base),('one',one),('abstain',chosen)]:
                table[key].append(caption(seq,truth[str(r['id'])],tok,parse)[0])
        a = {k:np.stack(v) for k,v in table.items()}
        report[group] = dict(counts=stats,scores={k:totals(x) for k,x in a.items()},
            intervals=paired(a,[r['component'] for r in rows],pairs=[('abstain','one'),('abstain','base')]))
    save(out/'ambiguity.json',report)
    print(report['training'],report['review']['counts'],report['live']['counts'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
