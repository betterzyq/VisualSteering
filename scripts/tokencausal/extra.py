"""Report same-budget guard ablations and audit outcomes after generation only."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from . import load,save,stamp,digest,require,paths,groups
from .measure import parser,caption,paired,totals

KEYS = ('clean','direct','protected','free')


def differences(before,after):
    return next((i for i,(a,b) in enumerate(zip(before,after)) if a!=b),
                min(len(before),len(after)) if before!=after else None)


def run(root,stage,out,phase):
    sig = stamp()
    rows = groups(load(out/'rows.json'),phase)
    vocab = load(out/'vocab.json')
    labels = load(stage/'labels.json')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    parse = parser(root,stage)
    work = out/(phase+'-ablation')
    receipt = load(work/'finished.json')
    require(receipt['signature']['original']==digest(out/phase/'finished.json'),'Main receipt')
    files = receipt.pop('files')
    components = [r['component'] for r in rows]
    table = {k:[] for k in KEYS}
    counts = Counter()
    offsets = []
    changes = {k:Counter() for k in KEYS[1:]}
    for r in rows:
        file = work/(str(r['id'])+'.json')
        label = labels[str(r['id'])]
        sequences = {k:r['ids'] for k in KEYS}
        active = False
        if file.name in files:
            require(digest(file)==files[file.name],'Trial')
            a = load(file)
            old = load(out/phase/file.name)
            counts['same_solver']+=int(a['same'])
            if a['status']=='replayed':
                p = old['pos']
                active = True
                counts['replayed']+=1
                sequences = a['sequences']
                require(sequences['clean'][:p+1]==r['ids'][:p+1],'Baseline alignment')
                is_true = vocab[str(r['ids'][p])]['label'] in label['union']
                on = {}
                for k in ('free','protected'):
                    on[k] = bool(a['trials'][k] and a['trials'][k][-1]['safe'])
                    require(sequences[k][p]==(a['target'] if on[k] else r['ids'][p]),'Actual token')
                    counts[k+'_accepted']+=int(on[k])
                    counts[k+'_false']+=int(is_true and on[k])
                counts['protected_only']+=int(on['protected'] and not on['free'])
                counts['protected_only_false']+=int(is_true and on['protected'] and not on['free'])
                counts['free_only']+=int(on['free'] and not on['protected'])
                if on['protected']:
                    offset = differences(sequences['protected'][p+1:],sequences['direct'][p+1:])
                    if offset is not None:
                        offsets.append(offset)
                    if 'activation' in old:
                        counts['primary_clean_diff']+=int(old['clean']!=sequences['clean'])
                        counts['primary_activation_diff']+=int(old['activation']!=sequences['protected'])
        seen = {}
        for k,ids in sequences.items():
            require(0<len(ids)<=128 and 2 not in ids[:-1],'Generation')
            val,seen[k] = caption(ids,label,tok,parse)
            table[k].append(val)
        for k in KEYS[1:]:
            c = changes[k]
            c['lost']+=len(seen['clean']-seen[k])
            c['gained']+=len(seen[k]-seen['clean'])
            c['less_h']+=int(table[k][-1][0]<table['clean'][-1][0])
            c['more_h']+=int(table[k][-1][0]>table['clean'][-1][0])
            if active and sequences[k][p]!=r['ids'][p]:
                # Only assess semantic alignment after both complete trajectories exist.
                name = vocab[str(r['ids'][p])]['label']
                def mentions(key):
                    text = tok.decode(sequences[key],skip_special_tokens=True).strip()
                    return parse(text)[1].count(name)
                old_count,new_count = mentions('clean'),mentions(k)
                c['actual_changes']+=1
                c['no_matching_mention']+=int(old_count==0)
                c['unsupported_decrease']+=int(not is_true and new_count<old_count)
                c['unsupported_still_present']+=int(not is_true and new_count>0)
                c['supported_decrease']+=int(is_true and new_count<old_count)
    arrays = {k:np.stack(v) for k,v in table.items()}
    pairs = [(a,'clean') for a in KEYS[1:]]+[('protected','direct'),('protected','free')]
    results = dict(signature=sig,receipt=receipt,counts=counts,changes=changes,
        diverged=len(offsets),median_shared_tokens=float(np.median(offsets)) if offsets else None,
        scores={k:totals(a) for k,a in arrays.items()},intervals=paired(arrays,components,pairs=pairs))
    save(out/(phase+'-extra.json'),results)
    print(phase,counts,changes,{k:(q['h'],q['true']) for k,q in results['scores'].items()})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
