"""Matched length and same-image turnover. Only evaluation can access annotations."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import parser,caption,totals,paired
from . import paths,load,save,require,ARMS
from .score import references,records


def lengths(seq):
    return len(seq)-int(seq[-1]==2)


def assess(root,stage,out,phase):
    roles = {'pilot':['pilot'],'remaining':['extension'],'combined':['pilot','extension']}
    paths_in = [out/k for k in roles[phase]]
    rows = [r for p in paths_in for r in load(p/'rows.json')]
    labels = load(out/phase/'results.json')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    refs = references(root,stage,rows,parse)
    streams = {n:[x for p in paths_in for x in records(p,n)[0]] for n in ARMS}
    result = {}
    for left,right in [('revis','base'),('revis31','base'),('tilt','revis'),('tilt','hullu'),
                       ('tilt','base'),('tilt','direct'),('sphere','base')]:
        counts = Counter()
        a,b = streams[left],streams[right]
        paired_counts = {left:[],right:[]}
        for x,y,q in zip(a,b,refs):
            stop = min(lengths(x),lengths(y))
            require(stop>0,'Empty')
            counts['same_prefix']+=int(x[:stop]==y[:stop])
            counts['left_shorter']+=int(lengths(x)<lengths(y))
            counts['right_shorter']+=int(lengths(x)>lengths(y))
            counts['same_trajectory']+=int(x==y)
            for n,seq in ((left,x),(right,y)):
                paired_counts[n].append(caption(seq[:stop],q,tok,parse)[0])
            def hall(seq):
                text = tok.decode(seq,skip_special_tokens=True).strip()
                return Counter(c for c in parse(text)[1] if c not in q['union'])
            u,v = hall(x),hall(y)
            counts['removed']+=sum((v-u).values())
            counts['added']+=sum((u-v).values())
        require(counts['removed']-counts['added']==labels['arms'][right]['h']-labels['arms'][left]['h'],'Accounting')
        table = {k:np.stack(v) for k,v in paired_counts.items()}
        name = left+'_minus_'+right
        result[name] = dict(full_counts=dict(counts),matched={k:totals(v) for k,v in table.items()},
                            matched_delta=paired(table,np.arange(len(a)),pairs=[(left,right)])[name])
    return result


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    phase = sys.argv[4]
    result = assess(root,stage,out,phase)
    save(out/phase/'audit.json',result)
    for k,e in result.items():
        print(k,e['full_counts'],round(100*e['matched_delta']['chair_i']['delta'],2))
