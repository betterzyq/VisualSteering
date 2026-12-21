"""Exploratory factorial contrast on complete captions, separate from the main run."""
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import caption, parser, totals, paired
from . import load, save, paths, require, digest
from .replicate import run, PANEL, N
from .score import diagnostics, read
from .rescore import first_edits, changes


def compare(root,stage,out):
    require(digest(out/'rows.json')==PANEL,'Panel')
    reference = load(out/'references.json')
    require(reference['manifest']==PANEL and len(reference['items'])==N,'References')
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    data,table = {},{}
    for name in ('base','sphere','suppress','restore'):
        data[name],run_meta = read(out/name,n=N,manifest=PANEL)
        table[name] = np.stack([caption(r['ids'],q,tok,parse)[0]
                                for r,q in zip(data[name],reference['items'])])
    require(all(e['rescue'] for r in data['restore'] for e in r['events']),'Only recovery')
    checks = first_edits(data['base'],data['restore'],'restore')
    pairs = [('restore','base'),('suppress','base'),('sphere','restore'),('sphere','suppress')]
    return dict(arms={n:totals(v) for n,v in table.items()},paired=paired(table,np.arange(N),pairs=pairs),
                changes={a+'_minus_'+b:changes(table[a],table[b]) for a,b in pairs},
                checks=checks,actions=diagnostics(data['restore']),run=run_meta)


if __name__=='__main__':
    mode = sys.argv[1]
    root,src,out = map(Path,sys.argv[2:])
    if mode=='run':
        require((out/'complete.json').is_file(),'Complete the main comparison first')
        run(root,src,out,additional=True)
    else:
        result = compare(root,src,out)
        main = load(out/'aggregate.json')
        require(all(result['arms'][k]==main['arms']['full'][k] for k in ('base','sphere','suppress')),'Controls')
        if mode=='score':
            save(out/'recovery.json',result)
        else:
            require(result==load(out/'recovery.json'),'Reassessment')
        print(result['checks'])
