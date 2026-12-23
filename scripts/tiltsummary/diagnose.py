"""Post hoc only. Inspect the first 64 retokenized tokens without regenerating."""
from pathlib import Path
import sys
import json
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import totals,paired
from tokennative.prepare import digest,load,dump,check
from tokennative.revis_run import panel,install_imports
from tokennative.revis_panel import verify_revis


def analyze(root,old,out):
    repo = root/'visualsteering-upstream/Revis'
    verify_revis(repo)
    install_imports(repo)
    from utils.chair import CHAIR
    rows = panel(out/'revis')
    ids = [int(Path(row['image']).stem.split('_')[-1]) for row in rows]
    annotations = old/'scoring/annotations'
    engine = CHAIR(ids,str(annotations))
    engine.get_annotations()
    ref = load(annotations/'instances_val2014.json')
    cats = {c['id']:engine.inverse_synonym_dict[c['name']] for c in ref['categories']}
    inst = {k:set() for k in ids}
    for a in ref['annotations']:
        if a['image_id'] in inst:
            inst[a['image_id']].add(cats[a['category_id']])
    del ref
    tok = AutoTokenizer.from_pretrained(root/'models/llava-1.5-7b-hf',local_files_only=True)
    def row(i,text):
        names = engine.caption_to_words(text)[1]
        bad = sum(c not in engine.imid_to_objects[i] for c in names)
        return [bad,len(names),int(bad>0),1,len(set(names)&inst[i]),len(inst[i]),0,0,0,0,0]
    result = {}
    blocks = {}
    for name in ['base','revis','fixed','tilt']:
        parent,k = (old,'tilt') if name=='fixed' else (out,name)
        summary = load(parent/'revis/summary.json')
        file, = (parent/'revis'/k).glob('chair/*/chair_captions.jsonl')
        check(digest(file)==summary['runs'][k]['captions'],'Outputs')
        items = [json.loads(s) for s in file.read_text().splitlines()]
        check([x['image_id'] for x in items]==ids,'Order')
        full,short = [],[]
        over = 0
        for i,x in zip(ids,items):
            text = x['caption']
            tokens = tok.encode(text,add_special_tokens=False)
            full.append(row(i,text))
            over+=int(len(tokens)>64)
            short.append(row(i,tok.decode(tokens[:64],skip_special_tokens=True).strip() if len(tokens)>64 else text))
        blocks[name] = np.array(full)
        before = totals(blocks[name])
        check(all(before[j]==summary['arms'][k][j] for j in ('h','mentions','bad_images','true','instances')),'Scoring parity')
        t = totals(np.array(short))
        result[name] = dict(over64=over,**{j:t[j] for j in ('h','mentions','bad_images','true','instances','chair_i','chair_s','recall')})
    delta = paired(blocks,np.arange(len(ids)),pairs=[('tilt','fixed')])['tilt_minus_fixed']
    return dict(first64=result,full_tilt_minus_fixed={k:delta[k] for k in ('chair_i','chair_s','recall')})


if __name__=='__main__':
    root,old,out = map(Path,sys.argv[1:4])
    result = analyze(root,old,out)
    if sys.argv[4]=='check':
        check(result==load(out/'diagnostic.json'),'Diagnostic repeat')
    else:
        dump(out/'diagnostic.json',result)
    print(result)
