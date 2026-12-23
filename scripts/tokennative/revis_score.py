"""Verify REVIS repository metrics and add instance recall with the same word parser."""
import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from tokencausal.measure import paired,totals
from .prepare import check,load,digest,dump
from .revis_panel import verify_revis,REVIS
from .revis_run import install_imports,panel


def analyze(root,out):
    repo = root/'visualsteering-upstream/Revis'
    verify_revis(repo)
    install_imports(repo)
    from utils.chair import CHAIR
    work = out/'revis'
    rows = panel(work)
    ids = [int(Path(r['image']).stem.split('_')[-1]) for r in rows]
    folder = out/'scoring/annotations'
    engine = CHAIR(ids,str(folder))
    engine.get_annotations()
    truth = {k:set() for k in ids}
    ref = load(folder/'instances_val2014.json')
    mapping = {k['id']:engine.inverse_synonym_dict[k['name']] for k in ref['categories']}
    for a in ref['annotations']:
        if a['image_id'] in truth:
            truth[a['image_id']].add(mapping[a['category_id']])
    del ref
    vocab = AutoTokenizer.from_pretrained(root/'models/llava-1.5-7b-hf',local_files_only=True)
    summary = dict(source=REVIS,n=len(ids),panel=load(work/'prepare.json'),arms={},turnover={},runs={})
    matrices,answers = {},{}
    for arm in ['base','revis','tilt']:
        d = work/arm
        receipt = load(d/'done.json')
        file, = d.glob('chair/*/chair_captions.jsonl')
        metric = file.parent/'chair_captions_chair_results.json'
        check(digest(file)==receipt['captions'] and digest(metric)==receipt['metrics'],'REVIS files')
        scores = load(metric)
        required = ('Bleu_1','Bleu_2','Bleu_3','Bleu_4','ROUGE_L','CIDEr','CHAIRi','CHAIRs')
        check(all(k in scores for k in required),'Author metrics')
        items = [json.loads(line) for line in file.read_text().splitlines()]
        check([z['image_id'] for z in items]==ids,'Paired order')
        answers[arm] = [x['caption'] for x in items]
        block = []
        for k,cap in zip(ids,answers[arm]):
            words = engine.caption_to_words(cap)[1]
            gt = engine.imid_to_objects[k]
            n = sum(w not in gt for w in words)
            length = len(vocab.encode(cap,add_special_tokens=False))
            block.append([n,len(words),int(n>0),1,len(set(words)&truth[k]),len(truth[k]),len(cap.split()),
                          length,0,0,0])
        matrices[arm] = np.array(block)
        t = totals(matrices[arm])
        check(round(t['chair_i'],4)==scores['CHAIRi'] and round(t['chair_s'],4)==scores['CHAIRs'],'CHAIR recompute')
        summary['arms'][arm] = dict(**{k:scores[k] for k in required},
            **{k:t[k] for k in ('h','mentions','bad_images','chair_i','chair_s','true','instances','recall','tokens')})
        summary['runs'][arm] = receipt
    pairs = [('tilt','revis'),('tilt','base'),('revis','base')]
    boot = paired(matrices,np.arange(len(ids)),pairs=pairs)
    summary['paired'] = {name:{k:row[k] for k in ('chair_i','chair_s','recall','tokens')}
                         for name,row in boot.items()}
    for l,r in pairs:
        a,b = matrices[l],matrices[r]
        summary['turnover'][l+'_minus_'+r] = dict(fixed=int((a[:,2]<b[:,2]).sum()),
            introduced=int((a[:,2]>b[:,2]).sum()),changed=sum(x!=y for x,y in zip(answers[l],answers[r])))
    p,q = summary['arms']['tilt'],summary['arms']['revis']
    summary['passes'] = p['chair_i']<q['chair_i'] and p['chair_s']<q['chair_s'] and p['recall']>q['recall']
    return summary


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    result = analyze(root,out)
    file = out/'revis/summary.json'
    if sys.argv[3]=='check':
        check(result==load(file),'Recompute')
    else:
        dump(file,result)
    print(result['arms'],result['passes'])
