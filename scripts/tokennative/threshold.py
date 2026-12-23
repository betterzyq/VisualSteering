"""Single train-only sensitivity check with one additional threshold."""
from pathlib import Path
import sys
import time
from PIL import Image
import torch
import numpy as np
from transformers import AutoTokenizer
from llava_runtime import load_llava
from tokenbench.replicate import PANEL,SCORE
from tokencausal.measure import parser,caption,totals,paired
from tokenbeam import stamp,require,digest,save,load,paths,source,MODEL
from tokenbeam.run import batch,BATCH,CONTEXT
from tokenbeam.policy import Policy
from tokenbeam.score import records
from tokenbeam.energy_score import REF


def centered(values):
    # Reuse the original e < -1 and max(-3, e+1) code. For e < 0, pass e-1;
    # other negative tests and all positive evidence bonuses remain unchanged.
    x = np.asarray(values,dtype=np.float64)
    return np.where(x<0,x-1.,x)


def eligible(arms,turnover):
    a,b = arms['zero'],arms['tilt']
    return (a['chair_i']<b['chair_i'] and a['chair_s']<b['chair_s'] and a['recall']>=b['recall']
            and turnover['zero']['introduced']<=turnover['tilt']['introduced'])


@torch.inference_mode()
def run(root,work,prior,out):
    sig = stamp()
    require(not load(out/'report.json')['combined']['passes'] and
            not load(out/'revis/summary.json')['passes'],'Already won')
    require(digest(work/'rows.json')==PANEL and digest(work/'scores.npy')==SCORE and
            digest(prior/'context.json')==CONTEXT,'Training panel')
    rows = load(work/'rows.json')
    require(len(rows)==120 and all(r['image'].startswith('train2014/') and r['idx']==i and
            digest(source(work,r))==r['sha'] for i,r in enumerate(rows)),'Training images')
    ref = records(prior/'train_energy','tilt')[0]
    dest = out/'threshold'
    folder = dest/'zero'
    folder.mkdir(parents=True)
    save(dest/'rows.json',rows)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    editor = Policy(model,proc,prior,work,'tilt',sig)
    editor.ev = centered(editor.ev)
    meta = dict(sig,arm='zero',panel=PANEL,batch=BATCH,beams=3,stationary=True)
    save(folder/'started.json',meta)
    files = {}
    t = time.monotonic()
    for start in range(0,len(rows),BATCH):
        images = []
        part = rows[start:start+BATCH]
        for row in part:
            with Image.open(source(work,row)) as im:
                images.append(im.convert('RGB'))
        if not start:
            original = Policy(model,proc,prior,work,'tilt',{})
            replay = batch(model,proc,images,part,original,stationary=True)
            require([r['ids'] for r in replay]==ref[:BATCH],'Original Tilt drift')
        result = batch(model,proc,images,part,editor,stationary=True)
        f = folder/f'{start:04d}.json'
        save(f,result)
        files[f.name] = digest(f)
        print(start+len(part),round(time.monotonic()-t,2),flush=True)
    save(folder/'finished.json',dict(signature=meta,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
         files=files,stats=editor.stats,replayed=BATCH))


def evaluate(root,stage,work,prior,out):
    baseline = prior/'train_energy'
    dest = out/'threshold'
    require(digest(work/'references.json')==REF and digest(dest/'rows.json')==PANEL and
            digest(baseline/'rows.json')==PANEL,'Training references')
    ref = load(work/'references.json')['items']
    parse = parser(root,stage)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    report = dict(arms={},turnover={},replayed=load(dest/'zero/finished.json')['replayed'])
    table = {}
    for name in ('base','tilt','zero'):
        ids,stats = records(dest if name=='zero' else baseline,name)
        if name=='zero':
            report['run'] = stats
        table[name] = np.stack([caption(seq,r,tok,parse)[0] for seq,r in zip(ids,ref)])
        report['arms'][name] = totals(table[name])
        if name!='zero':
            require(load(baseline/'results.json')['arms'][name]==report['arms'][name],'Historical results')
        diff = table[name][:,2]-table['base'][:,2]
        report['turnover'][name] = dict(fixed=int((diff<0).sum()),introduced=int((diff>0).sum()))
    report['eligible'] = eligible(report['arms'],report['turnover'])
    report['paired'] = paired(table,np.arange(120),pairs=[('zero','tilt')])
    return report


if __name__=='__main__':
    root,stage,work,prior,out = map(Path,sys.argv[1:6])
    if sys.argv[6]=='run':
        run(root,work,prior,out)
    else:
        report = evaluate(root,stage,work,prior,out)
        file = out/'threshold/results.json'
        if sys.argv[6]=='check':
            require(report==load(file),'Score drift')
        else:
            save(file,report)
        print(report['turnover'],report['eligible'])
