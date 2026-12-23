"""Paired training runs. Generation has no access to the current reference file."""
from pathlib import Path
import sys
import time
from PIL import Image
import torch
from llava_runtime import load_llava
from tokenbeam import stamp,require,digest,save,load,paths,source,MODEL
from tokenbeam.run import batch,BATCH,CONTEXT
from tokenbeam.policy import Policy
from tokenbeam.score import records
from .panel import SIZES


@torch.inference_mode()
def run(root,prior,work,phase,arms,*,size=None,custom=None,resume=False):
    sig = stamp()
    rows = load(work/'rows.json')
    manifest = digest(work/'rows.json')
    require(digest(prior/'context.json')==CONTEXT and
            digest(work/'scores.npy')==load(work/'vision.json')['scores'],'Model inputs')
    expected = SIZES[phase] if size is None else size
    require(len(rows)==expected and manifest==load(work/'prepare.json')['rows'],'Training sample')
    for i,r in enumerate(rows):
        require(set(r)=={'image','idx','block','sha'} and r['idx']==i and
                r['image'].startswith('train2014/') and digest(source(work,r))==r['sha'],'Images only')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    custom = custom or {}
    for name in arms:
        require(name in ('base','tilt','risk') or name in custom,'Unknown method')
        dest = work/name
        if resume and (dest/'finished.json').is_file():
            records(work,name)
            continue
        t = time.monotonic()
        meta = dict(sig,arm=name,panel=manifest,batch=BATCH,beams=3,stationary=True)
        editor = None
        if name=='tilt':
            editor = Policy(model,proc,prior,work,name,meta)
        if name=='risk':
            from .risk import RiskPolicy
            editor = RiskPolicy(model,proc,prior,work,name,meta)
        if name in custom:
            editor = custom[name](model,proc,prior,work,name,meta)
        dest.mkdir(exist_ok=resume)
        receipt = dest/'started.json'
        if resume and receipt.exists():
            saved = load(receipt)
            require(dict(saved,commit=sig['commit'])==meta,'Mismatched resume manifest')
            meta = saved
        else:
            save(receipt,meta)
        files = {}
        reused = 0
        for start in range(0,len(rows),BATCH):
            f = dest/f'{start:04d}.json'
            if resume and f.exists():
                require(start==reused and len(load(f))==min(BATCH,len(rows)-start),'Partial batch')
                files[f.name] = digest(f)
                reused += len(load(f))
                continue
            images = []
            part = rows[start:start+BATCH]
            for row in part:
                with Image.open(source(work,row)) as im:
                    images.append(im.convert('RGB'))
            result = batch(model,proc,images,part,editor,stationary=True)
            save(f,result)
            files[f.name] = digest(f)
            print(name,start+len(part),round(time.monotonic()-t,2),flush=True)
        stats = dict(editor.stats) if editor else {}
        if reused:
            stats.update(reused_images=reused,profiled_images=len(rows)-reused,resume_commit=sig['commit'])
        save(dest/'finished.json',dict(signature=meta,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
             files=files,stats=stats))
        records(work,name)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5:])
