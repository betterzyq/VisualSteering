"""Prospective same-source development queries, with no fitting."""
from io import BytesIO
from hashlib import sha256
import sys
from pathlib import Path
import time
from zipfile import ZipFile
from PIL import Image
import numpy as np
import torch
from llava_runtime import load_llava
from paired.run import readout
from . import stamp,load,save,digest,require,paths,MODEL
from .training import make,R
from .collect import square
from .encode import vision,pool
from .probe import Presence,class_index
from .shield import score,Head,read_head


def protocol(out):
    lock = load(out/'shield-lock.json')
    require(load(out/'calibration-shield.json')['passed'] and
            digest(out/'fit.json')==lock['fit'] and
            digest(out/'study.json')==load(out/'vision.json')['study'] and
            digest(out/'presence.pt')==load(out/'fit.json')['model'],'Lock')
    return lock['plan']


@torch.inference_mode()
def collect(root,archive,out,rank=False):
    sig = stamp()
    protocol(out)
    folder = out/('second' if rank else 'fresh')
    if rank:
        plan = load(out/'rank.json')
        require(plan['passed'] and plan['fit']==digest(out/'fit.json'),'Order statistic')
        sig['rank'] = digest(out/'rank.json')
    folder.mkdir()
    rows = make(root,None,out,'rank' if rank else True)
    require(len(rows)==R*2,'Queries')
    study = load(out/'study.json')
    seen = set(load(out/'hashes.json'))|set(study['exclude'])
    if rank:
        seen.update(row['sha'] for row in load(out/'fresh/queries.json'))
    images = [None]*R
    src,path = paths(root)
    with ZipFile(archive) as z:
        from concurrent.futures import ThreadPoolExecutor
        def read(i):
            return z.read(rows[2*i]['image'])
        with ThreadPoolExecutor(max_workers=8) as pool_threads:
            files = list(pool_threads.map(read,range(R)))
        for i in range(R):
            name = rows[2*i]['image']
            require(name==rows[2*i+1]['image'] and name.startswith('train2014/'),'Image')
            raw = files[i]
            key = sha256(raw).hexdigest()
            require(key not in seen,'Hash overlap')
            seen.add(key)
            for q in rows[2*i:2*i+2]:
                q.update(sha=key,truth=q['label'])
            with Image.open(BytesIO(raw)) as im:
                images[i] = im.convert('RGB')
    save(folder/'queries.json',rows)
    sig.update(lock=digest(out/'shield-lock.json'),input_sha=digest(folder/'queries.json'))
    save(folder/'started.json',sig)
    prep = load(path/'preprocessor_config.json')
    start = time.monotonic()
    visual = vision(path)
    net = Presence()
    net.load_state_dict(torch.load(out/'presence.pt',map_location='cpu',weights_only=True))
    net = net.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    avg,std = [torch.tensor(prep['image_'+k],device='cuda') for k in ['mean','std']]
    padded = [square(x,prep['image_mean']) for x in images]
    scores = []
    for i in range(0,R,32):
        pix = np.stack([np.array(im.resize((336,336),Image.Resampling.BICUBIC)) for im in padded[i:i+32]])
        tensor = ((torch.from_numpy(pix).cuda().float()/255.-avg)/std).permute(0,3,1,2).contiguous()
        scores.append(net(pool(visual(tensor.half()).last_hidden_state).float()).cpu().numpy())
    scores = np.concatenate(scores,axis=0)
    del visual,net
    cls = class_index(study)
    w = np.array(load(out/'fit.json')['weights'])
    ev = np.stack([scores[i//2,:,cls[q['category_id']]] for i,q in enumerate(rows)])*w[:,0]+w[:,1]
    require(np.isfinite(ev).all(),'Scores')
    np.save(folder/'ev.npy',ev)
    vision_time = time.monotonic()-start
    require(vision_time+load(out/'vision.json')['seconds']+load(out/'fit.json')['seconds']<1200,'Budget')
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(path,MODEL['model'])
    h = np.lib.format.open_memmap(folder/'h.npy','w+',dtype='float16',shape=(2*R,4096))
    z = np.lib.format.open_memmap(folder/'z.npy','w+',dtype='float16',shape=(2*R,32064))
    states = []
    def hook(module,args,result):
        states.append(result[0][:,-1].clone())
    with model.model.language_model.layers[31].register_forward_hook(hook):
        if rank:
            from collections import defaultdict
            prompts = ['USER: <image>\n'+q['text']+' Please answer yes or no. ASSISTANT:' for q in rows]
            by_length = defaultdict(list)
            for i,prompt in enumerate(prompts):
                by_length[len(proc.tokenizer.encode(prompt))].append(i)
            done = 0
            for indices in by_length.values():
                for start_idx in range(0,len(indices),2):
                    take = indices[start_idx:start_idx+2]
                    require(time.monotonic()-start+vision_time<475 and done+len(take)<=1600,'Second budget')
                    data = proc(text=[prompts[i] for i in take],images=[padded[i//2] for i in take],
                                padding=True,return_tensors='pt').to(model.device)
                    require(data.attention_mask.all().item(),'Unexpected padding')
                    logits = model(**data,use_cache=True,logits_to_keep=1).logits[:,-1].half().cpu().numpy()
                    require(len(states)==1 and np.isfinite(logits).all(),'States')
                    h[take] = states.pop().cpu().numpy()
                    z[take] = logits
                    done += len(take)
                    if done%200<len(take):
                        print(done,round(time.monotonic()-start,2),flush=True)
            require(done==1600,'Coverage')
        for i,q in enumerate([] if rank else rows):
            require(time.monotonic()-start<990 and (i+1)*2<=4800,'Prefill budget')
            prompt = 'USER: <image>\n'+q['text']+' Please answer yes or no. ASSISTANT:'
            data = proc(text=[prompt,prompt],images=[padded[i//2],images[i//2]],
                        padding=True,return_tensors='pt').to(model.device)
            logits = model(**data,use_cache=True,logits_to_keep=1).logits[:,-1].half().cpu().numpy()
            require(len(states)==1 and np.isfinite(logits).all(),'States')
            h[i] = states.pop()[0].cpu().numpy()
            z[i] = logits[0]
            q.update(**readout(logits[1].astype(np.float32)))
            if i==0 or (i+1)%100==0:
                print(i+1,round(time.monotonic()-start,2),flush=True)
    del h,z
    save(folder/'rows.json',rows)
    stats = dict(signature=sig,prefills=len(rows)*(1 if rank else 2),images=R,seconds=time.monotonic()-start,
                 vision=vision_time,peak=torch.cuda.max_memory_allocated(),
                 files={k:digest(folder/k) for k in ['h.npy','z.npy','ev.npy','rows.json']})
    save(folder/'finished.json',stats)
    print(stats)


def evaluate(root,out):
    sig = stamp()
    rules = protocol(out)
    src,path = paths(root)
    folder = out/'fresh'
    log = load(folder/'finished.json')
    require(log['signature']['lock']==digest(out/'shield-lock.json'),'Frozen')
    for k,v in log['files'].items():
        require(digest(folder/k)==v,'Cache')
    head = Head(path/'model-00003-of-00003.safetensors',read_head(path,load(src/'run.json')['signature']['model']))
    r,info,answers,y,ids = score(np.load(folder/'h.npy').astype(float),np.load(folder/'z.npy').astype(np.float32),
        *np.load(folder/'ev.npy').T,load(folder/'rows.json'),head,rules)
    r.update(signature=sig)
    save(out/'fresh-shield.json',r)
    save(out/'fresh-steps.json',info)
    with (out/'fresh-answer.npz').open('xb') as f:
        np.savez(f,**answers,truth=y,ids=ids)
    print(r['primary']['shield'],r['matched'])


if __name__=='__main__':
    {'collect':collect,'evaluate':evaluate,'second':lambda *args:collect(*args,rank=True)}[sys.argv[1]](*map(Path,sys.argv[2:]))
