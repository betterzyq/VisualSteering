"""Frozen full-field readouts, plus a sparse follow-up to the previous tiling."""
from contextlib import ExitStack
from collections import Counter
from pathlib import Path
import sys
import time
from PIL import Image
import numpy as np
import torch
import transformers
from llava_runtime import load_llava
from paired.run import readout
from last31.metrics import disturbance
from tokenrisk.measure import capture,eligible
from tokenrisk.space import axes,write
from . import C,GROUPS,MODEL,paths,save,load,stamp,require,digest


def square(im,mean):
    w,h = im.size
    canvas = Image.new('RGB',(max(w,h),)*2,tuple(int(x*255) for x in mean))
    canvas.paste(im,((max(w,h)-w)//2,(max(w,h)-h)//2))
    return canvas


def overlap(pix):
    return torch.cat([pix[:,:,28*y:28*y+336,28*x:28*x+336] for y in C['offsets'] for x in C['offsets']])


def stitch(tokens):
    n = tokens.size(-1)
    pooled = tokens.float().reshape(3,3,12,2,12,2,n).mean((3,5))
    i = torch.arange(24,device=tokens.device)
    # Centers at 5.5, 11.5, 17.5 in coarse coordinates.
    region = torch.where(i<9,0,torch.where(i<15,1,2))
    loc = i-6*region
    return pooled[region[:,None],region[None,:],loc[:,None],loc[None,:]].reshape(576,n)


def recheck(model,proc,row,rgb,which,take):
    batch = proc(text=row['prompt'],images=rgb,return_tensors='pt',padding=True).to(model.device)
    pix = proc.image_processor(images=rgb,size={'shortest_edge':672},
               crop_size={'height':672,'width':672},return_tensors='pt').pixel_values.to(model.device)
    z,H,positions,s = capture(model,batch,row,take)
    require(readout(z)=={k:row[k] for k in ['token','tie','margin']},'Center baseline')
    take('tiles',9)
    details = stitch(torch.stack(model.model.get_image_features(pixel_values=overlap(pix))))
    rng = np.random.default_rng([1218,row['index'],int(row['sha'][:8],16)])
    idx = dict(top44=torch.argsort(s,descending=True,stable=True)[:144],
               random44=positions.new_tensor(rng.permutation(576)[:144]))
    results = {}
    for key in which:
        ids = idx[key]
        h = H[0,positions[ids]]
        direction,_,stats = axes(h,details[ids],C['k'])
        new,meta = write(h,direction,C['chord'])
        x = H.clone()
        x[0,positions[ids]] = new
        take('prefills')
        state = model.model.language_model(inputs_embeds=x,attention_mask=batch.attention_mask,use_cache=True)[0]
        q = model.lm_head(state[:,-1:])[0,-1].float().cpu().numpy()
        a = dict(**readout(q),**disturbance(z,q),**meta)
        a['safe'] = eligible(a)
        results[key] = a
    return results


def full_fields(model,proc,rgb,q,take):
    pad = square(rgb,proc.image_processor.image_mean)
    warp = rgb.resize((336,336),Image.Resampling.BICUBIC)
    batch = proc(text=[q,q],images=[pad,warp],padding=True,return_tensors='pt').to(model.device)
    require((batch.input_ids==model.config.image_token_index).sum().item()==1152,'Image length')
    states = []
    def collect(module,args,output):
        states.append(output[0][:,-1].clone())
    with ExitStack() as stack:
        for j in [15,22,31]:
            stack.callback(model.model.language_model.layers[j].register_forward_hook(collect).remove)
        take('prefills',2)
        z = model(**batch,use_cache=True,logits_to_keep=1).logits[:,-1].half().cpu().numpy()
    require(len(states)==3 and z.shape==(2,32064) and np.isfinite(z).all(),'Capture')
    return torch.stack(states).cpu().numpy(),z


@torch.inference_mode()
def run(root,prior,out,phase):
    start = time.monotonic()
    sig = stamp()
    require(phase in ('calibration','review'),'Phase')
    groups = GROUPS[:1]
    spent = 0.
    used = Counter()
    if phase=='review':
        groups = GROUPS[1:]
        prior_run = load(out/'calibration/finished.json')
        used.update(prior_run['used'])
        spent = prior_run['seconds']
        lock = load(out/'lock.json')
        require(lock['calibration']==digest(out/'calibration/finished.json'),'Freeze')
        sig['lock'] = digest(out/'lock.json')
    work = out/phase
    work.mkdir()
    save(work/'started.json',sig)
    src,path = paths(root)
    audit = load(out/'audit.json')
    def elapsed():
        return time.monotonic()-start
    def take(k,n=1):
        require(elapsed()+spent<C['caps']['seconds'] and used[k]+n<=C['caps'][k],'Budget')
        used[k]+=n
    try:
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(path,MODEL['model'])
        require(model.dtype==torch.float16 and
                model.config.text_config._attn_implementation=='eager','Runtime')
        files = {}
        for group in groups:
            old = prior/(group+'.json')
            checks = out/(group+'-recheck.json')
            require(digest(old)==audit['groups'][group]['sha'] and
                    digest(checks)==audit['groups'][group]['calls'],'Inputs')
            want = load(checks)
            rows = load(old)
            f = work/group
            f.mkdir()
            h = np.lib.format.open_memmap(f/'h.npy','w+',dtype='float16',shape=(len(rows),3,2,4096))
            z = np.lib.format.open_memmap(f/'z.npy','w+',dtype='float16',shape=(len(rows),2,32064))
            details = {}
            for i,row in enumerate(rows):
                file = src/'images'/row['image']
                require(digest(file)==row['sha'],'Input image')
                with Image.open(file) as im:
                    rgb = im.convert('RGB')
                which = want[str(row['index'])]
                if which:
                    details[str(i)] = recheck(model,proc,row,rgb,which,take)
                h[i],z[i] = full_fields(model,proc,rgb,row['prompt'],take)
                if (i+1)%50==0 or i==0:
                    h.flush()
                    z.flush()
                    print(group,i+1,len(rows),round(elapsed(),2),dict(used),flush=True)
            del h,z
            save(f/'details.json',details)
            files[group] = {name:digest(f/name) for name in ['h.npy','z.npy','details.json']}
        torch.cuda.synchronize()
        log = dict(signature=sig,used=used,seconds=elapsed(),total=spent+elapsed(),
                   peak=torch.cuda.max_memory_allocated(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                   transformers=transformers.__version__,files=files)
        save(work/'finished.json',log)
        print(log)
    except Exception as e:
        save(work/'failure.json',dict(used=used,seconds=elapsed(),error=str(e)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
