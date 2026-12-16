"""Actual image interventions and independent layer-22 suffix replays."""
from collections import Counter
from contextlib import ExitStack
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers
from llava_runtime import load_llava
from paired.run import capture, readout, suffix
from response.measure import edit, passes
from response.space import direction, tangent, unit
from last31.metrics import disturbance
from . import GROUPS, C, MODEL, Path, load, save, require, stamp, digest, paths, active


def salience(a, start):
    # query length includes only the tokens following the 576 visual keys
    q = a.float().clamp_min(1e-8)
    p = q/q.sum(-1,keepdim=True)
    pre = p[:,:start].mean(1)
    post = p[:,start:].mean(1)
    return ((post+1e-5).log()-(pre+1e-5).log()).clamp(-3,3).mean(0)


def windows(maps, index):
    field = torch.stack(maps).mean(0).reshape(1,1,24,24)
    scores = F.avg_pool2d(field,C['side'],stride=1)[0,0]
    width = scores.size(0)
    top = int(scores.flatten().argmax())
    rnd = int(np.random.default_rng([C['seed'],index]).integers(width**2))
    return {k:(*divmod(i,width),float(scores.flatten()[i])) for k,i in [('local',top),('random',rnd)]}


def views(pixels, box):
    y,x = box[:2]
    h = (slice(14*y,14*(y+C['side'])),slice(14*x,14*(x+C['side'])))
    region = (slice(None),slice(None),*h)
    erase = pixels.clone()
    erase[region] = 0
    zoom = F.interpolate(pixels[region].float(),(336,336),mode='bicubic',
                         align_corners=False,antialias=True).to(pixels.dtype)
    return zoom,erase


def axes(h,zoom,erase,mean):
    x = unit(h.float())
    shared = direction(mean,x)
    a = direction(zoom.float()-h.float(),x)
    b = direction(zoom.float()-erase.float(),x)
    orth = direction(tangent(shared,b),x)
    require(abs(float(shared@orth))<1e-5,'Residual axis')
    return dict(zoom=a,contrast=b,residual=orth),shared


def branch(model,batch,pixels,reserve):
    h = []
    def hidden(module,args,output):
        h.append(output[0][0,-1].clone())
    hook = model.model.language_model.layers[C['block']].register_forward_hook(hidden)
    try:
        reserve('prefill')
        z = model(**dict(batch,pixel_values=pixels),use_cache=True,logits_to_keep=1).logits[0,-1]
        return h[0],z.float().cpu().numpy()
    finally:
        hook.remove()


def trial(source,row,model,proc,mean,reserve,check):
    path = source/'images'/row['image']
    require(row['sha']==digest(path),'Image')
    with Image.open(path) as im:
        batch = proc(text=row['prompt'],images=im.convert('RGB'),return_tensors='pt',
                     padding=True).to(model.device)
    ids = batch.input_ids[0]
    visual = (ids==model.config.image_token_index).nonzero().flatten()
    require(len(ids)==row['length'] and len(visual)==576 and batch.pixel_values.shape==(1,3,336,336),
            'Token shape')
    tail = int(visual[-1])+1
    target = ids.new_tensor(row['ids'])
    found, = torch.where((ids[tail:].unfold(0,len(target),1)==target).all(1))
    require(len(found)==1 and int(found[0])>0,'Object span')
    start = int(found[0])
    maps = []
    def attention(module,args,output):
        a = output[1][0,:,tail:,:].index_select(-1,visual)
        maps.append(salience(a,start))
    with ExitStack() as stack:
        for i in C['taps']:
            stack.callback(model.model.language_model.layers[i].self_attn.register_forward_hook(attention).remove)
        reserve('prefill')
        data,z = capture(model,batch,visual)
    base = readout(z)
    require(base==dict(token=row['token'],margin=row['margin'],tie=False) and len(maps)==len(C['taps']),
            'Archived token, gap or taps')
    h = data['states'][0,-1]
    if check:
        reserve('tail')
        require(np.array_equal(suffix(model,data,h),z),'Zero replay')
    result = dict(index=row['index'],base=base,views={},actions={})
    for name,box in windows(maps,row['index']).items():
        zoom,erase = views(batch.pixel_values,box)
        hc,zc = branch(model,batch,zoom,reserve)
        he,ze = branch(model,batch,erase,reserve)
        result['views'][name] = dict(box=box,zoom=readout(zc),erase=readout(ze))
        axes_here,g = axes(h,hc,he,mean)
        for typ,d in axes_here.items():
            for c in C['radii']:
                key = f'{name}_{typ}_{round(100*c)}'
                edit(model,(data,z,None),result,reserve,key,d,round(100*c),1,g)
        for typ,q in [('crop',zc),('blend',(z+zc)/2),('logit',z+.5*(zc-ze))]:
            item = dict(status='ok',**readout(q),**disturbance(z,q))
            item['safe'] = bool(passes(base,item))
            result['actions'][name+'_'+typ] = item
    return result


@torch.inference_mode()
def run(root,previous,out,group):
    start = time.monotonic()
    sig = stamp()
    require(group in GROUPS and C['block']==MODEL['layer'],'Group or layer')
    source,model_path = paths(root)
    file = out/(group+'.json')
    require(digest(file)==load(out/'audit.json')['groups'][group]['digest'] and
            digest(previous/'A/mean.npy')==C['old_mean'],'Inputs')
    work = out/group
    work.mkdir()
    prior = 0.
    used = Counter()
    if group=='development':
        lock = load(out/'lock.json')
        require(lock['advance'] and lock['config']==sig['config9'],'Development policy')
        last = load(out/'calibration/finished.json')
        prior = last['seconds']
        used.update(last['used'])
        sig['lock'] = digest(out/'lock.json')
    save(work/'started.json',sig)
    rows = [r for r in load(file) if active(r)]
    def elapsed():
        return time.monotonic()-start
    def reserve(kind):
        require(used[kind]<C['max_'+kind] and prior+elapsed()<C['max_seconds'],'Budget')
        used[kind]+=1
    try:
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(model_path,MODEL['model'])
        require(model.dtype==torch.float16 and
                model.config.text_config._attn_implementation=='eager','Runtime')
        mean = torch.from_numpy(np.load(previous/'A/mean.npy')).to(model.device)
        files = {}
        for i,row in enumerate(rows):
            t = trial(source,row,model,proc,mean,reserve,i==0)
            name = 'item-%04d.json'%row['index']
            save(work/name,t)
            files[name] = digest(work/name)
            if i+1==C['pilot'] or (i+1)%25==0:
                print(group,i+1,len(rows),dict(used),round(elapsed(),2),flush=True)
        torch.cuda.synchronize()
        require(elapsed()+prior<C['max_seconds'],'Time')
        receipt = dict(signature=sig,used=used,seconds=elapsed(),n=len(files),
                       peak_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),
                       torch=torch.__version__,transformers=transformers.__version__)
        save(work/'index.json',files)
        save(work/'finished.json',dict(receipt,index=digest(work/'index.json')))
        print(receipt)
    except Exception as e:
        save(work/'failure.json',dict(used=used,seconds=elapsed(),error=str(e)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
