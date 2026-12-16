"""Frozen-model replay on the two disjoint calibration subsets."""
from collections import Counter
from pathlib import Path
import math
import sys
import time
import numpy as np
from PIL import Image
import torch
import transformers
from last31 import YES, NO
from last31.metrics import disturbance
from llava_runtime import user_prompt, load_llava
from paired import paths
from paired.geometry import axes, rotate, ENDPOINTS
from paired.run import capture, readout, suffix
from . import CFG, OLD, digest, require, load, save, stamp
from .space import unit, spaces, projection, random_projection, direction, evidence


def passes(base, item):
    return (not base['tie'] and not item['tie'] and base['token'] in (YES,NO)
            and item['token'] in (YES,NO) and item['status']=='ok'
            and item['kl'] <= CFG['max_kl'] and item['abs_mass_change'] <= CFG['max_mass'])


def choose(rows, trials):
    for key in CFG['priority']:
        fixes = Counter()
        for r, t in zip(rows, trials):
            a = t['actions'][key]
            if passes(t['base'],a) and t['base']['token'] != a['token'] and r['cohort'] in ('FP','FN'):
                fixes[r['cohort']] += 1
        if sum(fixes.values()) >= CFG['min_fixed'] and min(fixes['FP'],fixes['FN']) >= CFG['min_each_error']:
            return key
    return None


@torch.enable_grad()
def derivative(model, data, z, reserve):
    reserve('tail')
    language = model.model.language_model
    h = data['states'].detach().requires_grad_(True)
    x = h
    for block in language.layers[CFG['layer']+1:]:
        x = block(x, **data['kwargs'], use_cache=False, past_key_value=None)[0]
    logits = model.lm_head(language.norm(x)[:, -1:])[0,-1].float()
    require(np.array_equal(logits.detach().cpu().numpy(),z), 'Zero replay')
    reserve('backward')
    g, = torch.autograd.grad(logits[YES]-logits[NO],h)
    return unit(g[0,-1].float())


def phrase(model, batch, ids, call):
    toks = batch.input_ids[0]
    target = toks.new_tensor(ids)
    positions, = torch.where((toks.unfold(0,len(ids),1)==target).all(1))
    require(len(positions)==1 and int(positions[0])>0,'Ambiguous phrase')
    start = int(positions[0])-1
    found = []
    def collect(module,args,out):
        found.append(out[0,start:start+len(ids)].clone())
    hook = model.model.language_model.norm.register_forward_hook(collect)
    try:
        result = call()
    finally:
        hook.remove()
    require(len(found)==1, 'Missing states')
    logs = model.lm_head(found[0]).float().log_softmax(-1)
    return float(logs.gather(1,target[:,None]).sum()), result


def baseline(source,row,model,proc,reserve,cache=None):
    path = source/'images'/row['image']
    require(digest(path)==row['sha'], 'Image hash')
    with Image.open(path) as image:
        batch = proc(text=row['prompt'], images=image.convert('RGB'), padding=True,
                     return_tensors='pt').to(model.device)
    ids = batch.input_ids[0]
    visual = (ids==model.config.image_token_index).nonzero().flatten()
    require(len(ids)==row['length'] and len(visual)==576 and ids[-1].item()==29901,'Positions')
    reserve('prefill')
    score, (data,z) = phrase(model,batch,row['ids'],lambda: capture(model,batch,visual))
    base = readout(z)
    require(base['token']==row['token'] and base['margin']==row['margin'], 'Historical baseline')
    s = (model.model.language_model.norm(data['states'][0,visual]).float()
         @model.lm_head.weight[row['ids']].float().T).mean(1)
    ev = evidence(data['a'].float(),s)
    if cache is not None:
        key = row['text']
        if key not in cache:
            prompt = user_prompt(proc,key+' Please answer yes or no.',False)
            text = proc(text=prompt,return_tensors='pt').to(model.device)
            reserve('text')
            cache[key],_ = phrase(model,text,row['ids'],
                                  lambda: model(**text,use_cache=True,logits_to_keep=1))
        ev['uplift'] = score-cache[key]
    return (data,z,s), dict(index=row['index'],base=base,ev=ev,actions={})


def edit(model,case,trial,reserve,name,d,pct,sign,grad=None):
    data,z,_ = case
    h = data['states'][0,-1]
    new,meta = rotate(h,d[None],(sign,),2*math.asin(pct/200))
    if meta['status']=='ok':
        reserve('tail')
        changed = suffix(model,data,new)
    else:
        changed = z
    a = dict(**meta,**readout(changed),**disturbance(z,changed))
    if grad is not None:
        a['cosine'] = float(d@grad)
    a['safe'] = bool(passes(trial['base'],a))
    trial['actions'][name] = a


def actions(model,row,case,trial,W,reserve,gmean,g=None,key=None):
    data,z,s = case
    h = data['states'][0,-1]
    x = unit(h.float())
    avg = direction(gmean,x)
    sign = -1 if trial['base']['token']==YES else 1
    a = data['a'].float()
    v = data['v'].view(576,32,-1).transpose(0,1).float()
    if key:
        pct = int(key[-1])
        space = key[:-1]
        d = projection(x,spaces(a,v,s,W,space),avg)
        r = random_projection(x,avg,64 if space=='head' else 576,row['index'])
        for name,axis in [('visual',d),('shared',avg),('random',r)]:
            edit(model,case,trial,reserve,name,axis,pct,sign)
        return
    grad = direction(g,x)
    basis,stats = axes(h,a,v,s,W)
    require(stats['rank']==2,'Prior axes')
    trial['stats'] = stats
    for name,coords in ENDPOINTS.items():
        edit(model,case,trial,reserve,name,basis[int(name.startswith('focus'))],8,sum(coords),grad)
    for name,d in [('gradient',grad),('shared',avg)]:
        edit(model,case,trial,reserve,name,d,4,sign,grad)
    directions = {}
    for space,r in [('head',64),('patch',576)]:
        d = projection(x,spaces(a,v,s,W,space),avg)
        directions[space] = d
        for pct in [4,8]:
            edit(model,case,trial,reserve,space+str(pct),d,pct,sign,grad)
        edit(model,case,trial,reserve,'random'+str(r),random_projection(x,avg,r,row['index']),4,sign,grad)
    return directions


def screen(model,proc,source,rows,out,reserve,W):
    cases,trials,gs,dirs = [],[],[],[]
    for row in rows:
        case,trial = baseline(source,row,model,proc,reserve)
        gs.append(derivative(model,*case[:2],reserve))
        cases.append(case)
        trials.append(trial)
    gradients = torch.stack(gs)
    np.save(out/'mean.npy',gradients.mean(0).cpu().numpy())
    for i,row in enumerate(rows):
        dirs.append(actions(model,row,cases[i],trials[i],W,reserve, (gradients.sum(0)-gs[i])/31,gs[i]))
    key = choose(rows,trials)
    if key:
        for i,row in enumerate(rows):
            j = i^2
            if row['text']==rows[j]['text'] and row['token']==rows[j]['token']:
                x = unit(cases[i][0]['states'][0,-1].float())
                d = direction(dirs[j][key[:-1]],x)
                edit(model,cases[i],trials[i],reserve,'swap',d,int(key[-1]),
                     -1 if row['token']==YES else 1,direction(gs[i],x))
        require(sum('swap' in t['actions'] for t in trials)==24,'Donors')
    save(out/'trials.json',trials)
    return key


@torch.no_grad()
def run(root,folder,phase):
    start = time.monotonic()
    audit = load(folder/'audit.json')
    sig = stamp()
    require(phase in ('A','B') and audit['split']==digest(folder/'split.json')
            and audit['prior']==digest(folder/'prior.json') and audit['signature']['config8']==sig['config8'],
            'Provenance')
    rows = load(folder/'split.json')[phase]
    source,path = paths(root)
    previous = 0
    used = Counter()
    if phase=='B':
        pilot = load(folder/'A/finished.json')
        key = pilot['chosen']
        require(key in CFG['priority'] and digest(folder/'A/mean.npy')==pilot['mean']
                and pilot['signature']['commit']==sig['commit'],'No eligible pilot')
        previous = pilot['seconds']
        used.update(pilot['used'])
    out = folder/phase
    out.mkdir()
    save(out/'started.json',sig)
    def elapsed():
        return time.monotonic()-start
    def reserve(kind):
        require(elapsed()+previous<CFG['wall_seconds'] and used[kind]<CFG['limits'][kind],'Budget')
        used[kind]+=1
    try:
        torch.manual_seed(CFG['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(path,OLD['model'])
        model.requires_grad_(False)
        require(model.dtype==torch.float16 and len(model.model.language_model.layers)==32 and
                model.config.text_config._attn_implementation=='eager','Runtime')
        W = model.model.language_model.layers[CFG['layer']].self_attn.o_proj.weight.float()
        if phase=='A':
            key = screen(model,proc,source,rows,out,reserve,W)
        else:
            mean = torch.from_numpy(np.load(folder/'A/mean.npy')).to(model.device)
            cache,trials = {},[]
            for i,row in enumerate(rows):
                case,trial = baseline(source,row,model,proc,reserve,cache)
                if not i:
                    reserve('tail')
                    require(np.array_equal(suffix(model,case[0],case[0]['states'][0,-1]),case[1]),'Zero B')
                actions(model,row,case,trial,W,reserve,mean,key=key)
                trials.append(trial)
                if (i+1)%50==0:
                    print(i+1,dict(used),round(elapsed(),2),flush=True)
            save(out/'trials.json',trials)
        torch.cuda.synchronize()
        require(elapsed()+previous<CFG['wall_seconds'],'Timeout')
        receipt = dict(signature=sig,used=used,seconds=elapsed(),chosen=key,
                       mean=digest(folder/'A/mean.npy'),trials=digest(out/'trials.json'),
                       gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
                       torch=torch.__version__,transformers=transformers.__version__)
        save(out/'finished.json',receipt)
        print(receipt)
    except Exception as exc:
        save(out/'failure.json',dict(used=used,seconds=elapsed(),error=str(exc)))
        raise


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
