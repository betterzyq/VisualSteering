"""Apply frozen policies to the unscored tail of the existing calibration manifest."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import json
import sys
import time
import numpy as np
from PIL import Image
import torch
from clk.fit import C as ARCHIVE
from last31 import YES,NO
from last31.cache import binary
from last31.metrics import bootstrap,count,disturbance
from llava_runtime import user_prompt,load_llava
from paired.audit import object_ids
from paired.run import capture,suffix,readout
from response.measure import edit,passes
from response.space import unit,direction
from . import load,save,require,digest,stamp,paths,C,MODEL,active
from .measure import views,salience,windows,branch
from .refine import estimate,verify_lock

METHODS = ['main','random_main','adaptive','random','fixed8','fixed16','blend','shared','add','no_erase']


def inputs(source,root):
    manifest = source/'manifests/calibration.jsonl'
    require(digest(manifest)==ARCHIVE['manifest_sha256']['calibration'],'Manifest')
    rows = [json.loads(s) for s in manifest.read_text().splitlines()][600:]
    inv = load(source/'images.json')
    old = [r for g in ('calibration','development') for r in load(root/(g+'.json'))]
    ids = {inv[r['image']]['image_id'] for r in old}
    hashes = {r['sha'] for r in old}
    fresh = set()
    for r in rows:
        img = inv[r['image']]
        require(img['image_id']==r['image_id'] and img['image_id'] not in ids and
                img['sha256'] not in hashes,'Overlap')
        if img['sha256'] not in fresh:
            require(digest(source/'images'/r['image'])==img['sha256'],'Image')
            fresh.add(img['sha256'])
    require(len(rows)==400 and len(fresh)==len(set(r['image_id'] for r in rows))==200
            and set(Counter(r['image_id'] for r in rows).values())=={2},'Size')
    return rows


def approach(source,question,photo,index,model,proc,mean,reserve):
    prompt = user_prompt(proc,question+' Please answer yes or no.',True)
    with Image.open(source/'images'/photo) as im:
        batch = proc(text=prompt,images=im.convert('RGB'),return_tensors='pt',padding=True).to(model.device)
    ids = batch.input_ids[0]
    visual = (ids==model.config.image_token_index).nonzero().flatten()
    require(len(visual)==576 and ids[-1].item()==29901,'Alignment')
    tail = int(visual[-1])+1
    obj = ids.new_tensor(object_ids(proc,question,prompt))
    found, = torch.where((ids[tail:].unfold(0,len(obj),1)==obj).all(1))
    require(len(found)==1 and int(found[0])>0,'Position')
    maps = []
    def attention(module,args,output):
        maps.append(salience(output[1][0,:,tail:].index_select(-1,visual),int(found[0])))
    with ExitStack() as stack:
        for i in C['taps']:
            stack.callback(model.model.language_model.layers[i].self_attn.register_forward_hook(attention).remove)
        reserve('prefill')
        data,z = capture(model,batch,visual)
    h = data['states'][0,-1]
    if index==600:
        reserve('tail')
        require(np.array_equal(z,suffix(model,data,h)),'Zero')
    base = readout(z)
    result = dict(index=index,base=base,active=False,regions={},actions={})
    if base['token'] not in (YES,NO) or base['tie'] or not active(base):
        return result
    result['active'] = True
    m = base['margin']
    x = unit(h.float())
    g = direction(mean,x)
    for k,box in windows(maps,index).items():
        crop,erased = views(batch.pixel_values,box)
        hc,zc = branch(model,batch,crop,reserve)
        v = readout(zc)
        vote = (m+v['margin'])*m<0
        region = dict(vote=vote,agree=False,c=None,zoom=v)
        result['regions'][k] = region
        d = direction(hc.float()-h.float(),x)
        def rotate(name,r,axis,sign=1):
            key = k+'_'+name
            edit(model,(data,z,None),result,reserve,key,axis,r*100,sign,g)
            return result['actions'][key]['margin']
        m8 = rotate('8',.08,d) if m>0 or vote else None
        if not vote:
            continue
        _,ze = branch(model,batch,erased,reserve)
        region['erase'] = readout(ze)
        agree = m*(v['margin']-region['erase']['margin'])<0
        region['agree'] = agree
        if k=='random' and not agree:
            continue
        if k=='local' and agree:
            b = (z+zc)/2
            a = dict(status='ok',**readout(b),**disturbance(z,b))
            a['safe'] = bool(passes(base,a))
            result['actions']['local_blend'] = a
        m16 = rotate('16',.16,d)
        c = estimate(m,m8,m16)
        region['c'] = c
        if c is None:
            continue
        rotate('adaptive',c,d)
        if k=='local' and agree:
            rotate('shared',c,g,-1 if m>0 else 1)
            new = (h.float()+c*h.float().norm()*d).to(h.dtype)
            reserve('tail')
            q = suffix(model,data,new)
            item = dict(status='ok',drift=abs(float(new.double().norm()/h.double().norm())-1),
                        chord=float((new.double()-h.double()).norm()/h.double().norm()),
                        **readout(q),**disturbance(z,q))
            item['safe'] = bool(passes(base,item))
            result['actions']['local_add'] = item
    return result


def decisions(t):
    a = t['actions']
    selected = {}
    for k,u in t['regions'].items():
        local = k=='local'
        if t['base']['token']==YES:
            selected['main' if local else 'random_main'] = a[k+'_8']
        if local and u['agree']:
            selected.update(fixed8=a['local_8'],fixed16=a['local_16'],blend=a['local_blend'])
        if u['c'] is not None:
            if local:
                selected['no_erase'] = a['local_adaptive']
                if u['agree']:
                    selected.update(adaptive=a['local_adaptive'],shared=a['local_shared'],add=a['local_add'])
            elif u['agree']:
                selected['random'] = a['random_adaptive']
    return selected


def summarize(rows,items):
    base = binary(np.array([a['base']['token'] for a in items]))
    y = np.array([1 if r['label']=='yes' else -1 for r in rows])
    ids = np.array([r['image_id'] for r in rows])
    interval = bootstrap(ids)
    tie = np.array([a['base']['tie'] for a in items])
    choices = [decisions(t) for t in items]
    metrics,answers = {},{}
    for name in ['baseline']+METHODS:
        candidates = [s.get(name) for s in choices]
        triggered = np.array([s is not None for s in candidates])
        kept = np.array([bool(s and s['safe'] and s['token']!=t['base']['token'])
                         for t,s in zip(items,candidates)])
        p = np.where(kept,-base,base)
        answers[name] = p
        m = count(y,base,p,triggered,kept,tie)
        accepted = [s for s,k in zip(candidates,kept) if k]
        drift = [s['drift'] for s in accepted if 'drift' in s]
        chord = [s['chord'] for s in accepted if 'chord' in s]
        m.update(risk=m['hurt']/int((base==y).sum()),max_drift=max(drift,default=None),
                 moves=Counter(('T' if b==v else 'F')+('P' if b==1 else 'N')
                               for b,v,h in zip(base,y,kept) if h),
                 net_interval=interval((p==y).astype(int)-(base==y)),
                 mean_chord=float(np.mean(chord)) if chord else None,
                 mean_kl=float(np.mean([s['kl'] for s in accepted])) if accepted else None,
                 proposal_nonbinary=sum(s['token'] not in (YES,NO) for s in candidates if s),
                 proposal_ties=sum(s['tie'] for s in candidates if s))
        metrics[name] = m
    diff = {k:dict(different=int((answers['adaptive']!=p).sum()),
                   **interval((answers['adaptive']==y).astype(int)-(p==y))) for k,p in answers.items()}
    return dict(metrics=metrics,adaptive_minus=diff,active=sum(t['active'] for t in items),
                votes={k:sum(t['regions'][k]['agree'] for t in items if t['active'])
                       for k in ('local','random')})


@torch.inference_mode()
def run(root,previous,out):
    sig = stamp()
    lock = verify_lock(out)
    require(digest(previous/'A/mean.npy')==C['old_mean'],'Lock')
    source,path = paths(root)
    rows = inputs(source,out)
    work = out/'extension'
    work.mkdir()
    save(work/'started.json',sig)
    start = time.monotonic()
    prior = load(out/'refinement-report.json')
    require(prior['lock']==lock,'Refinement lock mismatch')
    used = dict(prior['used'])
    def elapsed():
        return time.monotonic()-start
    def reserve(kind):
        require(used[kind]<C['max_'+kind] and elapsed()+prior['total_seconds']<C['max_seconds'],'Budget')
        used[kind]+=1
    try:
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(path,MODEL['model'])
        require(model.dtype==torch.float16 and model.config.text_config._attn_implementation=='eager','Runtime')
        mean = torch.from_numpy(np.load(previous/'A/mean.npy')).to(model.device)
        items = []
        for i,row in enumerate(rows):
            t = approach(source,row['text'],row['image'],i+600,model,proc,mean,reserve)
            save(work/('trial-%04d.json'%i),t)
            items.append(t)
            if (i+1)%50==0:
                print(i+1,used,round(elapsed(),2),flush=True)
        torch.cuda.synchronize()
        report = summarize(rows,items)
        report.update(signature=sig,seconds=elapsed(),total_seconds=prior['total_seconds']+elapsed(),
                      used=used,peak_bytes=torch.cuda.max_memory_allocated(),images=200,overlap=0)
        save(out/'extension-report.json',report)
        print(report['metrics']['adaptive'])
    except Exception as e:
        save(work/'failure.json',dict(used=used,seconds=elapsed(),error=str(e)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
