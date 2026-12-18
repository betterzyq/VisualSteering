"""Keep the full visual grid. Replay the language stack with sparse changes only."""
from contextlib import ExitStack
from collections import Counter
from pathlib import Path
import time
import sys
import numpy as np
import torch
import transformers
from PIL import Image
from paired.run import readout
from last31.metrics import disturbance
from localview.measure import salience
from llava_runtime import load_llava
from . import C,GROUPS,MODEL,active,paths,save,load,stamp,require,digest,YES,NO
from .space import split,merge,axes,write


def capture(model,batch,row,reserve):
    ids = batch.input_ids[0]
    visual, = torch.where(ids==model.config.image_token_index)
    require(len(visual)==576 and ids[-1]==29901,'Prompt')
    end = int(visual[-1])+1
    obj = ids.new_tensor(row['ids'])
    pos, = torch.where((ids[end:].unfold(0,len(obj),1)==obj).all(1))
    require(len(pos)==1 and int(pos[0])>0,'Object position')
    start = int(pos[0])
    maps = []
    embeddings = []
    def inspect(module,args,kw):
        embeddings.append(kw['inputs_embeds'].clone())
    def att(module,args,output):
        maps.append(salience(output[1][0,:,end:].index_select(-1,visual),start))
    lang = model.model.language_model
    with ExitStack() as stack:
        stack.callback(lang.register_forward_pre_hook(inspect,with_kwargs=True).remove)
        for i in C['taps']:
            stack.callback(lang.layers[i].self_attn.register_forward_hook(att).remove)
        reserve('prefills')
        z = model(**batch,use_cache=True,logits_to_keep=1).logits[0,-1].float().cpu().numpy()
    require(len(embeddings)==1 and len(maps)==3,'Hooks')
    return z,embeddings[0],visual,torch.stack(maps).mean(0)


def eligible(a):
    return bool(a['status']=='ok' and not a['tie'] and a['token'] in (YES,NO)
                and a['kl']<=C['kl'] and a['abs_mass_change']<=C['mass'])


def trial(source,model,proc,row,reserve,zero):
    p = source/'images'/row['image']
    require(digest(p)==row['sha'],'Image')
    with Image.open(p) as im:
        rgb = im.convert('RGB')
        batch = proc(text=row['prompt'],images=rgb,padding=True,return_tensors='pt').to(model.device)
        pix = proc.image_processor(images=rgb,size={'shortest_edge':672},
            crop_size={'height':672,'width':672},return_tensors='pt').pixel_values.to(model.device)
    z,H,visual,score = capture(model,batch,row,reserve)
    base = readout(z)
    require(base=={k:row[k] for k in base},'Cached first token or margin')
    def replay(inputs):
        reserve('prefills')
        out = model.model.language_model(inputs_embeds=inputs,attention_mask=batch.attention_mask,
                                        use_cache=True)
        return model.lm_head(out[0][:,-1:])[0,-1].float().cpu().numpy()
    if zero:
        require(np.array_equal(z,replay(H)),'No-change replay')
    reserve('tiles',4)
    fine = merge(torch.stack(model.model.get_image_features(pixel_values=split(pix))))
    rng = np.random.default_rng([C['seed'],row['index'],int(row['sha'][:8],16)])
    top = torch.argsort(score,descending=True,stable=True)[:C['tokens']]
    rnd = top.new_tensor(rng.permutation(576)[:C['tokens']])
    result = dict(index=row['index'],base=base,zero=zero,actions={},regions={},
                  overlap=int(torch.isin(top,rnd).sum()))
    for name,idx in [('top',top),('random',rnd)]:
        positions = visual[idx]
        h = H[0,positions]
        d,full,stats = axes(h,fine[idx],C['k'])
        result['regions'][name] = dict(stats,score=float(score[idx].mean()))
        def apply(key,axis,chord,add=False):
            change,meta = write(h,axis,chord,add)
            if meta['status']=='ok':
                trial_input = H.clone()
                trial_input[0,positions] = change
                u = replay(trial_input)
            else:
                u = z
            item = dict(meta,**readout(u),**disturbance(z,u))
            item['safe'] = eligible(item)
            result['actions'][key] = item
        for c in C['chords']:
            apply(name+str(round(100*c)),d,c)
        apply(name+'_reverse',-d,C['chords'][-1])
        if name=='top':
            perm = top.new_tensor(rng.permutation(len(top)))
            shuffled,_,_ = axes(h,fine[idx[perm]],C['k'])
            apply('shuffle',shuffled,.44)
            apply('full',full,.44)
            apply('add',d,.44,True)
    return result


@torch.inference_mode()
def run(base,out,phase):
    start = time.monotonic()
    sig = stamp()
    audit = load(out/'audit.json')
    source,path = paths(base)
    prior = 0.
    used = Counter()
    require(phase in ['calibration','review'],'Phase')
    groups = GROUPS[:1]
    if phase=='review':
        lock = load(out/'lock.json')
        last = load(out/'calibration/finished.json')
        require(lock['advance'] and lock['measurement']==digest(out/'calibration/finished.json')
                and sig['config10']==last['signature']['config10'],'No eligible policy')
        sig['lock'] = digest(out/'lock.json')
        groups = GROUPS[1:]
        prior = last['seconds']
        used.update(last['used'])
    work = out/phase
    work.mkdir()
    save(work/'started.json',sig)
    def elapsed():
        return time.monotonic()-start
    def reserve(k,n=1):
        require(used[k]+n<=C[k] and prior+elapsed()<C['max_seconds'],'Budget')
        used[k]+=n
    try:
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(path,MODEL['model'])
        require(model.dtype==torch.float16 and
                model.config.text_config._attn_implementation=='eager','Runtime')
        files = {}
        for group in groups:
            file = out/(group+'.json')
            require(audit['groups'][group]['digest']==digest(file),'Inputs')
            rows = [r for r in load(file) if active(r)]
            for i,r in enumerate(rows):
                t = trial(source,model,proc,r,reserve,i<(C['pilot'] if phase=='calibration' else 1))
                name = '%s-%04d.json'%(group,r['index'])
                save(work/name,t)
                files[name] = digest(work/name)
                if (i+1)%20==0 or i+1==C['pilot'] or i+1==len(rows):
                    print(group,i+1,len(rows),dict(used),round(elapsed(),2),flush=True)
        torch.cuda.synchronize()
        save(work/'files.json',files)
        receipt = dict(signature=sig,used=used,seconds=elapsed(),total_seconds=prior+elapsed(),
                       files=digest(work/'files.json'),peak=torch.cuda.max_memory_allocated(),
                       gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                       transformers=transformers.__version__)
        save(work/'finished.json',receipt)
        print(receipt)
    except Exception as e:
        save(work/'failure.json',dict(used=used,seconds=elapsed(),error=str(e)))
        raise


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
