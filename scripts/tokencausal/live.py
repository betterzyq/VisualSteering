"""Generate from the original image prompt. Only the current cache column is writable."""
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from transformers import DynamicCache
from llava_runtime import load_llava,user_prompt
from . import stamp,digest,require,MODEL,source,paths,load,save,PROMPT
from .decode import fork
from .solve import EOS,LAYER,runner,solve,check

MODES = ('base','one','three')


def prepare(out):
    # This is the only entry point in this module allowed to read the archived manifest.
    sig = stamp()
    meta = load(out/'prepare.json')
    require(digest(out/'rows.json')==meta['rows'] and digest(out/'vocab.json')==meta['lex'],'Manifest')
    data = load(out/'rows.json')
    rows = [dict(block=r['block'],image=r['image'],sha=r['sha'],idx=i) for i,r in enumerate(data)
            if r['split'] in ('calibration','validation')]
    require(len(rows)==325,'Review size')
    save(out/'live-input.json',dict(signature=sig,images=rows))


def row_prefix(cache,index):
    return DynamicCache.from_legacy_cache(tuple((k[index:index+1,:,:-1],v[index:index+1,:,:-1]) for k,v in cache))


def patch(cache,index,columns):
    for i,(k,v) in enumerate(columns,LAYER+1):
        cache.key_cache[i][index,:,-1,:].copy_(k)
        cache.value_cache[i][index,:,-1,:].copy_(v)


def attempt(model,cache,index,last,original,vocab,ev,threshold,allowed):
    past = row_prefix(cache,index)
    lang = model.model.language_model
    def call(change):
        states = []
        def hook(_,args,output):
            require(output[0].shape==(1,1,4096),'Position')
            h = output[0].detach().requires_grad_() if change is None else change
            states.append(h)
            return (h,)+output[1:]
        with lang.layers[LAYER].register_forward_hook(hook):
            result = lang(input_ids=last,past_key_values=fork(past),use_cache=True)
        return model.lm_head(result[0])[0,0].float(),states[0],result.past_key_values
    with torch.enable_grad():
        z,h,_ = call(None)
        if int(z.detach().argmax())!=original:
            return dict(status='mismatch'),None
        target = runner(z.detach(),original,allowed,vocab,ev,threshold)
        if target is None:
            return dict(status='no_runner'),None
        steps = solve(h,z,original,target).get('protected',[])
    for q,meta in steps:
        new,_,kv = call(q)
        guard = check(z,new,original,target)
        if guard['safe']:
            cols = [(k[0,:,-1,:].clone(),v[0,:,-1,:].clone()) for k,v in list(kv)[LAYER+1:]]
            return dict(status='ok',selected=int(new.argmax()),**meta,**guard),cols
    return dict(status='guard'),None


def targets(names,count):
    return [k for k in names if (k=='one' and count==0) or (k=='three' and count<3)]


@torch.no_grad()
def batch(model,proc,images,values,vocab,threshold,allowed,clock):
    n = len(images)
    data = proc(text=[user_prompt(proc,PROMPT,True)]*n,images=images,padding=True,
                return_tensors='pt').to(model.device)
    require(data.attention_mask.all() and (data.input_ids==model.config.image_token_index).sum()==576*n,
            'Input lengths')
    out = model(**data,use_cache=True,logits_to_keep=1)
    kv = out.past_key_values
    last = data.input_ids[:,-1:]
    z = out.logits[:,-1]
    del out
    histories = [dict(events=[],**{k:[] for k in MODES}) for _ in range(n)]
    branches = [(j,list(MODES)) for j in range(n)]
    for t in range(128):
        clock(len(branches))
        chosen = z.argmax(-1).tolist()
        parent = list(range(len(branches)))
        changes = []
        for j,(i,names) in enumerate(list(branches)):
            record = histories[i]
            original = chosen[j]
            item = vocab.get(str(original))
            active = targets(names,len(record['events']))
            if (not active or item is None or values[i,item['idx']]>=threshold or
                    (record[names[0]] and record[names[0]][-1]==EOS)):
                continue
            result,cols = attempt(model,kv,j,last[j:j+1],original,vocab,values[i],threshold,allowed)
            record['events'].append(dict(result,t=t,original=original))
            if cols is None:
                continue
            dest = j
            if active!=names:
                branches[j] = (i,[k for k in names if k not in active])
                dest = len(branches)
                branches.append((i,active))
                parent.append(j)
                chosen.append(original)
            chosen[dest] = result['selected']
            changes.append((dest,cols))
        if len(parent)!=len(z):
            kv.batch_select_indices(torch.tensor(parent,device=model.device))
        for index,cols in changes:
            patch(kv,index,cols)
        require(len(branches)<=3*n,'Branches')
        for (i,names),token in zip(branches,chosen):
            for k in names:
                row = histories[i][k]
                if not row or row[-1]!=EOS:
                    row.append(token)
        if t==127 or all(h[k][-1]==EOS for h in histories for k in MODES):
            break
        last = torch.tensor(chosen,device=model.device)[:,None]
        state = model.model.language_model(input_ids=last,use_cache=True,past_key_values=kv)
        z = model.lm_head(state[0][:,-1]).float()
    for r in histories:
        require(len(r['events'])<=3 and all(len(r[k])<=128 and 2 not in r[k][:-1] for k in MODES),'Stops')
        if r['events']:
            ev = r['events'][0]
            pos = ev['t']
            for k in ['one','three']:
                require(r[k][:pos]==r['base'][:pos] and r[k][pos]==ev.get('selected',ev['original']),'Common prefix')
        else:
            require(r['one']==r['three']==r['base'],'Unchanged')
    return histories


def run(root,stage,out):
    sig = stamp()
    data = load(out/'live-input.json')['images']
    gate = load(out/'screen.json')
    require(len(data)==325 and digest(out/'scores.npy')==gate['scores'] and gate['threshold']==-2,'Frozen inputs')
    require(digest(out/'vocab.json')==load(out/'prepare.json')['lex'],'Vocabulary')
    sig.update(manifest=digest(out/'live-input.json'),gate=digest(out/'screen.json'))
    work = out/'live'
    work.mkdir()
    save(work/'started.json',sig)
    values = np.load(out/'scores.npy')
    vocab = load(out/'vocab.json')
    t = time.monotonic()
    used = 0
    def elapsed():
        return time.monotonic()-t
    def clock(n):
        nonlocal used
        used+=n
        require(used<=325*3*128 and elapsed()<518,'Decode budget')
    files = {}
    try:
        torch.manual_seed(1219)
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(paths(root)[1],MODEL['model'])
        model.requires_grad_(False)
        allowed = {i for word,i in proc.tokenizer.get_vocab().items()
                   if word.startswith('▁') and word[1:].isalpha() and i not in proc.tokenizer.all_special_ids}
        count = 0
        for start in range(0,len(data),6):
            rows = data[start:start+6]
            images = []
            for r in rows:
                require(set(r)=={'image','idx','block','sha'},'Online schema')
                file = source(stage,r)
                require(digest(file)==r['sha'],'Image')
                with Image.open(file) as im:
                    images.append(im.convert('RGB'))
            states = batch(model,proc,images,values[[r['idx'] for r in rows]],vocab,gate['threshold'],allowed,clock)
            file = work/('%04d.json'%start)
            save(file,states)
            files[file.name] = digest(file)
            count+=len(rows)
            if start%30==0 or count==len(data):
                print(count,used,round(elapsed(),2),flush=True)
        stats = dict(signature=sig,seconds=elapsed(),tokens=used,images=count,peak=torch.cuda.max_memory_allocated(),
                     files=files)
        save(work/'finished.json',stats)
        print({k:v for k,v in stats.items() if k!='files'})
    except Exception as ex:
        save(work/'failure.json',dict(tokens=used,reason=str(ex),seconds=elapsed(),files=files))
        raise


if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]](*map(Path,sys.argv[2:]))
