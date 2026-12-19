"""Branch at the first eligible one-token prediction. No intervention on continuation."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
import torch
from transformers import DynamicCache
from PIL import Image
from llava_runtime import load_llava,user_prompt
from . import load,save,stamp,require,digest,paths,source,PROMPT,MODEL
from .screen import first
from .solve import runner,solve,check,LAYER,EOS


def fork(kv):
    # DynamicCache.update concatenates new entries without modifying the supplied prefix.
    return DynamicCache.from_legacy_cache(tuple((k.detach(),v.detach()) for k,v in kv))


@torch.no_grad()
def continue_ids(model,clean,edited,prefix,original,new,take):
    n = clean.get_seq_length()
    require(n==edited.get_seq_length(),'Cache lengths')
    require(all(torch.equal(a[...,:n-1,:],b[...,:n-1,:]) for x,y in zip(clean,edited)
                for a,b in zip(x,y)),'Only final position may differ')
    require(all(torch.equal(a,b) for i in range(LAYER+1)
                for a,b in zip(clean[i],edited[i])),'No earlier-layer change')
    changed = sum(any(not torch.equal(a,b) for a,b in zip(x,y)) for x,y in zip(clean,edited))
    require(changed>0,'No KV change')
    kv = DynamicCache.from_batch_splits([fork(clean),fork(clean),fork(edited)])
    next_token = torch.tensor([[original],[new],[new]],device=model.device)
    seq = [prefix+[i] for i in [original,new,new]]
    initial = None
    for _ in range(127-len(prefix)):
        take('tokens',3)
        residual = model.model.language_model(input_ids=next_token,use_cache=True,past_key_values=kv)
        logits = model.lm_head(residual.last_hidden_state[:,-1:])[:,0].float()
        if initial is None:
            p,q = logits[1:].log_softmax(-1)
            initial = float((p.exp()*(p-q)).sum())
        next_token = logits.argmax(dim=-1,keepdim=True)
        for row,token in zip(seq,next_token.flatten().tolist()):
            if row[-1]!=EOS:
                row.append(token)
        if all(row[-1]==EOS for row in seq):
            break
    return dict(clean=seq[0],token=seq[1],activation=seq[2],kv_layers=changed,next_kl=initial)


def action(model,proc,image,prefix,origin,vocab,e,threshold,allowed,take,ablate=None):
    # The prefix excludes the risky token. Current logits are recomputed, including EOS.
    with torch.no_grad():
        batch = proc(text=user_prompt(proc,PROMPT,True),images=image,return_tensors='pt').to(model.device)
        ids = torch.cat([batch.input_ids,batch.input_ids.new_tensor([prefix])],dim=1)
        require((ids==model.config.image_token_index).sum()==576,'Image length')
        take('prefills')
        past = model(input_ids=ids[:,:-1],pixel_values=batch.pixel_values,use_cache=True,logits_to_keep=1).past_key_values
        require(past.get_seq_length()==ids.size(1)-1,'Prefix')
    lang = model.model.language_model
    def evaluate(change=None):
        captured = []
        def hook(_,args,out):
            require(out[0].shape==(1,1,4096),'Single position')
            h = out[0].detach().requires_grad_(True) if change is None else change
            captured.append(h)
            return (h,)+out[1:]
        with lang.layers[LAYER].register_forward_hook(hook):
            r = lang(input_ids=ids[:,-1:],past_key_values=fork(past),use_cache=True)
        z = model.lm_head(r.last_hidden_state)[0,0].float()
        return z,captured[0],r.past_key_values
    current,state,cache = evaluate()
    z = current.detach()
    if int(z.argmax())!=origin:
        return dict(status='mismatch')
    target = runner(z,origin,allowed,vocab,e,threshold)
    if target is None:
        return dict(status='no_runner')
    directions = solve(state,current,origin,target)
    clean = fork(cache)
    del current,cache,state
    res = dict(target=target,gap=float(z[origin]-z[target]),trials={},status='guard')
    accepted = {}
    with torch.no_grad():
        for method in ['free','protected']:
            trials = []
            for change,meta in directions.get(method,[]):
                q,_,kv = evaluate(change)
                test = check(z,q,origin,target)
                trials.append(dict(meta,**test))
                if test['safe']:
                    if ablate is not None:
                        accepted[method] = kv
                    elif method=='protected':
                        res.update(status='ok',**continue_ids(model,clean,kv,prefix,origin,target,take))
                    break
            res['trials'][method] = trials
        if ablate is not None:
            res.update(ablate(model,clean,accepted,prefix,origin,target,take))
    return res


def run(root,stage,out,phase):
    sig = stamp()
    require(phase in ['fit','review'],'Phase')
    screen = load(out/'screen.json')
    sig.update(screen=digest(out/'screen.json'))
    threshold = screen['threshold']
    require(threshold is not None and digest(out/'scores.npy')==screen['scores'],'Gate')
    for key,f in [('rows','rows.json'),('lex','vocab.json')]:
        require(digest(out/f)==load(out/'prepare.json')[key],'Alignment')
    rows,values,vocab = load(out/'rows.json'),np.load(out/'scores.npy'),load(out/'vocab.json')
    old = load(out/'vision.json')['time']
    used = Counter()
    if phase=='review':
        report = load(out/'fit-report.json')
        require(report['advance'] and report['receipt']['signature']['screen']==sig['screen'],'Phase gate')
        sig['lock'] = digest(out/'fit-report.json')
        used.update(report['receipt']['used'])
        old = report['receipt']['total']
    queue = []
    for r,v in zip(rows,values):
        if (phase=='fit')!=(r['split']=='fit'):
            continue
        j = first(r['ids'],vocab,v,threshold)
        if j is not None:
            queue.append((r,v,j))
    _,path = paths(root)
    folder = out/phase
    folder.mkdir()
    save(folder/'started.json',sig)
    t = time.monotonic()
    def elapsed():
        return time.monotonic()-t
    def take(key,n=1):
        require(elapsed()+old<1198 and used[key]+n<={'tokens':60000,'prefills':240}[key],'Budget')
        used[key]+=n
    files = {}
    counts = Counter()
    try:
        torch.manual_seed(1219)
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(path,MODEL['model'])
        model.requires_grad_(False)
        require(model.config.text_config._attn_implementation=='eager' and model.dtype==torch.float16,'Backend')
        allowed = {i for word,i in proc.tokenizer.get_vocab().items()
                   if word.startswith('▁') and word[1:].isalpha() and i not in proc.tokenizer.all_special_ids}
        for ix,(r,v,j) in enumerate(queue[:110]):
            file = source(stage,r)
            require(digest(file)==r['sha'],'Image')
            with Image.open(file) as im:
                result = action(model,proc,im.convert('RGB'),r['ids'][:j],r['ids'][j],vocab,v,threshold,allowed,take)
            file = folder/(str(r['id'])+'.json')
            result.update(pos=j)
            save(file,result)
            files[file.name] = digest(file)
            counts[result['status']]+=1
            if ix==0 or (ix+1)%10==0:
                print(ix+1,len(queue),counts,round(elapsed(),1),flush=True)
        torch.cuda.synchronize()
        log = dict(signature=sig,eligible=len(queue),used=used,counts=counts,seconds=elapsed(),
                   total=old+elapsed(),peak=torch.cuda.max_memory_allocated(),files=files)
        save(folder/'finished.json',log)
        print({k:v for k,v in log.items() if k!='files'})
    except Exception as ex:
        save(folder/'failed.json',dict(used=used,seconds=elapsed(),reason=str(ex)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
