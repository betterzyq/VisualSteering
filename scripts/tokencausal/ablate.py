"""Replay four cache states on every gradient-eligible position, without changing the gate."""
from collections import Counter
from pathlib import Path
import time
import sys
import torch
import numpy as np
from PIL import Image
from transformers import DynamicCache
from llava_runtime import load_llava
from . import stamp,digest,require,MODEL,source,paths,load,save,groups
from .decode import action,fork,EOS


@torch.no_grad()
def branch(model,clean,accepted,prefix,original,new,take):
    names = ['clean','direct','protected','free']
    kv = DynamicCache.from_batch_splits([fork(accepted.get(k,clean)) for k in names])
    initial = [original,new]+[new if k in accepted else original for k in names[2:]]
    seq = [prefix+[t] for t in initial]
    x = torch.tensor(initial,device=model.device)[:,None]
    for _ in range(127-len(prefix)):
        take('tokens',4)
        h = model.model.language_model(input_ids=x,use_cache=True,past_key_values=kv)[0]
        x = model.lm_head(h[:,-1]).argmax(-1,keepdim=True)
        for a,t in zip(seq,x.flatten().tolist()):
            if a[-1]!=EOS:
                a.append(t)
        if all(a[-1]==EOS for a in seq):
            break
    for j,key in enumerate(names[2:],2):
        require(key in accepted or seq[j]==seq[0],'Fallback parity')
    return dict(status='replayed',sequences=dict(zip(names,seq)))


def run(root,stage,out,phase):
    sig = stamp()
    require(phase in ['fit','review'],'Phase')
    folder = out/phase
    work = out/(phase+'-ablation')
    base = load(folder/'finished.json')
    sig.update(original=digest(folder/'finished.json'))
    used = Counter()
    old = 0.
    if phase=='review':
        require(load(out/'fit-report.json')['advance'],'Main gate')
        prev = load(out/'fit-ablation/finished.json')
        used.update(prev['used'])
        old = prev['total']
    rows = load(out/'rows.json')
    values = np.load(out/'scores.npy')
    vocab = load(out/'vocab.json')
    screen = load(out/'screen.json')
    require(base['signature']['screen']==digest(out/'screen.json') and
            digest(out/'scores.npy')==screen['scores'],'Inputs')
    queue = []
    for r,e in zip(rows,values):
        f = folder/(str(r['id'])+'.json')
        if f.name not in base['files']:
            continue
        require(digest(f)==base['files'][f.name],'Previous')
        case = load(f)
        if 'trials' in case:
            queue.append((r,e,case))
    work.mkdir()
    save(work/'started.json',sig)
    t = time.monotonic()
    def elapsed():
        return time.monotonic()-t
    def take(key,n=1):
        require(old+elapsed()<648 and used[key]+n<={'tokens':42000,'prefills':180}[key],'Run cap')
        used[key]+=n
    files = {}
    try:
        torch.manual_seed(1219)
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(paths(root)[1],MODEL['model'])
        model.requires_grad_(False)
        allowed = {i for word,i in proc.tokenizer.get_vocab().items()
                   if word.startswith('▁') and word[1:].isalpha() and i not in proc.tokenizer.all_special_ids}
        for j,(r,v,case) in enumerate(queue):
            p = case['pos']
            file = source(stage,r)
            require(digest(file)==r['sha'],'Hash')
            with Image.open(file) as im:
                result = action(model,proc,im.convert('RGB'),r['ids'][:p],r['ids'][p],vocab,v,
                                screen['threshold'],allowed,take,ablate=branch)
            result['same'] = (result.get('trials')==case['trials'] and result.get('target')==case['target'])
            dest = work/(str(r['id'])+'.json')
            save(dest,result)
            files[dest.name] = digest(dest)
            if (j+1)%10==0 or not j:
                print(phase,j+1,len(queue),round(elapsed(),1),flush=True)
        log = dict(signature=sig,used=used,n=len(queue),seconds=elapsed(),total=old+elapsed(),
                   peak=torch.cuda.max_memory_allocated(),files=files)
        save(work/'finished.json',log)
        print({k:v for k,v in log.items() if k!='files'})
    except Exception as ex:
        save(work/'failure.json',dict(used=used,seconds=elapsed(),reason=str(ex)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
