"""One decoding loop. The editor sees current activations and past tokens only."""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
from PIL import Image
import torch
from llava_runtime import load_llava, user_prompt
from stage6_external import repo_hook
from . import load, save, stamp, paths, require, digest, source, MODEL, PROMPT, MANIFEST


@torch.inference_mode()
def batch(model, proc, images, rows, editor):
    n = len(images)
    data = proc(text=[user_prompt(proc, PROMPT, True)]*n, images=images,
                padding=True, return_tensors='pt').to(model.device)
    require(data.attention_mask.all() and (data.input_ids==model.config.image_token_index).sum()==576*n,
            'Input lengths')
    lang = model.model.language_model
    if editor:
        editor.start(rows, data.input_ids)
    state = model.model(**data, use_cache=True)
    records = [dict(ids=[], events=[]) for _ in rows]
    for t in range(128):
        h = state[0][:, -1]
        z = model.lm_head(h)
        require(z.isfinite().all(), 'Nonfinite logits')
        choices = z.argmax(-1).tolist()
        if editor:
            editor.step(h, z, choices, records, t)
        for r, c in zip(records, choices):
            if not r['ids'] or r['ids'][-1]!=2:
                r['ids'].append(c)
        if t==127 or all(r['ids'][-1]==2 for r in records):
            break
        state = lang(input_ids=torch.tensor(choices,device=model.device)[:,None],
                     use_cache=True,past_key_values=state.past_key_values)
    return records


def reusable(records,reject):
    return all(event['group'][1] not in reject for r in records for event in r['events'])


def run(root, stage, old, out, name):
    sig = stamp()
    require(digest(old/'live-input.json')==MANIFEST, 'Manifest')
    rows = load(old/'live-input.json')['images']
    require(len(rows)==325, 'Review')
    t = time.monotonic()
    torch.manual_seed(1219)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    hook = editor = None
    upstream = root/'visualsteering-upstream'
    if name in ('revis','transfer'):
        hook, sig['author'] = repo_hook(SimpleNamespace(model=model),upstream/'Revis')
    elif name=='revis31':
        from run_revis_native import load_layer_symbols
        path = upstream/'Revis'
        control, meta = repo_hook(SimpleNamespace(model=model),path)
        control.detach()
        symbols = load_layer_symbols(path)
        v = torch.load(path/'vector/llava15_none_image.pt',map_location='cpu',weights_only=True)
        hook = symbols['MADRSteeringHook_visual_only'](v[31],30,1.1,.2,1.)
        hook.attach(symbols['get_llm_layers_module'](model)[30])
        sig['author'] = dict(meta,layer=30,vector_key=31,alpha=1.1)
    if name=='hullu':
        from .hullu import Hullu
        editor = Hullu(model,upstream/'HulluEdit',sig)
    elif name not in ('base','revis','revis31'):
        from .steer import Editor
        editor = Editor(model,proc,old,out,name,sig)
    if name=='selective':
        from .score import read
        previous,_ = read(out/'sphere')
        sig['previous'] = digest(out/'sphere/finished.json')
        editor.stats['reused_batches'] = 0
    folder = out/name
    folder.mkdir()
    save(folder/'started.json',sig)
    files = {}
    try:
        for start in range(0,len(rows),12):
            part = rows[start:start+12]
            images = []
            for r in part:
                require(set(r)=={'image','idx','block','sha'} and r['image'].startswith('train2014/'),'Images')
                f = source(stage,r)
                require(digest(f)==r['sha'],'Image')
                with Image.open(f) as im:
                    images.append(im.convert('RGB'))
            cached = previous[start:start+len(part)] if name=='selective' else []
            if cached and reusable(cached,editor.reject):
                results = cached
                editor.stats['reused_batches'] += 1
            else:
                results = batch(model,proc,images,part,editor)
            f = folder/f'{start:04d}.json'
            save(f,results)
            files[f.name] = digest(f)
            print(name,start+len(part),round(time.monotonic()-t,2),flush=True)
        seconds = time.monotonic()-t
        save(folder/'finished.json',dict(signature=sig,manifest=MANIFEST,files=files,seconds=seconds,
             peak=torch.cuda.max_memory_allocated(),extra=editor.stats if editor else {}))
    finally:
        if hook:
            hook.detach()


if __name__=='__main__':
    run(*map(Path,sys.argv[1:5]),sys.argv[5])
