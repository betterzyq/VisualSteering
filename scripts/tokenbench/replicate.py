"""Single-process repeat. All arms receive exactly the same batches."""
from pathlib import Path
from types import SimpleNamespace
import time
import sys
import torch
from PIL import Image
from llava_runtime import load_llava
from stage6_external import repo_hook
from run_revis_native import load_layer_symbols
from . import stamp, load, save, digest, require, MODEL, source, paths
from .newpool import N
from .run import batch
from .steer import Editor
from .hullu import Hullu

ARMS = ('base','sphere','suppress','revis','revis31','hullu')
PANEL = '84b18f3bd932631a261397e49739cbd3c06e5b54f4ac53667dbb0b903613dbee'
SCORE = '74d7e2057fb91d2758e874c8a601c48b24037e5dea4d31da05980000b97dfc44'


def mount(model,path,name,sig):
    hook,meta = repo_hook(SimpleNamespace(model=model),path)
    if name=='revis31':
        hook.detach()
        symbols = load_layer_symbols(path)
        v = torch.load(path/'vector/llava15_none_image.pt',map_location='cpu',weights_only=True)
        hook = symbols['MADRSteeringHook_visual_only'](v[31],30,1.1,.2,1.)
        hook.attach(symbols['get_llm_layers_module'](model)[30])
        meta = dict(meta,layer=30,vector_key=31,alpha=1.1)
    sig['author'] = meta
    return hook


def run(root,old,out,*,additional=False):
    sig = stamp()
    require(digest(out/'rows.json')==PANEL and digest(out/'scores.npy')==SCORE,'Frozen panel')
    rows = load(out/'rows.json')
    require(len(rows)==N and [r['idx'] for r in rows]==list(range(N)),'Panel order')
    start = time.monotonic()
    torch.manual_seed(1219)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    upstream = root/'visualsteering-upstream'
    for name in (('restore',) if additional else ARMS):
        t = time.monotonic()
        sub = dict(sig,method=name)
        hook = editor = None
        if name in ('revis','revis31'):
            hook = mount(model,upstream/'Revis',name,sub)
        if name=='hullu':
            editor = Hullu(model,upstream/'HulluEdit',sub)
        if name in ('sphere','suppress','restore'):
            editor = Editor(model,proc,out,old,'sphere',sub,score_hash=SCORE,restore=name!='suppress',
                            suppress=name!='restore')
        folder = out/name
        folder.mkdir()
        save(folder/'started.json',sub)
        files = {}
        try:
            for j in range(0,N,12):
                part = rows[j:j+12]
                images = []
                for r in part:
                    require(set(r)=={'block','idx','image','sha'} and r['image'].startswith('train2014/'),'Schema')
                    f = source(out,r)
                    require(digest(f)==r['sha'],'Image')
                    with Image.open(f) as im:
                        images.append(im.convert('RGB'))
                results = batch(model,proc,images,part,editor)
                f = folder/f'{j:04d}.json'
                save(f,results)
                files[f.name] = digest(f)
                print(name,j+len(part),round(time.monotonic()-t,2),flush=True)
            save(folder/'finished.json',dict(signature=sub,manifest=PANEL,files=files,
                seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),extra=editor.stats if editor else {}))
        finally:
            if hook:
                hook.detach()
    if additional:
        return
    save(out/'complete.json',dict(signature=sig,seconds=time.monotonic()-start,
                                  files={n:digest(out/n/'finished.json') for n in ARMS}))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
