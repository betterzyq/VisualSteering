"""Author REVIS module on the frozen native Tilt captioning path."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import torch
from tokennative.control import run
from tokennative.prepare import check, digest, dump, load
from tokennative.revis_panel import REVIS, verify_revis
from tokenselection.validate import prepare

REFERENCE = 'e98bddac1e725a6d188a84aba8b173ea40679ea3056000c1ffd20846025c2a69'
SETUP = 'b93eaa480e6a653b3b15917fad0c2d4e3c54fa8f59e5d2511e820424b4b12330'
PARAMS = dict(layer_idx=27, alpha_vis=2.5, tau_low=0.2, risk_gamma=1.0)


def prepare_shared(root, repo, prior, old, selected, out):
    check(digest(selected/'report.json')==REFERENCE and digest(selected/'val/setup.json')==SETUP,
          'Frozen validation records')
    prepare(root,repo,prior,old,out)
    val = out/'val'
    for suffix in ['.jsonl','.steps.jsonl','.done.json']:
        (val/('tilt'+suffix)).symlink_to(selected/'val'/('tilt'+suffix))
    for suffix in ['.json','.repeat.json','.done.json']:
        (val/'scoring'/('tilt'+suffix)).symlink_to(selected/'val/scoring'/('tilt'+suffix))
    config = load(val/'setup.json')
    check(dict(config,paths=load(selected/'val/setup.json')['paths'])==load(selected/'val/setup.json'),
          'Different native configuration')


class Revis:
    def __init__(self, repo):
        verify_revis(repo)
        source = repo/'steering_utils/llm_layers.py'
        # Avoid the package initializer, which imports unrelated Qwen training dependencies.
        spec = importlib.util.spec_from_file_location('author_revis_layers',source)
        self.author = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.author)
        vector = repo/'vector/llava15_none_image.pt'
        self.vectors = torch.load(vector,map_location='cpu',weights_only=True)[28]
        v = self.vectors['visual']
        check(v.shape==(4096,) and torch.isfinite(v).all() and v.norm()>0,'REVIS vector')
        self.settings = dict(source=REVIS,hook=digest(source),vector=digest(vector),key=28,**PARAMS)

    def attach(self,model):
        layers = self.author.get_llm_layers_module(model)
        check(len(layers)==32 and layers is model.model.layers,'Layer layout')
        self.layer = layers[27]
        self.hook = self.author.MADRSteeringHook_visual_only(vectors=self.vectors,**PARAMS)
        self.hook.attach(self.layer)

    @contextmanager
    def trace(self, model, trial):
        widths = []
        original = model.generate
        def generate(ids,**kw):
            check(kw['num_beams']==3 and kw['max_new_tokens']==64 and kw['do_sample'] is False
                  and kw['use_cache'] and 'logits_processor' not in kw,'Native decoding')
            return original(ids,**kw)
        def observe(module,args,output):
            check(self.hook.handle.id in module._forward_hooks,'Missing REVIS')
            h = output[0] if isinstance(output,tuple) else output
            check(h.ndim==3 and h.shape[0]==3 and h.shape[2]==4096,'Beam layout')
            widths.append(h.shape[1])
        with patch.object(model,'generate',generate), self.layer.register_forward_hook(observe):
            yield
        check(1<=len(widths)<=64 and widths[0]>1 and all(w==1 for w in widths[1:]),'REVIS steps')
        trial.update(hook_calls=len(widths),prefill=widths[0])


def execute(repo,prior,out,revis,limit):
    val = out/'val'
    adapter = Revis(revis)
    lock = dict(method=adapter.settings,setup=digest(val/'setup.json'),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    path = val/'revis.lock.json'
    if not path.exists():
        dump(path,lock)
    check(load(path)==lock,'Different generation receipt')
    run(repo,prior,val,'revis',limit,intervention=adapter)
    adapter.hook.detach()
    verify_revis(revis)


if __name__=='__main__':
    root,repo,prior,old,selected,out = map(Path,sys.argv[1:7])
    if sys.argv[7]=='prepare':
        prepare_shared(root,repo,prior,old,selected,out)
    else:
        execute(repo,prior,out,root/'visualsteering-upstream/Revis',int(sys.argv[7]))
