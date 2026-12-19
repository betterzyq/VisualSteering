"""Use upstream HulluEdit on the HF hidden states with a dual PCA solver."""
from dataclasses import fields
import importlib.util
import sys
import numpy as np
import torch
import yaml
from . import digest, require


def dual(x, w, k):
    from scipy.sparse.linalg import eigsh
    if w is None:
        y = x-x.mean(dim=0,keepdim=True)
    else:
        w = w/(w.sum()+1e-12)
        y = (x-(w[:,None]*x).sum(0,keepdim=True))*torch.sqrt(w.clamp_min(0))[:,None]
    y = y.float()
    if len(y)<=k+1:
        return torch.linalg.svd(y,full_matrices=False).Vh[:k].T.to(x.dtype)
    gram = (y@y.T).cpu().numpy()
    if np.max(gram)==0:
        return x.new_zeros((x.shape[-1],k))
    vals, left = eigsh(gram,k=k,which='LA',tol=1e-7,
                       v0=np.random.default_rng(1219).standard_normal(len(y)).astype(np.float32))
    if vals.min()<=0:
        return torch.linalg.svd(y,full_matrices=False).Vh[:k].T.to(x.dtype)
    right = y.T@torch.from_numpy(left[:,::-1].copy()).to(y.device)
    return torch.nn.functional.normalize(right,dim=0).to(x.dtype)


def author(path,sig):
    code = path/'hulluedit/steer.py'
    config = path/'configs/chair_llava15_7b_nullu.yaml'
    require(digest(code)=='385a3d760c6d33a30bfe9fdf1b2861244dc58b4de3323478799c42329ea38880'
            and digest(config)=='a8456123bcf7da9a79b18fea2a7632e176131aa924253c26e3cebb53acd71e9b','HulluEdit')
    spec = importlib.util.spec_from_file_location('author_hullu',code)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    raw = yaml.safe_load(config.read_text())
    require(raw['anchor_layer']==24,'Anchor')
    options = {f.name:raw[f.name] for f in fields(module.HullueditConfig) if f.name in raw}
    sig['author'] = dict(code=digest(code),config=digest(config),options=options)
    return module.HullueditSteerer(module.HullueditConfig(**options))


def edit(engine,v,t,h):
    u = engine.compute_evidence_subspace(v,h)
    p = engine.compute_anti_prior_subspace(t,u)
    return engine.edit_text_hidden(h,u,p).h_edited


class Hullu:
    def __init__(self,model,path,sig):
        import copy
        self.model = model
        self.raw = author(path,sig)
        self.fast = copy.copy(self.raw)
        self.fast._weighted_svd = dual
        self.stats = dict(steps=0,audited=0,disagree=0,changed=0,max_relative_error=0.)
        def capture(_,args,output):
            self.anchor = output[0]
        model.model.language_model.layers[23].register_forward_hook(capture)

    def start(self,rows,ids):
        mask = ids==self.model.config.image_token_index
        self.begin = int(mask[0].nonzero()[0].item())
        self.end = self.begin+576
        require(mask[:,self.begin:self.end].all() and mask.sum()==576*len(rows),'Image span')
        self.stats['vision_start'] = self.begin
        self.text = [None]*len(rows)

    def step(self,h,z,choices,records,t):
        if t==0:
            # Use the local visual fix with the expanded HF image positions.
            self.vis = self.anchor[:,self.begin:self.end].clone()
            self.text = [row[self.end:-1].clone() for row in self.anchor]
        for j,r in enumerate(records):
            if r['ids'] and r['ids'][-1]==2:
                continue
            if t:
                self.text[j] = torch.cat([self.text[j],self.anchor[j,-1:]])
            args = (self.vis[j],self.text[j],h[j])
            q = edit(self.fast,*args)
            new = self.model.lm_head(q[None])[0]
            require(new.isfinite().all(),'Hullu logits')
            best = new.topk(2)
            c = int(new.argmax())
            s = self.stats
            if s['steps']%53==0 or float(best.values[0]-best.values[1])<=.03125:
                ref = edit(self.raw,*args)
                answer = int(self.model.lm_head(ref[None]).argmax())
                s['audited'] += 1
                s['disagree'] += int(answer!=c)
                err = float((ref.float()-q.float()).norm()/ref.float().norm())
                s['max_relative_error'] = max(s['max_relative_error'],err)
                c = answer
            s['steps'] += 1
            s['changed'] += int(c!=choices[j])
            choices[j] = c
