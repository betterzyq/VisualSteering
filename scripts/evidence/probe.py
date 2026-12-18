"""Image-level evidence from pooled regions and global visual activations."""
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import load,save,stamp,require,digest
from .training import SEED,N,M


class Presence(nn.Module):
    def __init__(self):
        super().__init__()
        self.region = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,256),
            nn.GELU(),nn.Dropout(.2),nn.Linear(256,80))
        self.global_read = nn.Sequential(nn.LayerNorm(1024),nn.Dropout(.25),nn.Linear(1024,80))
        self.simple = nn.Sequential(nn.LayerNorm(1024),nn.Dropout(.25),nn.Linear(1024,80))

    def forward(self,x):
        logits = self.region(x[:,1:]).float()
        local = torch.logsumexp(logits,dim=1)-math.log(logits.shape[1])
        return torch.stack([local+self.global_read(x[:,0]).float(),self.simple(x[:,0]).float()],1)


def scale(score,label):
    """Global slope and intercept fitted to disjoint hard negatives and positives."""
    x = np.stack([score,np.ones_like(score)],1).astype(float)
    w = np.array([.5,0.])
    for _ in range(20):
        p = 1/(1+np.exp(-np.clip(x@w,-60,60)))
        h = (x.T*(p*(1-p)))@x+np.eye(2)*.1
        w -= np.linalg.solve(h,x.T@(p-label)+.1*w)
    return w


def class_index(obj):
    return {k:j for j,k in enumerate(sorted(map(int,obj['categories'])))}


def run(out):
    sig = stamp()
    receipt = load(out/'vision.json')
    require(digest(out/'features.npy')==receipt['features'] and
            digest(out/'study.json')==receipt['study'],'Cache')
    study = load(out/'study.json')
    mapping = class_index(study)
    items = study['items']
    labels = np.zeros((N,80),np.float32)
    for i,r in enumerate(items[:N]):
        labels[i,[mapping[k] for k in r['labels']]] = 1
    arr = np.load(out/'features.npy',mmap_mode='c')
    t = time.monotonic()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    x = torch.from_numpy(arr).cuda()
    y = torch.from_numpy(labels).cuda()
    net = Presence().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05,fused=True)
    epochs = 12
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,epochs=epochs,
        steps_per_epoch=N//256,pct_start=.1)
    history = []
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(N,device='cuda').split(256):
            require(time.monotonic()-t+receipt['seconds']<1198,'Training time')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                scores = net(x[idx].float())
                loss = F.binary_cross_entropy_with_logits(scores,y[idx,None,:].expand_as(scores))
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
        history.append(total.item()/(N//256))
        print(epoch,history[-1],round(time.monotonic()-t,2),flush=True)
    net.eval()
    with torch.no_grad():
        scores = torch.cat([net(b.float()) for b in x[N:].split(128)]).cpu().numpy()
    require(np.isfinite(scores).all(),'Finite')
    ids = {v['image']:i for i,v in enumerate(items[N:])}
    rows = study['check']
    stats,weights = [],[]
    label = np.array([q['label']=='yes' for q in rows],float)
    for j in (0,1):
        raw = np.array([scores[ids[q['image']],j,mapping[q['category_id']]] for q in rows])
        slope,offset = scale(raw,label)
        weights.append([float(slope),float(offset)])
        stats.append(float(((raw*slope+offset>0)==label).mean()))
    with (out/'presence.pt').open('xb') as f:
        torch.save(net.cpu().state_dict(),f)
    with (out/'scores.npy').open('xb') as f:
        np.save(f,scores)
    metrics = dict(scale_accuracy=stats,weights=weights,history=history,seconds=time.monotonic()-t,
       peak=torch.cuda.max_memory_allocated(),signature=sig,features=receipt['features'],
       scores=digest(out/'scores.npy'),model=digest(out/'presence.pt'))
    save(out/'fit.json',metrics)
    print(metrics)


if __name__=='__main__':
    run(Path(sys.argv[1]))

