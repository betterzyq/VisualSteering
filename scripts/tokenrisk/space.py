"""Spatially aligned multiscale features and equal-chord token writes."""
import math
import torch
import torch.nn.functional as F
from . import C,require


def split(x):
    require(x.shape==(1,3,672,672),'High resolution')
    return x.reshape(3,2,336,2,336).permute(1,3,0,2,4).reshape(4,3,336,336)


def merge(tokens):
    require(tokens.shape[:2]==(4,576),'Vision features')
    d = tokens.size(-1)
    big = tokens.reshape(2,2,24,24,d).permute(0,2,1,3,4).reshape(48,48,d)
    return big.float().reshape(24,2,24,2,d).mean((1,3)).reshape(576,d)


def axes(h,fine,k):
    # Left Gram solve is small even at the full language width.
    x,y = F.normalize(h.float()),F.normalize(fine.float())
    delta = y-x
    center = (delta-delta.mean(0)).double()
    values,U = torch.linalg.eigh(center@center.T)
    require(values[-k]>1e-9,'Rank')
    V = (U[:,-k:].T@center)/values[-k:,None].sqrt()
    reduced = ((delta.double()@V.T)@V).float()
    def tangent(t):
        u = t-(t*x).sum(1,keepdim=True)*x
        require(u.norm(dim=1).min()>1e-6,'Degenerate')
        return F.normalize(u)
    stats = dict(energy=float(values[-k:].sum()/values.sum()),
                 delta=float(delta.norm(dim=1).mean()),
                 retained=float(reduced.norm()/delta.norm()))
    return tangent(reduced),tangent(delta),stats


def write(h,d,c,add=False):
    x = h.float()
    r = x.norm(dim=1,keepdim=True)
    theta = 2*math.asin(c/2)
    y = x+c*r*d if add else math.cos(theta)*x+math.sin(theta)*r*d
    new = y.to(h.dtype)
    a,b = h.double(),new.double()
    scale = a.norm(dim=1)
    drift = float((b.norm(dim=1)/scale-1).abs().max())
    error = float(((b-a).norm(dim=1)/scale-c).abs().max())
    ok = error<=C['tol'] and (add or drift<=C['tol'])
    return new,dict(status='ok' if ok else 'rounding',drift=drift,error=error,c=c)
