"""Visual value spaces and first-token sensitivity geometry."""
import math
import numpy as np
import torch
from . import CFG, OLD, require


def unit(t):
    require(t.norm().item() > 1e-9 and torch.isfinite(t).all(), 'Degenerate vector')
    return t/t.norm()


def tangent(x, v):
    return v - (v@x).unsqueeze(-1)*x


def spaces(a, v, s, W, which):
    """Rows are separate contributions. Their sums recover semantic D in the head case."""
    mass = a.sum(-1, keepdim=True)
    a = torch.where(mass >= OLD['min_mass'], a, 0.)
    p = a / mass.clamp_min(OLD['min_mass'])
    if which == 'head':
        sem = ((s-s.mean()) / s.std(unbiased=False).clamp_min(OLD['epsilon'])).clamp(-3,3)
        f = torch.stack([sem.expand_as(a),(p+OLD['epsilon']).log()])
        z = a*(f-(p*f).sum(-1,keepdim=True))
        dv = torch.einsum('nhp,hpd->nhd',z,v)
        return torch.einsum('nhd,ohd->nho', dv,W.view(W.size(0),len(a),-1)).flatten(0,1)
    require(which == 'patch', 'Unknown space')
    dv = a[:,:,None]*(v-(p[:,:,None]*v).sum(1,keepdim=True))
    return dv.transpose(0,1).flatten(1)@W.T


def projection(x, mat, g):
    mat = tangent(x, mat)
    norms = mat.norm(dim=1)
    keep = norms > OLD['epsilon']
    require(keep.any(), 'No visual directions')
    V = (mat[keep] / norms[keep,None]).double()
    gram = V@V.T
    gram.diagonal().add_(CFG['damping'])
    r = (torch.linalg.solve(gram, V@g.double())@V).float()
    return unit(tangent(x,r))


def random_projection(x, g, r, index):
    """Project onto an isotropic rank r plane within x-perp, sampling only the result."""
    g = unit(tangent(x,g))
    rng = np.random.default_rng([CFG['seed'], index, r])
    p = rng.beta(r/2, (len(x)-1-r)/2)
    noise = torch.as_tensor(rng.normal(size=len(x)), device=x.device, dtype=x.dtype)
    t = unit(tangent(g,tangent(x,noise)))
    return unit(math.sqrt(p)*g + math.sqrt(1-p)*t)


def direction(g, x):
    return unit(tangent(x,g))


def evidence(a,s):
    weighted = ((a@s)/a.sum(1).clamp_min(1e-6)).mean()
    return dict(level=float(s.mean()), peak=float(s.quantile(.95)), scale=float(s.std(unbiased=False)),
                contrast=float(weighted-s.mean()), mass=float(a.sum(-1).mean()))
