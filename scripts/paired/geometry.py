"""Attention redistribution tangents and equal-radius finite actions."""
import math
import torch
from . import C, require

ANGLE = 2 * math.asin(C['chord']/2)
ENDPOINTS = {'semantic+': (1, 0), 'semantic-': (-1, 0),
             'focus+': (0, 1), 'focus-': (0, -1)}


def axes(h, weights, values, scores, projection):
    """weights: heads x patches. values: heads x patches x head_dim."""
    a, v, s = weights.float(), values.float(), scores.float()
    mass = a.sum(-1, keepdim=True)
    a = torch.where(mass >= C['min_mass'], a, 0.)
    p = a / mass.clamp_min(C['min_mass'])
    std = s.std(unbiased=False)
    semantic = ((s-s.mean()) / std.clamp_min(C['epsilon'])).clamp(-C['clip'], C['clip'])
    focus = (p+C['epsilon']).log()
    f = torch.stack([semantic.expand_as(p), focus])
    centered = f - (p*f).sum(-1, keepdim=True)
    dv = torch.einsum('ahp,hpd->ahd', centered*a, v).flatten(1)
    raw = dv @ projection.float().T
    require(torch.isfinite(raw).all() and h.norm() > 0, 'Invalid geometry')
    x = h.float() / h.float().norm()
    basis = []
    for d in raw:
        u = d - x.dot(d)*x
        for old in basis:
            u = u - old.dot(u)*old
        if u.norm() <= max(C['epsilon'], C['rank_rtol']*d.norm().item()):
            basis.append(torch.zeros_like(d))
        else:
            u = u/u.norm()
            require(u.dot(d) > 0 and x.dot(u).abs() < 1e-5, 'Tangent sign')
            basis.append(u)
    require(basis[0].dot(basis[1]).abs() < 1e-5, 'Tangent independence')
    stats = dict(mass=mass.mean().item(), active=int((mass >= C['min_mass']).sum()),
                 entropy=float(-(p*focus).sum(1).mean()), score_std=std.item(),
                 score_p95=s.quantile(.95).item(), raw_norm=raw.norm(dim=1).tolist(),
                 rank=sum(int(u.any()) for u in basis))
    return torch.stack(basis), stats


def rotate(h, basis, coords, angle):
    x = h.float()
    radius = x.norm()
    w = basis.new_tensor(coords)
    if (basis[w != 0].norm(dim=1) == 0).any():
        return h, dict(status='degenerate')
    direction = (w/w.norm()) @ basis
    y = (math.cos(angle)*x + math.sin(angle)*radius*direction).to(h.dtype)
    z = y.double()
    drift = abs((z.norm()/h.double().norm()).item()-1)
    chord = ((z-h.double()).norm()/h.double().norm()).item()
    measured = math.acos(torch.nn.functional.cosine_similarity(
        z, h.double(), dim=0).clamp(-1, 1).item())
    ok = (drift <= C['norm_tol'] and abs(chord-2*math.sin(angle/2)) <= C['chord_atol']
          and abs(measured-angle) <= C['angle_atol'])
    return (y if ok else h), dict(status='ok' if ok else 'rounding', drift=drift,
                                  chord=chord, angle=measured, target=angle)


def checks():
    return (('zero', None, 0.),)*4 + (
        ('half_semantic', (1, 0), ANGLE/2), ('half_focus', (0, 1), ANGLE/2),
        ('mixed+', (1, 1), ANGLE), ('mixed-', (-1, -1), ANGLE))
