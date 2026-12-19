"""Local derivative projection, equal-radius step and full-vocabulary guards."""
import torch
from last31.metrics import disturbance
from . import require

LAYER = 18
EOS = 2


def runner(z,origin,allowed,vocab,e,threshold):
    top = torch.topk(z,11).indices.tolist()
    if top[0]!=origin or z[top[0]]==z[top[1]]:
        return None
    old = vocab[str(origin)]['label']
    for t in [i for i in top if i!=EOS][:10]:
        if t==origin or t not in allowed:
            continue
        item = vocab.get(str(t))
        if item and (item['label']==old or e[item['idx']]<threshold):
            continue
        if float(z[origin]-z[t])>4:
            return None
        return t
    return None


def axes(x,raw,guard):
    tangent = raw-(raw@x)*x
    A = guard-(guard@x)[:,None]*x
    q = torch.linalg.qr(A.T,mode='reduced').Q
    return {'free':tangent,'protected':tangent-q@(q.T@tangent)}


def solve(state,z,origin,target):
    # Protect eight likely words and EOS relative to the most likely protected word.
    others = [i for i in z.topk(11).indices.tolist() if i not in (origin,target,EOS)][:8]
    require(len(others)==8,'Competitors')
    def grad(a,b,last=False):
        return torch.autograd.grad(z[a]-z[b],state,retain_graph=not last)[0].flatten().float()
    raw = grad(target,origin)
    guard = torch.stack([grad(k,others[0],k==EOS) for k in others[1:]+[EOS]])
    x = state.detach().float().flatten()
    r = x.norm()
    x = x/r
    gap = float((z[origin]-z[target]).detach())
    result = {}
    for name,d in axes(x,raw,guard).items():
        slope = d.norm()*r
        if not slope.isfinite() or float(slope)<=1.e-8:
            continue
        u = d/d.norm()
        theta = (gap+.125)/slope
        proposed = []
        for scale in [1.,1.5,2.,3.]:
            t = theta*scale
            if t>.121:
                break
            q = (r*(x*t.cos()+u*t.sin())).to(state.dtype).view_as(state)
            drift = float(abs(q.float().norm()/r-1))
            chord = float((state.detach().float()-q.float()).norm()/r)
            if drift<=.0005 and chord<=.12:
                proposed.append((q,dict(chord=chord,drift=drift,scale=scale)))
        result[name] = proposed
    return result


def check(a,b,old,new):
    a,b = a.detach().float(),b.detach().float()
    top = b.topk(2)
    change = bool(top.indices[0]==new and top.values[0]>top.values[1])
    eos = float(abs(b.softmax(0)[EOS]-a.softmax(0)[EOS]))
    stat = disturbance(a.cpu().numpy(),b.cpu().numpy(),old,new)
    return dict(kl=float(stat['kl']),mass=float(stat['abs_mass_change']),eos=eos,
        changed=change,safe=bool(change and stat['kl']<=.025 and eos<=.002))
