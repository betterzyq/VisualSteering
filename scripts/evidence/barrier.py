"""Closed-form first crossing on a view plane. No graded correctness assumptions."""
import math
import numpy as np
from last31 import YES,NO
from last31.metrics import disturbance
from paired.run import readout
from . import C,require

EPS = 1.e-5


def coordinates(x,y,a):
    """x and y unit, a gives the signed margin on this sphere."""
    xy = float(np.clip(x@y,-1,1))
    v = y-xy*x
    length = np.linalg.norm(v)
    if length<1e-10:
        return None
    u = v/length
    end = math.atan2(length,xy)
    alpha,beta = float(a@x),float(a@u)
    r = math.hypot(alpha,beta)
    if alpha>=0 or r<.0625:
        return None
    phase = math.atan2(beta,alpha)
    t = (phase-math.acos(.0625/r))%(2*math.pi)
    if t>end+1e-9:
        return None
    return u,t,end


def propose(h,g,axis,sign):
    h,g = h.astype(float),g.astype(float)
    radius = np.linalg.norm(h)
    require(radius>0 and np.linalg.norm(g)>0,'Norm')
    x,y = h/radius,g/np.linalg.norm(g)
    p = coordinates(x,y,axis*(sign*radius/math.sqrt(radius**2/len(h)+EPS)))
    if p is None:
        return {}
    u,t,end = p
    return dict(arc=radius*(x*math.cos(t)+u*math.sin(t)),
                additive=radius*(x+u*math.sin(t)),
                middle=radius*(x*math.cos(end/2)+u*math.sin(end/2)))


def measure(head,h,logits,binary,ties):
    eligible = (binary[:,0]*binary[:,1]==-1)&~ties.any(axis=1)
    results = {}
    idx = np.flatnonzero(eligible)
    if not len(idx):
        return results
    origins = h[idx,2,0].astype(float)
    old = head.vocab(origins)
    matched = old.argmax(1)==logits[idx,0].argmax(1)
    tasks = []
    for j,i in enumerate(idx):
        pair = h[i,2]
        changes = propose(*pair,head.axis,binary[i,1])
        results[int(i)] = dict(parity=bool(matched[j]),
                                gap_error=abs(float(old[j,YES]-old[j,NO])-
                                              float(logits[i,0,YES]-logits[i,0,NO])),actions={})
        for key,q in changes.items():
            tasks.append((j,i,key,q.astype(np.float16).astype(float)))
    if not tasks:
        return results
    new = head.vocab(np.stack([q for _,_,_,q in tasks]))
    for (j,i,key,q),z in zip(tasks,new):
        base = origins[j]
        c = float(np.linalg.norm(q-base)/np.linalg.norm(base))
        drift = abs(float(np.linalg.norm(q)/np.linalg.norm(base))-1)
        a = dict(**readout(z),**disturbance(logits[i,0],z),chord=c,drift=drift)
        a['ok'] = bool(matched[j] and a['token']==int(logits[i,1].argmax()) and not a['tie'] and
                       a['kl']<=C['kl'] and a['abs_mass_change']<=C['mass'] and c<=.2 and
                       (key=='additive' or drift<=.0005))
        results[int(i)]['actions'][key] = a
    return results
