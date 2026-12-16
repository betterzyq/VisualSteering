"""Analytic cap optimum and FP16 post-write checks for one frozen input."""
import numpy as np
from numpy.linalg import norm
from clk.geometry import drift
from . import F


def check(h,P,U,g):
    if h.ndim!=1 or h.shape!=g.shape or U.ndim!=2 or P.ndim!=2 or len(P)!=len(h) or len(U)!=len(h):
        raise ValueError('Invalid dimensions')
    if not all(np.isfinite(t).all() for t in (h,P,U,g)):
        raise ValueError('Nonfinite')
    if not np.array_equal(h.astype(np.float16).astype(float),h):
        raise ValueError('Need original FP16 activation')
    if (norm(U.T@U-np.eye(U.shape[1]))>1e-8 or norm(P.T@P-np.eye(P.shape[1]))>1e-8 or
            norm(P.T@U)>1e-8):
        raise ValueError('Invalid bases')


def cap(h,U,g):
    z,a = U.T@h,U.T@g
    r,s = norm(z),norm(a)
    if U.shape[1]<2 or min(r,s)<=1e-12:
        return h,'degenerate'
    e,u = z/r,a/s
    c = np.clip(e@u,-1.,1.)
    w = u-c*e
    if norm(w)<=1e-10:
        return h,'aligned' if c>0 else 'ambiguous'
    angle = min(2*np.arcsin(min(1.,F['proposal']*norm(h)/(2*r))),np.arctan2(norm(w),c))
    return h+U@(r*(e*np.cos(angle)+w/norm(w)*np.sin(angle))-z),'proposal'


def reachable(h,U,d,eps):
    # Independent scalar bound, including a possible antipodal optimum.
    z,a = U.T@h,U.T@d
    r,s = norm(z),norm(a)
    start = d@h
    rise = 0.
    if min(r,s)>1e-12:
        angle = np.arccos(np.clip(-np.sign(start)*(z@a)/(r*s),-1.,1.))
        limit = 2*np.arcsin(min(1.,F['proposal']*norm(h)/(2*r)))
        rise = r*s*(np.cos(max(0.,angle-limit))-np.cos(angle))
    scale = np.sqrt(np.mean(h*h)+eps)
    return dict(initial=start/scale,opposite_max=(rise-abs(start))/scale,
                crosses=bool(rise>abs(start)))


def rounded(h,proposal,P,U,g,linear):
    log = dict(proposal=drift(h,proposal,P,U),proposal_gain=g@(proposal-h))
    with np.errstate(over='ignore'):
        out = proposal.astype(np.float16).astype(float)
    if not np.isfinite(out).all():
        return h,dict(log,status='nonfinite',violations=['nonfinite'])
    m = drift(h,out,P,U)
    gain = g@(out-h)
    violations = []
    if not 0<m['step']<=F['rho']:
        violations.append('step')
    if gain<=0:
        violations.append('gain')
    if not linear and m['norm']>F['norm_tol']:
        violations.append('norm')
    for key in ('protection','complement'):
        if m[key]>F['projection_tol']:
            violations.append(key)
    log.update(status='rejected' if violations else 'written',candidate=m,candidate_gain=gain,
               quantization=norm(out-proposal)/norm(h),violations=violations,
               actual_gain=0. if violations else gain)
    return (h if violations else out),log


def budget_step(h,P,U,g,*,enabled=True,length=None):
    if not enabled:
        return h,{'status':'disabled'}
    h,P,U,g = (np.asarray(t,dtype=float) for t in (h,P,U,g))
    check(h,P,U,g)
    if length is None:
        proposal,status = cap(h,U,g)
        if status!='proposal':
            return h,dict(status=status)
    else:
        v = U@(U.T@g)
        if norm(v)<=1e-12 or length<=0:
            return h,dict(status='degenerate')
        proposal = h+length*v/norm(v)
    return rounded(h,proposal,P,U,g,length is not None)
