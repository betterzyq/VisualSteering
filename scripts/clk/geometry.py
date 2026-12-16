"""Single-step controller. Inputs are the two synchronized natural activations."""
from dataclasses import dataclass
import numpy as np
from numpy.linalg import norm

from .fit import Boundary, C


def rotate(h,U,g,b,target,rho):
    h,U,g = (np.asarray(v,dtype=float) for v in (h,U,g))
    if h.ndim!=1 or h.shape!=g.shape or U.ndim!=2 or len(U)!=len(h):
        raise ValueError('Invalid dimensions')
    if U.shape[1]<2 or not np.allclose(U.T@U,np.eye(U.shape[1]),rtol=0,atol=1e-8):
        raise ValueError('Invalid edit basis')
    if rho<0 or not all(np.isfinite(v).all() for v in (h,U,g,b,target,rho)):
        raise ValueError('Invalid data')
    gap = target-(g@h+b)
    if gap<=0:
        return h,'safe'
    z,a = U.T@h,U.T@g
    r,s = norm(z),norm(a)
    if min(r,s)<1e-12:
        return h,'degenerate'
    axis = a/s
    along = axis@z
    t = along+gap/s
    if t>r+1e-11*max(1,r):
        return h,'unreachable'
    t = min(t,r)
    w = z-along*axis
    if norm(w)<1e-12*max(1,r):
        return h,'ambiguous_axis'
    new = axis*t+np.sqrt((r-t)*(r+t))*(w/norm(w))
    y = h+U@(new-z)
    if norm(y-h)>rho*norm(h)+1e-12:
        return h,'over_budget'
    if abs(norm(y)-norm(h))>1e-8*max(1,norm(h)) or abs(g@y+b-target)>1e-8*max(1,abs(target)):
        return h,'numerical_reject'
    return y,'proposal'


def drift(h,y,P,U):
    d = y-h
    scale = max(norm(h),1e-30)
    return dict(step=norm(d)/scale,norm=abs(norm(y)-norm(h))/scale,
                protection=norm(P.T@d)/scale,complement=norm(d-U@(U.T@d))/scale)


def quantize(h,y,P,U,g,b,tau):
    with np.errstate(over='ignore'):
        out = y.astype(np.float16).astype(float)
    if not np.isfinite(out).all():
        return h,dict(status='fp16_reject',violations=['nonfinite'])
    info = drift(h,out,P,U)
    info.update(quantization=norm(out-y)/norm(h),score=g@out+b)
    limits = dict(step=C['rho'],norm=C['fp16_relative_norm_tol'],
                  protection=C['fp16_relative_projection_tol'],
                  complement=C['fp16_relative_projection_tol'])
    bad = [k for k in limits if info[k]>limits[k]]
    if info['score']<tau:
        bad.append('boundary')
    if info['step']==0:
        bad.append('unchanged')
    return (h if bad else out),dict(status='fp16_reject' if bad else 'writable',
                                   violations=bad,fp16=info)


def replay(h,g,B,tau,P,U,*,protect=True):
    h = np.asarray(h,dtype=float)
    info = dict(score=B,roundtrip=norm(h.astype(np.float16).astype(float)-h)/max(norm(h),1e-30))
    if B>=-tau:
        return h,dict(info,status='no_trigger')
    if U.shape[1]<2 or (protect and not P.shape[1]):
        return h,dict(info,status='untestable')
    b = B-g@h
    y,why = rotate(h,U,g,b,tau,C['rho'])
    info.update(exact_status=why)
    if why!='proposal':
        return h,dict(info,status=why)
    info['exact'] = dict(drift(h,y,P,U),boundary_error=abs(g@y+b-tau))
    padded,why = rotate(h,U,g,b,tau+C['fp16_target_padding'],C['rho'])
    if why!='proposal':
        return h,dict(info,status='padding_'+why)
    out,detail = quantize(h,padded,P,U,g,b,tau)
    return out,dict(info,**detail)


@dataclass
class Controller:
    boundary: Boundary
    P: np.ndarray
    U: np.ndarray
    tau: float

    def apply(self,x,h,*,enabled=True):
        if not enabled:
            return h,{'status':'disabled'}
        B,g = self.boundary.score(np.asarray(x)[None,:],np.asarray(h)[None,:])
        out,log = replay(h,g[0],B[0],self.tau,self.P,self.U)
        return (out.astype(h.dtype) if log['status']=='writable' else h),log
