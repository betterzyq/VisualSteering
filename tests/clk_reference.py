"""Independent solver from section 6 of the supplied protocol."""

import numpy as np

def rotate_to_margin(h, U, g, b, target, rho):
    """For B=g@h+b, preserve (I-UU.T)h and norm, return a minimum chord edit."""
    h, U, g = [np.asarray(x, dtype=np.float64) for x in (h,U,g)]
    if h.ndim != 1 or g.shape != h.shape or U.ndim != 2 or U.shape[0] != h.size:
        raise ValueError("shape mismatch")
    if U.shape[1]<2 or not np.allclose(U.T@U,np.eye(U.shape[1]),atol=1e-8,rtol=0):
        raise ValueError("need orthonormal columns and rank >=2")
    if not (all(np.isfinite(x).all() for x in (h,U,g,b,target,rho)) and rho>=0):
        raise ValueError("invalid data")
    z=U.T@h
    a=U.T@g
    r=np.linalg.norm(z)
    s=np.linalg.norm(a)
    b0=float(g@h+b)
    if b0>=target:
        return h.copy(),"safe"
    if min(r,s)<1e-12:
        return h.copy(),"degenerate"
    e=a/s
    t=float(e@z+(target-b0)/s)
    if t>r+1e-11*max(1,r):
        return h.copy(),"unreachable"
    t=min(t,r)
    w=z-(e@z)*e
    if np.linalg.norm(w)<1e-12*max(1,r):
        return h.copy(),"ambiguous_axis"
    zp=t*e+np.sqrt(max(0.,(r-t)*(r+t)))*w/np.linalg.norm(w)
    cand=h+U@(zp-z)
    if np.linalg.norm(cand-h)>rho*np.linalg.norm(h)+1e-12:
        return h.copy(),"over_budget"
    if (abs(np.linalg.norm(cand)-np.linalg.norm(h))>1e-8*max(1,np.linalg.norm(h))
        or abs(g@cand+b-target)>1e-8*max(1,abs(target))):
        return h.copy(),"numerical_reject"
    return cand,"proposal"
