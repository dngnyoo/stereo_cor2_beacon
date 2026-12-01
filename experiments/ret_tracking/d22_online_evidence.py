"""ST0 inputs and D1-F1 direct reference with a bounded outward-state diagnostic."""
import numpy as np

from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry, compute_pixel_evidence, apply_spatial_gaussian_spreading, sample_polar_evidence,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def polarities(z, valid, grid):
    pos=compute_pixel_evidence(z,valid)
    neg=compute_pixel_evidence(-z,valid)
    absolute=np.where(valid,np.abs(z),0).astype(np.float32)
    np.testing.assert_array_equal(pos+neg,absolute)
    samples=[sample_polar_evidence(apply_spatial_gaussian_spreading(x,valid,2.),valid,grid)
             for x in (pos,neg,absolute)]
    values, masks=zip(*samples)
    assert all(np.array_equal(masks[0],m) for m in masks)
    np.testing.assert_allclose(values[0]+values[1],values[2],atol=1e-6,rtol=3e-7)
    return np.stack(values),masks[0]


class OutwardState:
    """Interpolated bounded outward moments. Exact static is evaluated separately."""
    def __init__(self, radius, velocity, rsun, npa, tau_hours):
        self.r=np.asarray(radius,dtype=float)
        self.v=kms_to_px_per_sec(np.asarray(velocity,dtype=float),rsun)
        self.tau=tau_hours*3600
        self.states=np.zeros((4,npa,len(radius),len(velocity)),np.float32)
        self.last=None

    def step(self, t, evidence, valid, *, reset_gap=True):
        if self.last is not None:
            dt=t-self.last
            if dt<0:
                raise ValueError("timestamps must be chronological")
            if reset_gap and dt>4500:
                self.states.fill(0)
            else:
                gamma=np.exp(-dt/self.tau)
                q=(self.r[:,None]-self.v[None,:]*dt-self.r[0])/(self.r[-1]-self.r[0])*(len(self.r)-1)
                ends=(q>=0)&(q<=len(self.r)-1)
                lo=np.clip(np.floor(q).astype(int),0,len(self.r)-2)
                w=np.clip(q-lo,0,1).astype(np.float32)
                v=np.arange(len(self.v))
                self.states=((1-w)*self.states[:,:,lo,v]+w*self.states[:,:,lo+1,v])*ends
                self.states*=np.array([gamma,gamma,gamma*gamma,1.],np.float32)[:,None,None,None]
        self.last=t
        self.states[0]+=np.where(valid,evidence,0)[...,None]
        self.states[1:]+=valid[None,...,None]

    def read(self):
        e,w,w2,n=self.states
        ne=np.divide(w*w,w2,out=np.zeros_like(w),where=w2>0)
        s=np.divide(e,np.sqrt(ne),out=np.full_like(e,np.nan),where=ne>0)
        return s,ne,n,w


def project(d,current,velocity):
    """D1-E exact velocity argmax convention and associated moments."""
    diff=d["d_neff"]
    ok=np.isfinite(diff)&(d["n_valid"]>0)&current[...,None]
    j=np.argmax(np.where(ok,diff,-1e9),axis=2)
    support=ok.any(axis=2)
    def pick(x):
        return np.where(support,np.take_along_axis(x,j[...,None],axis=2)[...,0],np.nan)
    signed=pick(diff)
    return dict(evidence=np.maximum(signed,0),signed=signed,valid=support,
        velocity=np.where(support,velocity[j],np.nan).astype(np.float32),
        outward=pick(d["s_out_neff"]),static=pick(d["s_stat_neff"]),
        n_valid=pick(d["n_valid"]).astype(np.float32),n_eff=pick(d["n_eff"]),sum_w=pick(d["sum_w"]))


def parity(a,b,radius):
    use=a["valid"]&b["valid"]
    x,y=a["evidence"][use],b["evidence"][use]
    if not len(x):
        return dict(common=0)
    err=y-x
    p=np.where(use,a["evidence"],0).sum(0,dtype=float)
    q=np.where(use,b["evidence"],0).sum(0,dtype=float)
    def width(x):
        if not x.sum():
            return np.nan
        mu=np.dot(x,radius)/x.sum()
        return float(np.sqrt(np.dot(x,(radius-mu)**2)/x.sum()))
    return dict(common=len(x),valid_disagreement=np.count_nonzero(a["valid"]!=b["valid"]),
        max_abs=float(np.max(abs(err))),mae=float(np.mean(abs(err))),
        relative_l1=float(np.abs(err).sum()/np.abs(x).sum()) if np.abs(x).sum()>0 else np.nan,
        relative_l2=float(np.linalg.norm(err)/np.linalg.norm(x)) if np.linalg.norm(x)>0 else np.nan,
        correlation=float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else np.nan,
        direct_mass=float(x.sum()),recursive_mass=float(y.sum()),
        radial_peak_delta=float(radius[q.argmax()]-radius[p.argmax()]) if p.sum()>0 and q.sum()>0 else np.nan,
        direct_width=width(p),recursive_width=width(q),
        velocity_agreement=float(np.mean(a["velocity"][use]==b["velocity"][use])),
        support_mae=float(np.mean(abs(a["n_valid"][use]-b["n_valid"][use]))),
        effective_support_mae=float(np.mean(abs(a["n_eff"][use]-b["n_eff"][use]))))
