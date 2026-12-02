"""Evidence qualification and radial transport on the frozen RET grid."""
import numpy as np
from numba import njit

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def qualify(weights,residual,evidence,cut):
    q=weights[:,:,None]*evidence[None]
    mass=q.sum((1,2),dtype=float)
    keep=mass>=cut
    leftover=residual+weights[~keep].sum(0)
    np.testing.assert_allclose(leftover+weights[keep].sum(0),1,atol=1e-12,rtol=0)
    return q,mass,keep,leftover


def quantiles(q,v):
    ok=np.isfinite(v)&(v>0)&(q>0)
    values=v[ok]
    weights=q[ok]
    total=weights.sum(dtype=float)
    fraction=total/q.sum(dtype=float) if q.sum()>0 else 0.
    if total==0:
        return [np.nan]*3,fraction
    order=np.argsort(values,kind="stable")
    ix=np.searchsorted(np.cumsum(weights[order],dtype=float),total*np.array([.1,.5,.9]))
    return values[order][ix].tolist(),float(fraction)


@njit(cache=True)
def deposit(q,displacement,valid):
    """Radial displacement is in grid bins. Loss counters use original source mass."""
    out=np.zeros_like(q)
    stats=np.zeros(4)
    for p in range(q.shape[0]):
        for r in range(q.shape[1]):
            x=q[p,r]
            if x<=0:
                continue
            delta=displacement[p,r]
            if not np.isfinite(delta):
                stats[3]+=x
                continue
            dst=r+delta
            lo=int(np.floor(dst))
            f=dst-lo
            for j in range(2):
                k=lo+j
                m=x*(f if j else 1-f)
                if m==0:
                    continue
                if k<0 or k>=q.shape[1]:
                    stats[1]+=m
                elif not valid[p,k]:
                    stats[2]+=m
                else:
                    out[p,k]+=m
                    stats[0]+=m
    return out,stats


def transport(q,velocity,valid,radius,rsun,elapsed,sign=1):
    shift=kms_to_px_per_sec(np.broadcast_to(velocity,q.shape),rsun)*(sign*elapsed/np.diff(radius).mean())
    result,stats=deposit(q,shift,valid)
    np.testing.assert_allclose(stats.sum(),q.sum(dtype=float),rtol=2e-11,atol=2e-12)
    np.testing.assert_allclose(result.sum(dtype=float),stats[0],rtol=2e-11,atol=2e-12)
    return result,stats


def overlap(pred,current,source_mass,current_mass=None):
    m=current.sum(dtype=float) if current_mass is None else current_mass
    a=np.minimum(pred,current).sum(dtype=float)
    denom=source_mass+m-a
    return float(a/denom) if denom>0 else 0.
