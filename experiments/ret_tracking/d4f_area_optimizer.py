"""Bounded, exact H2 area objectives using almost-everywhere derivatives."""
from itertools import product
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from experiments.ret_tracking.d2h_curved_gaussian import _value_jacobian, circular_pa_diff_deg


def objective(values, y, method):
    summed = values.sum(axis=0)
    active = values.argmax(axis=0)
    envelope = values[active,np.arange(len(y))]
    choice = np.arange(len(values))[:,None] == active
    prediction = envelope if method in ("F2","F3") else summed
    weights = choice if method in ("F2","F3") else 1.
    diff = prediction-y
    cost = float(np.abs(diff).sum())
    derivative = weights*np.sign(diff)[None,:]
    if method in ("F3","F4"):
        cost += float((summed-envelope).sum())
        derivative = derivative + (~choice)
    return cost,np.broadcast_to(derivative,values.shape)


def value_gradient(point, pa, radius, y, method):
    values, jac = zip(*[_value_jacobian(pa,radius,p) for p in point.reshape(-1,7)])
    value, weights = objective(np.asarray(values),y,method)
    grad = np.concatenate([w @ j for w,j in zip(weights,jac)])
    return value,grad


def setup(pa, radius, y, groups):
    """Mirror D2-H order-2 bounds and initializations with D2-J padding."""
    seeds=np.asarray([p for group in groups for p in group])
    ref=np.degrees(np.angle(np.exp(1j*np.radians(seeds[:,0])).mean()))
    pa=circular_pa_diff_deg(pa,ref)
    lo=np.array([pa.min(),radius.min()])
    hi=np.maximum([pa.max(),radius.max()],lo+1e-8)
    lower,upper,choices=[],[],[]
    for group in groups:
        points=np.asarray(group,dtype=float).copy()
        points[:,0]=circular_pa_diff_deg(points[:,0],ref)
        a=np.minimum(np.maximum(lo,points.min(axis=0)-[8,4]),hi-1e-8)
        b=np.maximum(np.minimum(hi,points.max(axis=0)+[8,4]),a+1e-8)
        lower.extend([0,*a,1.5,1,-2,-.04])
        upper.extend([max(2*y.max(),1e-12),*b,120,60,2,.04])
        starts=np.unique(np.vstack([points.mean(axis=0),points]),axis=0)
        choices.append([[y.max(),*p,22,14,0,0] for p in starts])
    return pa,ref,np.array(lower),np.array(upper),list(product(*choices))


def optimize(y, pa, radius, groups, warm, method):
    start=perf_counter()
    pa,ref,lo,hi,starts=setup(pa,radius,y,groups)
    reference=warm.copy()
    reference[:,1]=circular_pa_diff_deg(reference[:,1],ref)
    reference=reference.ravel()
    clipped=np.clip(reference,lo,hi)
    if np.max(np.abs(reference-clipped))>1e-8:
        raise ValueError("SSE archive violates the common bounds")
    span=hi-lo
    original=value_gradient(reference,pa,radius,y,method)[0]
    best=original
    best_point=reference.copy()
    selected="SSE retained"
    success=False
    messages=[]
    nfev=njev=0
    scale=max(y.sum(),np.finfo(float).tiny)

    def evaluate(u):
        nonlocal best,best_point,selected
        point=lo+span*u
        value,grad=value_gradient(point,pa,radius,y,method)
        if np.isfinite(value) and value<best:
            best,best_point,selected=value,point.copy(),current
        return value/scale,grad*span/scale

    for i,point in enumerate([clipped,*starts]):
        current=f"start {i}"
        u=np.clip((np.ravel(point)-lo)/span,0,1)
        result=minimize(evaluate,u,jac=True,method="L-BFGS-B",bounds=[(0,1)]*len(u),
                        options=dict(maxfun=250,maxiter=250,ftol=1e-8,gtol=1e-8,maxls=30))
        nfev+=result.nfev
        njev+=result.njev
        messages.append(f"{i}: {result.message}")
        if selected==current:
            success=bool(result.success)
    active=np.isclose(best_point,lo,rtol=0,atol=1e-7)|np.isclose(best_point,hi,rtol=0,atol=1e-7)
    fit=best_point.reshape(-1,7)
    fit[:,1]=(fit[:,1]+ref)%360
    return fit,dict(initial=original,final=best,improvement=original-best,nfev=nfev,njev=njev,
        seconds=perf_counter()-start,selected=selected,converged=success,
        starts=len(starts)+1,bound_flags=active.reshape(-1,7),messages=" | ".join(messages))
