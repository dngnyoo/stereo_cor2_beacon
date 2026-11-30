"""Circular, scene-wide comparisons with an explicit nested-model control."""
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.signal import find_peaks

from experiments.ret_tracking.d6_angular_tracker import (
    MIN_PROMINENCE, MIN_SEPARATION, SMOOTH_SIGMA, angular_fit)
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA, components, circular_pa_diff_deg

TOL=1e-8
METHODS=("M0","M1","M2","M3","M4")


def audit(profile):
    valid=np.isfinite(profile)
    peak=profile[valid].max(initial=0.)
    normalized=np.where(valid,profile/peak,0.) if peak else np.zeros(360)
    count=gaussian_filter1d(valid.astype(float),SMOOTH_SIGMA,mode="wrap")
    smooth=np.divide(gaussian_filter1d(normalized,SMOOTH_SIGMA,mode="wrap"),count,
                     out=np.zeros(360),where=count>0)

    def detect(y,**kw):
        p=find_peaks(np.tile(np.where(valid,y,-np.inf),3),**kw)[0]-360
        return p[(p>=0)&(p<360)]

    raw,smooth_peaks,prom,sep=(detect(normalized),detect(smooth),
        detect(smooth,prominence=MIN_PROMINENCE),
        detect(smooth,prominence=MIN_PROMINENCE,distance=MIN_SEPARATION))
    keep=sep[(profile[sep]>0)&valid[(sep-1)%360]&valid[(sep+1)%360]]
    return normalized,smooth,(raw,smooth_peaks,prom,sep,keep),peak


def evaluate(p,models,method):
    s=models.sum(axis=0)
    e=models.max(axis=0,initial=0.)
    d=(s-e).sum()
    r=e if method=="M4" else s
    u=np.maximum(p-r,0).sum()
    o=np.maximum(r-p,0).sum()
    objective=np.sum((p-s)**2) if method in ("M0","M1") else u+o+(d if method in ("M3","M4") else 0)
    return dict(loss=float(objective),duplicate=float(d),unexplained=float(u),excess=float(o),
                explained=float(p.sum()-u),sse=float(np.sum((p-s)**2)),absolute=float(np.abs(p-s).sum()))


def adjacent(model):
    order=np.argsort(model[:,1]%360)
    seen=set()
    if len(order)>1:
        for i,j in zip(order,np.roll(order,-1)):
            k=tuple(sorted((int(i),int(j))))
            if k not in seen:
                seen.add(k)
                yield k


def fit(x,y,method,fixed,starts):
    """Unit box, exact objective and subgradient. Keep every better feasible trial."""
    started=perf_counter()
    n=len(starts[0])
    lo=np.tile([0.,-180,1.5],n)
    span=np.tile([2.,720,118.5],n)
    f=components(x,fixed)
    fsum=f.sum(axis=0)
    fmax=f.max(axis=0,initial=0.)
    denominator=float(y@y if method=="M1" else y.sum())
    best=np.inf
    winner=None
    steps=0
    converged=False
    messages=[]
    for init in starts:
        previous=best

        def fun(u):
            nonlocal best,winner
            z=(lo+u*span).reshape(-1,3)
            da=circular_pa_diff_deg(x[None,:],z[:,1,None])
            sigma=z[:,2,None]
            basis=np.exp(-.5*(da/sigma)**2)
            v=z[:,0,None]*basis
            summed=fsum+v.sum(axis=0)
            first=v.argmax(axis=0)
            ownmax=v[first,np.arange(len(x))]
            envelope=np.maximum(fmax,ownmax)
            r=(envelope if method=="M4" else summed)-y
            val=(r@r if method=="M1" else np.abs(r).sum())
            w=np.broadcast_to(2*r if method=="M1" else np.sign(r),v.shape)
            if method in ("M3","M4"):
                active=(np.arange(n)[:,None]==first)&(ownmax>fmax)
                val+=(summed-envelope).sum()
                w=(w*active if method=="M4" else w)+(~active)
            if val<best:
                best,winner=float(val),z.copy()
            grad=np.column_stack([(w*basis).sum(axis=1),(w*v*da/sigma**2).sum(axis=1),
                                  (w*v*da**2/sigma**3).sum(axis=1)])
            return val/denominator,grad.ravel()*span/denominator

        z=np.asarray(init).copy()
        z[:,1]%=360
        u=np.clip((z.ravel()-lo)/span,0,1)
        res=minimize(fun,u,method="L-BFGS-B",jac=True,bounds=[(0,1)]*len(u),
                     options=dict(maxfun=250,maxiter=250,ftol=TOL,gtol=TOL,maxls=30))
        steps+=res.nfev
        messages.append(str(res.message))
        if best<previous:
            converged=bool(res.success)
    winner[:,1]%=360
    return winner,dict(loss=best,seconds=perf_counter()-started,nfev=steps,converged=converged,
                       bound_hits=int(np.isclose(winner[:,0],0,atol=TOL).sum()+np.isclose(winner[:,0],2,atol=TOL).sum()
                           +np.isclose(winner[:,2],1.5,atol=TOL).sum()+np.isclose(winner[:,2],120,atol=TOL).sum()),
                       messages=" | ".join(messages))


def merged_starts(x,y,pair,fixed):
    models=components(x,pair)
    residual=np.maximum(y-components(x,fixed).sum(axis=0),0.)
    signal=residual*models.sum(axis=0)
    z=signal@np.exp(1j*np.deg2rad(x))
    centroid=np.angle(z,deg=True)%360 if abs(z)>0 else pair[0,1]
    width=float(np.mean(pair[:,2]))
    amp=min(2.,max(pair[:,0].sum(),residual.max(initial=0.)))
    return [np.array([[amp,mu,width]]) for mu in (centroid,*pair[:,1])]


def select(profile,method,initial,seeds):
    valid=np.isfinite(profile)
    peak=profile[valid].max(initial=0.)
    model=initial.copy()
    if peak:
        model[:,0]/=peak
    groups=[(int(k),) for k in seeds]
    logs=[]
    optimization=[]
    details=[]
    if method=="M0" or not len(model):
        return model,groups,logs,optimization,details
    x,y=PA[valid],profile[valid]/peak
    den=float(y@y if method=="M1" else y.sum())
    empty=np.empty((0,3))
    def score(z):
        return evaluate(y,components(x,z),method)["loss"]
    current=score(model)
    if method!="M1":
        model,record=fit(x,y,method,empty,[model])
        optimization.append(dict(stage="initial_full",initial=current,**record))
        current=record["loss"]
    for iteration in range(len(initial)):
        proposed=[]
        peak_order=np.asarray([[0.,g[0],1.] for g in groups])
        for i,j in adjacent(peak_order):
            inds=[i,j]
            fixed=np.delete(model,inds,axis=0)
            pair=model[inds]
            fixed_groups=[g for k,g in enumerate(groups) if k not in inds]
            label=groups[i]+groups[j]
            centers=np.array([[min(2.,float(y[np.argmin(abs(x-k))])),k,22.] for k in (groups[i][0],groups[j][0])])
            merged,mo=fit(x,y,method,fixed,merged_starts(x,y,pair,fixed)+[
                np.array([[min(2.,pair[:,0].sum()),row[1],22.]]) for row in centers])
            separate,so=fit(x,y,method,fixed,[pair,centers])
            nested=np.vstack([merged,[0.,pair[1,1],pair[1,2]]])
            nested_loss=score(np.vstack([fixed,nested]))
            # The nested copy is exactly feasible under the same bounds.
            control=min(so["loss"],nested_loss)
            delta=(so["loss"]-mo["loss"])/den
            supported=(control-mo["loss"])/den>TOL
            event=dict(iteration=iteration,peaks=str(label),pair_i=i,pair_j=j,initial=current,
                       separate=so["loss"],merged=mo["loss"],nested_separate=control,denominator=den,
                       apparent_delta=delta,normalized_delta=(control-mo["loss"])/den,
                       accepted=False,reason="nested equality" if abs(control-mo["loss"])/den<=TOL else "separate lower",
                       separate_converged=so["converged"],merged_converged=mo["converged"],
                       separate_zero_amplitude=int(np.count_nonzero(separate[:,0]==0)),merged_zero_amplitude=int(merged[0,0]==0))
            for prefix,z in (("sep",separate),("merged",merged)):
                event.update({prefix+"_"+key:val for key,val in evaluate(y,components(x,np.vstack([fixed,z])),method).items()})
                event[prefix+"_params"]=str((z*np.array([peak,1,1])).tolist())
            logs.append(event)
            optimization.extend(dict(stage=tag,iteration=iteration,peaks=str(label),initial=current,**row)
                                for tag,row in (("local_separate",so),("local_merged",mo)))
            if supported:
                proposed.append((mo["loss"],fixed,merged,fixed_groups,label,event))
            details.append((fixed,separate,merged,event))
        if not proposed:
            break
        _,fixed,merged,fixed_groups,label,event=min(proposed,key=lambda q:q[0])
        candidate,info=fit(x,y,method,empty,[np.vstack([fixed,merged])])
        if info["loss"]>current+TOL*den:
            event["reason"]="refit increased loss"
            break
        model,groups,current=candidate,fixed_groups+[label],info["loss"]
        event.update(accepted=True,reason="strict supported decrease")
        optimization.append(dict(stage="post_merge",iteration=iteration,peaks=str(label),**info))
    return model,groups,logs,optimization,details


def partitions(profile,method,model,seeds):
    if len(model)!=3 or method=="M0":
        return []
    valid=np.isfinite(profile)
    peak=profile[valid].max()
    x,y=PA[valid],profile[valid]/peak
    base=model.copy()
    base[:,0]/=peak
    empty=np.empty((0,3))
    options=[(" | ".join(map(str,seeds)),base)]
    for i,j in adjacent(np.column_stack([np.zeros(3),seeds,np.ones(3)])):
        stay=np.delete(base,[i,j],axis=0)
        start=merged_starts(x,y,base[[i,j]],stay)[0]
        left=next(k for k in range(3) if k not in (i,j))
        options.append((f"({seeds[i]}, {seeds[j]}) | {seeds[left]}",np.vstack([stay,start])))
    options.append(("all",merged_starts(x,y,base,empty)[0]))
    return [dict(partition=label,k=len(init),**fit(x,y,method,empty,[init])[1]) for label,init in options]
