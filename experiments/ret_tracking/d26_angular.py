"""Current-frame only circular Gaussian fits with D21/A2 and D25 lineage."""
from time import perf_counter

import numpy as np
from scipy.optimize import minimize, nnls

from experiments.ret_tracking.d25_causal_gaussian import State, ALPHA
from experiments.ret_tracking.pa_time_count import residual_peak, stop_counts, TOL, BUDGET
from experiments.ret_tracking.pa_time_model import angular, fractions

WIDTH=(1.,180.)


def profiles(p,pa):
    p=np.asarray(p,float).reshape(-1,3)
    return p[:,2,None]*angular(p[:,0],p[:,1],pa)[0]


def loss(p,y,pa,energy):
    if not energy:
        return 0.
    return float(np.sum((y-profiles(p,pa).sum(0))**2)/energy)


OPTIMIZER_OPTIONS = dict(maxiter=BUDGET, ftol=2e-8, gtol=1e-6)


def angular_objective(x, y, pa, energy, background=False, timing=None):
    q=x.reshape(-1,3)
    shape,dm,dw=angular(q[:,0],q[:,1],pa)
    err=(q[:,2,None]*shape).sum(0)-y
    tick=perf_counter() if timing is not None else 0.
    if background:
        err=err+max(0.,float(-err.mean()))
    if timing is not None:
        timing["background_seconds"]+=perf_counter()-tick
        tick=perf_counter()
    g=(2./energy)*err
    value=float(np.dot(err,err)/energy)
    grad=np.column_stack(((dm@g)*q[:,2],(dw@g)*q[:,2],shape@g)).ravel()
    if timing is not None:
        timing["gradient_seconds"]+=perf_counter()-tick
    return value,grad


def optimize(p,y,pa,energy,*,background=False,details=False,callback=None,timing=None):
    res=minimize(angular_objective,p.ravel(),args=(y,pa,energy,background,timing),
                 method="L-BFGS-B",jac=True,callback=callback,
                 bounds=[(None,None),WIDTH,(0.,None)]*len(p),options=OPTIMIZER_OPTIONS)
    q=res.x.reshape(-1,3)
    q[:,0]%=360
    return q,res if details else bool(res.success)


def amplitudes(p,y,pa):
    q=p.copy()
    q[:,2]=nnls(angular(q[:,0],q[:,1],pa)[0].T,y)[0]
    return q


def row(p,r,method,converged,calls,seconds=0.):
    return dict(k=len(p),j=r,r=r,active=int((p[:,2]>0).sum()),method=method,
                converged=converged,solver_calls=calls,seconds=seconds)


def staged(old,y,pa,energy,mode):
    if not len(old):
        return old, row(old,1. if energy else 0.,"zero",True,0),{},0.,0.
    if not energy:
        zero=old.copy()
        zero[:,2]=0
        return zero,row(zero,0.,"measured_zero",True,0),{},0.,0.
    a=old
    ta=0.
    if mode=="G3":
        tick=perf_counter()
        a=amplitudes(old,y,pa)
        ta=perf_counter()-tick
    ra=loss(a,y,pa,energy)
    tick=perf_counter()
    q,ok=optimize(a,y,pa,energy)
    tq=perf_counter()-tick
    rq=loss(q,y,pa,energy)
    gain=ra-rq
    accept=gain>(ALPHA if mode=="G3" else 0.)+TOL
    p,r=(q,rq) if accept else (a,ra)
    method="angular" if accept else ("amplitude_only" if mode=="G3" else "previous")
    detail=dict(previous=old.tolist(),amplitude=a.tolist() if mode=="G3" else None,
                amplitude_r=ra if mode=="G3" else None,previous_r=loss(old,y,pa,energy),
                full=q.tolist(),full_r=rq,full_converged=ok,chosen=method,
                full_gain=gain,angular_refit_cost=ALPHA if mode=="G3" else 0.)
    return p,row(p,r,method,ok if accept else True,1),detail,ta,tq


def additions(old,base,y_full,mask,pa,energy):
    y=y_full[mask]
    angles=pa[mask]
    yield old,base
    while True:
        start=perf_counter()
        element=np.array([pa[0],22.,0.])
        embedded=np.vstack((old,element))
        p=embedded
        r=loss(p,y,angles,energy)
        method,ok="exact_embedding",True
        evaluations=[]
        if energy:
            residual=np.where(mask,y_full-profiles(old,pa).sum(0),-np.inf)
            alternatives=[("embedded_start",embedded)]
            peak=residual_peak(residual[None])
            if peak is not None:
                i=peak[1]
                candidate=np.array([pa[i],22.,residual[i]])
                alternatives.append(("residual",np.vstack((old,candidate))))
            for name,init in alternatives:
                initial=loss(init,y,angles,energy)
                if initial<r:
                    p,r,method,ok=init,initial,name+"_initial",True
                fitted,good=optimize(init,y,angles,energy)
                value=loss(fitted,y,angles,energy)
                if np.isfinite(value) and value<r:
                    p,r,method,ok=fitted,value,name,good
                evaluations.append(dict(method=name,initial=initial,final=value,converged=good))
        old=p
        yield p,dict(row(p,r,method,ok,len(evaluations),perf_counter()-start),optimizer=evaluations)


def compare_shapes(old,new,pa,ids):
    if not len(old):
        return []
    # Unit profiles separate geometric movement from amplitude fluctuation.
    a=angular(old[:,0],old[:,1],pa)[0]
    b=angular(new[:,0],new[:,1],pa)[0]
    out=[]
    for i,(before,after) in enumerate(zip(old,new)):
        scores=np.minimum(a[i],b).sum(1)/np.maximum(a[i],b).sum(1)
        out.append(dict(slot=i,id=int(ids[i]),pa_delta=float((after[0]-before[0]+180)%360-180),
            width_delta=float(after[1]-before[1]),amplitude_delta=float(after[2]-before[2]),
            shape_iou=float(scores[i]),closest_slot=int(np.argmax(scores)),closest_iou=float(scores.max()),
            reactivated=bool(before[2]==0 and after[2]>0 and ids[i]>0)))
    return out


def start_state():
    return State(params=np.empty((0,3)))


def step(state,mode,i,utc,obs,accepted,pa,budget=8):
    tick=perf_counter()
    ready=state.append(i,utc,obs,accepted,current_only=True)
    if ready is None:
        return None
    _,_,_,reset,cadence=ready
    old=(state.params.reshape(-1,3) if not reset else np.empty((0,3)))
    ids=state.ids
    valid=np.isfinite(obs)
    measured=obs[valid]
    scale=float(measured.max(initial=0))
    energy_abs=float(np.dot(measured,measured))
    # Numerical conditioning only; amplitudes and output maps return to original units.
    denominator=scale if scale>0 else 1.
    y=np.where(valid,obs/denominator,0.)
    energy=float(np.dot(y,y))
    prev=old.copy()
    prev[:,2]/=denominator
    profile_seconds=perf_counter()-tick
    base,b,d,ta,tq=staged(prev,y[valid],pa[valid],energy,mode)
    tick=perf_counter()
    (p,best),trial,why=stop_counts(additions(base,b,y,valid,pa,energy),ALPHA,"A2",max(budget,len(old)))
    selection=perf_counter()-tick
    additions_seconds=sum(r["seconds"] for _,r in trial[1:])
    unscale=lambda x: np.asarray(x,float).reshape(-1,3)*[1.,1.,denominator]
    p=unscale(p)
    for name in ("previous","amplitude","full"):
        if d.get(name) is not None:
            d[name]=unscale(d[name]).tolist()
    lineage=np.zeros(len(p),np.int32)
    changes=compare_shapes(old,p,pa,ids)
    births=[]
    if mode=="G1":
        lineage=np.arange(1,len(p)+1,dtype=np.int32)
    else:
        lineage[:len(ids)]=ids
        for k in np.flatnonzero((p[:,2]>0)&(lineage==0)):
            lineage[k]=state.next_id
            births.append(int(state.next_id))
            state.next_id+=1
        state.params=p.copy()
        state.ids=lineage.copy()
    h0_j=trial[0][1]["total"]
    return dict(i=i,utc=utc,available=True,segment=state.segment,reset=reset,cadence=cadence,
                k=len(p),existing_k=len(old),active=int((p[:,2]>0).sum()),parameters=p.tolist(),ids=lineage.tolist(),
                births=births,changes=changes,stage=d,stop=why,r=best["r"],j=best["total"],h0_j=h0_j,
                selected_gain=h0_j-best["total"],energy=energy_abs,mass=float(measured.sum()),maximum=scale,
                calls=sum(r["solver_calls"] for _,r in trial),evaluated=len(trial),measured_bins=int(valid.sum()),
                profile_seconds=profile_seconds,amplitude_seconds=ta,angular_seconds=tq,
                additions_seconds=additions_seconds,selection_seconds=max(0.,selection-additions_seconds),
                trials=[dict(**r,parameters=unscale(p0).tolist(),chosen=r["k"]==len(p)) for p0,r in trial])


def allocation(params,h,pa,observed):
    v=np.isfinite(observed)
    y=np.where(v,observed,0.)
    model=profiles(params,pa)[:,None,:]
    w,r=fractions(model,y,v,"O2")
    np.testing.assert_allclose(w.sum(0)+r,1.,atol=1e-12,rtol=0)
    return w,r
