"""Profiled constant background and count feasibility over the unchanged 1D Gaussian fit."""
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d26_angular import profiles,optimize,residual_peak,angular_objective,ALPHA,TOL

GRID=(.1,1.,10.,50.,100.,200.,500.)
BUDGET=8
METHODS=("F0",)+tuple(f"F{f}-{k:g}" for f in range(1,4) for k in GRID)


def model_residual(p,y,pa,background):
    e=y-profiles(p,pa).sum(0)
    b=max(0.,float(e.mean())) if background and len(e) else 0.
    return e-b,b


def partition(p,b,y,pa):
    y=np.asarray(y,dtype=float)
    g=profiles(p,pa)
    good=np.isfinite(y)&(y>0)
    denom=np.maximum(np.where(good,y,0.),g.sum(0)+b)
    w=np.divide(g,denom,out=np.zeros_like(g),where=good & (denom>0))
    bg=np.divide(b,denom,out=np.zeros_like(y),where=good & (denom>0))
    remainder=np.clip(1-w.sum(0)-bg,0.,1.)
    np.testing.assert_allclose(w.sum(0)+bg+remainder,1,rtol=0,atol=1e-12)
    return w,bg,remainder


def audit(p,b,obs,pa):
    w,bg,un=partition(p,b,obs,pa)
    y=np.nan_to_num(obs,nan=0.)
    return w,bg,un,w@y,float(bg@y),float(un@y)


def candidates(obs,pa,background,trace=False,max_k=BUDGET):
    valid=np.isfinite(obs)
    y=obs[valid]
    angles=pa[valid]
    scale=float(y.max(initial=0)) or 1.
    y=y/scale
    energy=float(np.dot(y,y))
    old=np.empty((0,3))
    for k in range(max_k+1):
        tick=perf_counter()
        traces=[]
        evals=[]
        timers={"background_seconds":0.,"gradient_seconds":0.}
        fit_seconds=0.
        if k:
            base=np.array([pa[0],22.,0.])
            p=np.vstack((old,base))
            starts=[("embedded_start",p)]
            e,b=model_residual(old,y,angles,background)
            full=np.full(len(pa),-np.inf)
            full[valid]=e
            peak=residual_peak(full[None,:])
            if peak is not None:
                j=peak[1]
                starts.append(("residual",np.vstack((old,[pa[j],22.,full[j]]))))
        else:
            p=old
            starts=[]
        def evaluate(q):
            e,b=model_residual(q,y,angles,background)
            return (float(np.sum(e**2)/energy) if energy else 0.),b
        best,b=evaluate(p)
        method="exact_embedding" if k else "K0"
        init_seconds=perf_counter()-tick
        if energy:
            for name,initial in starts:
                r,bb=evaluate(initial)
                if r<best:
                    p,best,b,method=initial,r,bb,name+"_initial"
                trajectory=[]
                calls=0
                def callback(xk):
                    nonlocal calls
                    calls+=1
                    if calls in (1,5,15,40,80,110):
                        traj(xk,"iteration")
                def traj(q,label):
                    q=np.asarray(q).reshape(-1,3)
                    r,bg=evaluate(q)
                    _,g=angular_objective(q.ravel(),y,angles,energy,background)
                    trajectory.append(dict(iteration=calls,phase=label,parameters=(q*[1,1,scale]).tolist(),
                                           background=bg*scale,r=r,gradient_norm=float(np.linalg.norm(g))))
                if trace:
                    traj(initial,"initial")
                ft=perf_counter()
                fitted,info=optimize(initial,y,angles,energy,background=background,details=True,
                                     callback=callback if trace else None,timing=timers)
                fit_seconds+=perf_counter()-ft
                if trace:
                    traj(fitted,"final")
                    traces.append(dict(start=name,path=trajectory))
                r,bb=evaluate(fitted)
                evals.append(dict(start=name,r=r,iterations=int(info.nit),nfev=int(info.nfev),
                                  njev=int(info.njev),success=bool(info.success),status=int(info.status),
                                  message=str(info.message)))
                if np.isfinite(r) and r<best:
                    p,best,b,method=fitted,r,bb,name
        old=p
        original=p*[1,1,scale]
        ft=perf_counter()
        _,_,_,mass,bgm,un=audit(original,b*scale,obs,pa)
        mass_seconds=perf_counter()-ft
        yield dict(k=k,active=int((p[:,2]>0).sum()),p=original.tolist(),b=b*scale,r=best,j=best+ALPHA*k,
                   mass=mass.tolist(),bg_mass=bgm,unexplained=un,method=method,optimizer=evals,trace=traces,
                   initialization_seconds=init_seconds,optimization_seconds=fit_seconds,mass_seconds=mass_seconds,
                   **timers)


def choose(sequence,cut,full=False):
    best=None
    misses=0
    rows=[]
    for c in sequence:
        feasible=bool(c["active"]==c["k"] and all(m>=cut for m in c["mass"]))
        rows.append(dict(k=c["k"],feasible=feasible,rejection=("" if feasible else
            "inactive_requested_component" if c["active"]<c["k"] else "owned_mass_below_cutoff")))
        if feasible and (best is None or c["j"]<best["j"]-TOL):
            best=c
            misses=0
        else:
            misses+=1
        if not full and misses>=2:
            return best,rows,"two_non_improvements"
    return best,rows,"full_K0_K8" if full else "budget_limit"
