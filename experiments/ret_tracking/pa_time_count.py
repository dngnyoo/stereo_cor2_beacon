"""Sequential count stopping on D20's original-domain fitting primitives."""
from time import perf_counter
import numpy as np
from scipy.ndimage import maximum_filter

from experiments.ret_tracking.pa_time_model import fields
from experiments.ret_tracking.pa_time_overlap import measures, optimize, BUDGET

ALPHAS=(0.,.001,.003,.005,.01,.02,.03,.05)
CONFIG={"C0":("min",0.),"C1":("min",.3),"C2":("cos",.1)}
TOL=1e-12


def stop_counts(steps, alpha, rule, budget):
    """Consume a lazy stream through A1/A2 or the computational limit."""
    best=None
    trials=[]
    misses=0
    patience={"A1":1,"A2":2}[rule]
    for pars, rec in steps:
        row=dict(rec,count_penalty=alpha*rec["k"],total=rec["j"]+alpha*rec["k"])
        trials.append((pars,row))
        if best is None or row["total"]<best[1]["total"]-TOL:
            best=(pars,row)
            misses=0
        else:
            misses+=1
        if misses>=patience:
            return best,trials,"no_improvement" if rule=="A1" else "two_non_improvements"
        if row["k"]>=budget:
            return best,trials,"budget_limit"
    return best,trials,"curve_end"


def archive_steps(curve):
    for row in curve:
        yield None,dict(row)


def residual_peak(residual):
    peak=(residual>0)&(residual==maximum_filter(residual,size=(3,5),mode=("nearest","wrap")))
    if not peak.any():
        return None
    return np.unravel_index(np.argmax(np.where(peak,residual,-np.inf)),residual.shape)


def fit_steps(y,mask,h,pa,kind,lam,prior,neighbor,*,initial=None,diagnostics=False):
    """Fit one K per iteration, without an explicit Gaussian removal step."""
    y=np.where(mask,y,0).astype(float)
    valid=y[mask]
    if initial is None:
        old=np.empty((0,5))
        zero=measures(np.empty((0,len(valid))),valid,kind,lam)
        yield old,dict(k=0,r=zero[0],p=zero[1],j=zero[2],active=0,converged=False,
                       method="zero",seconds=0.,solver_calls=0,optimizer=[])
    else:
        old,row=initial
        yield old,row
    k=len(old)
    while True:
        started=perf_counter()
        k+=1
        sigma=max((h[-1]-h[0])/8,.5)
        row=np.array([pa[0],22.,0.,h[0],sigma])
        embedded=np.vstack((old,row))
        best=embedded
        value=measures(fields(best,h,pa,"M1")[0][:,mask],valid,kind,lam)
        method,success="exact_embedding",False
        candidates=[("embedded_start",embedded)]
        r=np.where(mask,y-fields(old,h,pa,"M1")[0].sum(0),-np.inf)
        peak=residual_peak(r)
        if peak is not None:
            q,a=peak
            seed=row.copy()
            seed[[0,2,3]]=pa[a],r[q,a],h[q]
            candidates.append(("residual",np.vstack((old,seed))))
        if k in prior:
            candidates.append(("D19",prior[k]))
        if k in neighbor:
            candidates.append(("D20_neighbor_lambda",neighbor[k]))
        history=[]
        done=set()
        for name,p in candidates:
            key=p.tobytes()
            if key in done or (not p[:,2].any() and (lam and kind=="cos" or not valid.any())):
                continue
            done.add(key)
            pfit,res=optimize(p,y,mask,h,pa,"M1",kind,lam,budget=BUDGET)
            for key,params,ok in ((name+"_initial",p,False),(name,pfit,bool(res and res.success))):
                trial=measures(fields(params,h,pa,"M1")[0][:,mask],valid,kind,lam)
                if np.isfinite(trial[2]) and trial[2]<value[2]:
                    best,value,method,success=params,trial,key,ok
            detail=dict(initial_parameters=p.tolist(),final_parameters=pfit.tolist()) if diagnostics else {}
            history.append(dict(**detail,initialization=name,final_j=trial[2],converged=bool(res and res.success),
                                iterations=int(res.nit) if res is not None else 0,
                                evaluations=int(res.nfev) if res is not None else 0,
                                message=str(res.message) if res is not None else "empty active set"))
        old=best
        yield best,dict(k=k,r=value[0],p=value[1],j=value[2],active=int((best[:,2]>0).sum()),
                       converged=success,method=method,seconds=perf_counter()-started,solver_calls=len(history),
                       optimizer=history)
