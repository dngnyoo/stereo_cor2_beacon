"""Causal M1 prefixes with independent cold starts or persistent warm slots."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from experiments.ret_tracking.pa_time_count import fit_steps, stop_counts, TOL
from experiments.ret_tracking.pa_time_model import fields, fractions
from experiments.ret_tracking.pa_time_overlap import optimize, parameter_bounds, BUDGET

HOUR = 3_600_000_000_000
ALPHA = .01


def prediction(params, hours, pa):
    return fields(params,hours,pa,"M1")[0]


def sse(y, pred, mask):
    err=np.where(mask,y-pred,0.)
    return float(np.sum(err**2,dtype=float))


def feasible(p, h):
    q=p.copy()
    for j,(lo,hi) in enumerate(parameter_bounds(h)):
        if lo is not None or hi is not None:
            q[:,j]=np.clip(q[:,j],-np.inf if lo is None else lo,np.inf if hi is None else hi)
    return q


def update_existing(previous, y, mask, h, pa):
    start=perf_counter()
    clipped=feasible(previous,h)
    before=sse(y,prediction(previous,h,pa).sum(0),mask)
    initial=sse(y,prediction(clipped,h,pa).sum(0),mask)
    energy=sse(y,0,mask)
    best,loss,method,converged=clipped,initial,"feasible_previous",False
    candidate,res=clipped,None
    if len(previous) and energy:
        candidate,res=optimize(clipped,y,mask,h,pa,"M1","min",0.,budget=BUDGET)
        err=sse(y,prediction(candidate,h,pa).sum(0),mask)
        if np.isfinite(err) and err < initial:
            best,loss,method,converged=candidate,err,"warm",bool(res and res.success)
    r=loss/energy if energy else 0.
    row=dict(k=len(best),r=r,p=0.,j=r,active=int((best[:,2]>0).sum()),converged=converged,
             method=method,seconds=perf_counter()-start,solver_calls=int(res is not None),optimizer=[],
             previous=previous.tolist(),initial_parameters=clipped.tolist(),solver_parameters=candidate.tolist(),
             previous_r=before/energy if energy else 0.,initial_r=initial/energy if energy else 0.,
             solver_converged=bool(res is not None and res.success),
             solver_iterations=int(res.nit) if res is not None else 0)
    return best,row


@dataclass
class State:
    segment: int = -1
    next_id: int = 1
    last_utc: int | None = None
    gaps: list = field(default_factory=list)
    times: list = field(default_factory=list)
    indices: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    params: np.ndarray = field(default_factory=lambda:np.empty((0,5)))
    ids: np.ndarray = field(default_factory=lambda:np.empty(0,np.int32))
    pending_reset: bool = True

    def checkpoint(self):
        return dict(segment=self.segment,next_id=self.next_id,last_utc=self.last_utc,gaps=self.gaps,
                    times=self.times,indices=self.indices,observations=[x.tolist() for x in self.observations],
                    params=self.params.tolist(),ids=self.ids.tolist(),pending_reset=self.pending_reset)

    @classmethod
    def resume(cls,x,nparams=5):
        return cls(**{**x,"params":np.asarray(x["params"],float).reshape(-1,nparams),
                      "ids":np.asarray(x["ids"],np.int32),
                      "times":list(x["times"]),"indices":list(x["indices"]),"gaps":list(x["gaps"]),
                      "observations":[np.asarray(y,float) for y in x["observations"]]})

    def append(self, index,utc,observation,accepted,*,current_only=False):
        gap = (utc-self.last_utc)/HOUR if self.last_utc is not None else None
        if gap is not None and gap<=0:
            raise ValueError("UTC must increase strictly")
        cadence=float(np.median(self.gaps)) if self.gaps else .5
        separated=gap is not None and gap>1.5*cadence
        self.last_utc=int(utc)
        if gap is not None:
            self.gaps.append(gap)
        measured=bool(accepted and np.isfinite(observation).any())
        if not measured:
            self.pending_reset=True
            return None
        reset=self.pending_reset or separated
        if reset:
            self.segment+=1
            self.times=[]
            self.indices=[]
            self.observations=[]
            self.params=np.empty((0,5))
            self.ids=np.empty(0,np.int32)
            self.pending_reset=False
        if current_only:
            self.times.clear()
            self.indices.clear()
            self.observations.clear()
        self.times.append(int(utc))
        self.indices.append(int(index))
        self.observations.append(observation.copy())
        h=(np.asarray(self.times,np.int64)-self.times[0])/HOUR
        y=np.array(self.observations,dtype=float)
        return y,np.isfinite(y),h,reset,cadence


def parameter_delta(old,new,h,mask,pa,ids,index):
    if not len(old):
        return []
    dx=new[:len(old)]-old
    dx[:,0]=(dx[:,0]+180)%360-180
    shared=mask[:-1]
    a=prediction(old,h[:-1],pa)[:,shared]
    b=prediction(new[:len(old)],h[:-1],pa)[:,shared]
    numer=np.minimum(a,b).sum(1)
    denom=np.maximum(a,b).sum(1)
    iou=np.divide(numer,denom,out=np.full(len(dx),np.nan),where=denom>0)
    # Evaluation-only cross-slot similarity, never used by fitting or allocation.
    similarity=np.zeros((len(a),len(a)))
    for j,x in enumerate(a):
        num=np.minimum(x,b).sum(1)
        den=np.maximum(x,b).sum(1)
        similarity[j]=np.divide(num,den,out=np.zeros(len(b)),where=den>0)
    neighbor=np.argmax(similarity,axis=1)
    return [dict(frame=index,slot=i,id=int(ids[i]),pa_change=d[0],pa_width_change=d[1],amplitude_change=d[2],
                 time_center_change=d[3],time_width_change=d[4],shape_iou=iou[i],
                 best_revised_slot=int(neighbor[i]),best_revised_similarity=similarity[i,neighbor[i]],
                 previous_amplitude=old[i,2],amplitude=new[i,2],
                 reactivated=bool(old[i,2]==0 and new[i,2]>0 and ids[i]>0))
            for i,d in enumerate(dx)]


def trial_stats(trials,best,y,mask,h,pa):
    baseline=prediction(trials[0][0],h,pa).sum(0)
    prev=baseline
    energy=sse(y,0,mask)
    rows=[]
    for j,(p,r) in enumerate(trials):
        models=prediction(p,h,pa)
        pred=models.sum(0)
        if j:
            for sl,name in ((slice(None),"prefix"),(slice(-1,None),"current"),(slice(-3,None),"recent3")):
                initial=sse(y[sl],baseline[sl],mask[sl])
                result=sse(y[sl],pred[sl],mask[sl])
                r[f"{name}_sse_gain_vs_H0"]=initial-result
                r[f"{name}_energy"]=sse(y[sl],0,mask[sl])
                r[f"{name}_sse_gain_vs_previous_K"]=sse(y[sl],prev[sl],mask[sl])-result
            r["new_component_energy"]=float((models[-1][mask]**2).sum())
            r["prefix_gain_fraction"]=(r["prefix_sse_gain_vs_H0"]/energy if energy else 0.)
        rows.append(dict(**r,parameters=p.tolist(),chosen=bool(r["k"]==best["k"])))
        prev=pred
    return rows


def step(state,mode,index,utc,observation,accepted,pa,budget=8):
    tick=perf_counter()
    prefix=state.append(index,utc,observation,accepted)
    if prefix is None:
        return None
    y,mask,h,reset,cadence=prefix
    prefix_time=perf_counter()-tick
    old,ids=state.params,state.ids
    warm=mode=="G2" and len(old)>0
    initial=update_existing(old,y,mask,h,pa) if warm else None
    steps=fit_steps(y,mask,h,pa,"min",0.,{},{},initial=initial,diagnostics=True)
    tick=perf_counter()
    (p,best),trials,reason=stop_counts(steps,ALPHA,"A2",max(budget,len(old)))
    spent=perf_counter()-tick
    k=len(p)
    active=p[:,2]>0
    delta=parameter_delta(old,p,h,mask,pa,ids,index) if warm else []
    lineage=np.zeros(k,np.int32)
    new=[]
    reactivated=[d["id"] for d in delta if d["reactivated"]]
    if mode=="G2":
        lineage[:len(ids)]=ids
        for i in np.flatnonzero(active&(lineage==0)):
            lineage[i]=state.next_id
            new.append(int(state.next_id))
            state.next_id+=1
        state.params=p.copy()
        state.ids=lineage.copy()
    else:
        lineage=np.arange(1,k+1,dtype=np.int32)
    lo,hi=parameter_bounds(h)[4]
    evals=trial_stats(trials,best,y,mask,h,pa)
    adds=sum(r["seconds"] for _,r in trials[1:])
    history=dict(frame=index,utc=int(utc),segment=state.segment,indices=state.indices.copy(),
        origin=state.times[0],hours=h.tolist(),prefix=len(h),reset=reset,cadence=cadence,
        k=k,active=int(active.sum()),ids=lineage.tolist(),parameters=p.tolist(),new_ids=new,
        reactivated=reactivated,stop=reason,fit_energy=sse(y,0,mask),
        r=best["r"],j=best["total"],converged=best["converged"],calls=sum(r["solver_calls"] for _,r in trials),
        evaluated=len(trials),bound_t_min=float(h[0]),bound_t_max=float(h[-1]),bound_w_min=lo,bound_w_max=hi,
        temporal_center_bound=int(np.count_nonzero(active&(np.isclose(p[:,3],h[0])|np.isclose(p[:,3],h[-1])))),
        temporal_width_bound=int(np.count_nonzero(active&(np.isclose(p[:,4],lo)|np.isclose(p[:,4],hi)))),
        pa_width_bound=int(np.count_nonzero(active&(np.isclose(p[:,1],1)|np.isclose(p[:,1],180)))),
        prefix_seconds=prefix_time,h0_seconds=initial[1]["seconds"] if warm else 0.,
        add_seconds=adds,count_seconds=max(0.,spent-adds),trials=evals,delta=delta)
    return history


def allocation(params, h, pa, observed):
    v=np.isfinite(observed)
    y=np.where(v,observed,0.)
    maps=prediction(params,h,pa)
    weights,residual=fractions(maps,y,v,"O2")
    np.testing.assert_allclose(weights.sum(0)+residual,1.,rtol=0,atol=1e-12)
    return weights,residual
