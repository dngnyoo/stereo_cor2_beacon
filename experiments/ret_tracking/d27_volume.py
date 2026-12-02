"""Conservative assignment of independent angular detections to causal volume tracks."""
from dataclasses import dataclass,field
from collections import Counter
from time import perf_counter

import numpy as np
from numba import njit

from experiments.ret_tracking.d26_angular import profiles, allocation
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

HOUR=3_600_000_000_000
CUTS=(.15,.25,.35)
PRIMARY=.25
METHODS=("T1","T2","T3")


def guided(p,pa,profile,evidence,valid):
    w,r=allocation(p,None,pa,profile[None])
    evidence=np.where(valid,evidence,0.)
    q=w[:,0,:,None]*evidence[None]
    residual=r[0,:,None]*evidence
    np.testing.assert_allclose(q.sum(0)+residual,evidence,rtol=1e-12,atol=1e-12)
    return q,residual,w[:,0],r[0]


def shape_matrix(a,b,pa):
    x=profiles(np.c_[a[:,:2],np.ones(len(a))],pa)
    y=profiles(np.c_[b[:,:2],np.ones(len(b))],pa)
    return (np.minimum(x[:,None],y[None]).sum(-1) / np.maximum(x[:,None],y[None]).sum(-1))


@njit(cache=True)
def _best_spatial(a,b,va,vb,shifts,cut):
    """Shift only from valid interpolation support; include unmatched mass in union."""
    m,n=a.shape[0],b.shape[0]
    npa,nr=va.shape
    out=np.zeros((m,n,5))
    mass_a=np.zeros(m)
    mass_b=np.zeros(n)
    bound=np.zeros((m,n))
    for pa in range(npa):
        aa=np.zeros(m)
        bb=np.zeros(n)
        for k in range(nr):
            for i in range(m):
                aa[i]+=a[i,pa,k]
            for j in range(n):
                bb[j]+=b[j,pa,k]
        for i in range(m):
            mass_a[i]+=aa[i]
            for j in range(n):
                bound[i,j]+=min(aa[i],bb[j])
        for j in range(n):
            mass_b[j]+=bb[j]
    needed=np.zeros((m,n),np.bool_)
    for i in range(m):
        for j in range(n):
            upper=bound[i,j]/max(mass_a[i]+mass_b[j]-bound[i,j],1e-300)
            needed[i,j]=upper>=cut-1e-10
            out[i,j,4]=upper
            out[i,j,1]=-1.
    nshift=len(shifts) if needed.any() else 1
    for h in range(nshift):
        delta=shifts[h]
        if delta>=nr-1:
            continue
        offset=int(np.floor(delta))
        frac=delta-offset
        sums=np.zeros((m,n))
        common_a=np.zeros(m)
        common_b=np.zeros(n)
        for pa in range(npa):
            for r in range(offset+(1 if frac>0 else 0),nr):
                a0=r-offset
                a1=max(0,a0-1)
                if not vb[pa,r] or not va[pa,a0] or (frac>0 and not va[pa,a1]):
                    continue
                for i in range(m):
                    x=(1-frac)*a[i,pa,a0]+frac*a[i,pa,a1]
                    common_a[i]+=x
                    for j in range(n):
                        if h==0 or needed[i,j]:
                            sums[i,j]+=min(x,b[j,pa,r])
                for j in range(n):
                    common_b[j]+=b[j,pa,r]
        for i in range(m):
            for j in range(n):
                z=sums[i,j]
                score=z/max(mass_a[i]+mass_b[j]-z,1e-300)
                if h==0:
                    out[i,j,0]=score
                if (h==0 or needed[i,j]) and score>out[i,j,1]:
                    out[i,j,1]=score
                    out[i,j,2]=h
                    out[i,j,3]=z/max(common_a[i]+common_b[j]-z,1e-300)
    return out


@dataclass
class Frame:
    idx:int
    utc:int
    params:np.ndarray
    q:np.ndarray
    valid:np.ndarray
    ids:dict=field(default_factory=dict)


def connections(previous,current,pa,radius,speeds,rsun,minimum=CUTS[0]):
    elapsed=(current.utc-previous.utc)/1e9
    speed=np.r_[0.,speeds]
    displacement=kms_to_px_per_sec(speed,rsun)*elapsed
    shift=displacement/np.diff(radius).mean()
    s=shape_matrix(previous.params,current.params,pa)
    a=_best_spatial(previous.q,current.q,previous.valid,current.valid,shift,minimum)
    return [dict(previous=previous.idx,current=current.idx,old=i,new=j,seconds_elapsed=elapsed,
                 angular=float(s[i,j]),direct=float(a[i,j,0]),aligned=float(a[i,j,1]),
                 velocity_kms=float(speed[int(a[i,j,2])]),displacement_px=float(displacement[int(a[i,j,2])]),
                 common_iou=float(a[i,j,3]),spatial_upper=float(a[i,j,4]),pruned=bool(a[i,j,4]<minimum-1e-10))
            for i in range(len(previous.params)) for j in range(len(current.params))]


def decision(edges,mode,cut,history,frame,next_id):
    """Unique parent identity and reciprocal anchor; ambiguity remains residual."""
    key="angular" if mode=="T1" else "aligned"
    active={p.idx:p for p in (history if mode=="T3" else history[-1:])}
    last=max(active,default=-1)
    candidates=[]
    for j in range(len(frame.params)):
        by={}
        for e in edges:
            if e["previous"] not in active or e["new"]!=j or e[key]<cut:
                continue
            old=active[e["previous"]]
            tid=int(old.ids[mode][e["old"]])
            if tid:
                by.setdefault(tid,[]).append(e)
        # Older evidence can bridge only with support at two distinct previous times.
        candidates.append({tid:rows for tid,rows in by.items()
                           if max(e["previous"] for e in rows)==last==frame.idx-1
                           or mode=="T3" and len({e["previous"] for e in rows})>=2})
    anchors={}
    for j,by in enumerate(candidates):
        if len(by)==1:
            tid,rows=next(iter(by.items()))
            best=max(rows,key=lambda e:(e[key],e["previous"],-e["old"]))
            anchors[j]=(tid,best,len({e["previous"] for e in rows}))
    claims=Counter(t for t,e,n in anchors.values())
    parent_claims=Counter((t,e["previous"],e["old"]) for t,e,n in anchors.values())
    ids=np.zeros(len(frame.params),np.int32)
    logs=[]
    for j,by in enumerate(candidates):
        record=dict(mode=mode,frame=frame.idx,component=j,candidate_ids=sorted(by),
                    candidate_nodes=sum(map(len,by.values())),track=0,reason="ambiguous_merge")
        if not by:
            ids[j]=next_id
            next_id+=1
            record["reason"]="birth"
        elif j in anchors:
            tid,e,n=anchors[j]
            unique=parent_claims[tid,e["previous"],e["old"]]==1
            if unique and (claims[tid]==1 or mode=="T3" and n>=2):
                ids[j]=tid
                record.update(reason="continue",link=e,historical_frames=n,
                              potential_split=claims[tid]>1)
            else:
                record["reason"]="ambiguous_split"
        record["track"]=int(ids[j])
        logs.append(record)
    return ids,next_id,logs


@dataclass
class Tracker:
    cut:float=PRIMARY
    history:list=field(default_factory=list)
    counters:dict=field(default_factory=lambda:{m:1 for m in METHODS})
    last:int|None=None

    def update(self,frame,available,pa,radius,speeds,rsun):
        tick=perf_counter()
        previous={(m,int(t)) for m in METHODS for f in (self.history if m=="T3" else self.history[-1:])
                  for t in f.ids[m] if t}
        if not available or self.last is not None and (frame.utc-self.last)/HOUR>1.25:
            self.history=[]
        self.last=frame.utc
        self.history=[f for f in self.history if frame.utc-f.utc<=6*HOUR]
        edges=[]
        decisions=[]
        if available:
            for f in self.history:
                if len(f.params) and len(frame.params):
                    edges.extend(connections(f,frame,pa,radius,speeds,rsun))
            for m in METHODS:
                ids,self.counters[m],log=decision(edges,m,self.cut,self.history,frame,self.counters[m])
                frame.ids[m]=ids
                decisions.extend(log)
            self.history.append(frame)
        else:
            frame.ids={m:np.empty(0,np.int32) for m in METHODS}
        # T1/T2 cannot use nodes beyond the immediately preceding observation.
        retained=set((m,int(t)) for m in METHODS for t in frame.ids[m] if t)
        retained|={("T3",int(t)) for f in self.history for t in f.ids["T3"] if t}
        return edges,decisions,sorted(previous-retained),perf_counter()-tick
