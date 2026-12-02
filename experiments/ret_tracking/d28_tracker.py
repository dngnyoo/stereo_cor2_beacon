"""Factorial evidence/velocity comparisons using the D27 identity policy."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d27_volume import Frame, connections, decision, guided, HOUR
from experiments.ret_tracking.d28_transport import transport, quantiles, overlap, qualify
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

PAIR=tuple(f"E{e}-V{v}" for e in range(2) for v in range(4))
GRAPHS=("T3-original","T3-qualified-V0","T3-qualified-V2")
MODES=PAIR+GRAPHS


def attributes(name):
    if name in PAIR:
        return int(name[1]),int(name[-1]),"T2"
    return int(name!="T3-original"),int(name[-1]) if name!="T3-original" else 0,"T3"


@dataclass
class Observation:
    frame:Frame
    velocity:np.ndarray
    quant:np.ndarray
    coverage:np.ndarray
    mass:np.ndarray
    selected:np.ndarray


def observe(i,utc,p,pa,evidence,valid,projection,velocity,cut,angles=None):
    _,_,w,r=guided(p,pa,projection,evidence,valid)
    q,mass,selected,res=qualify(w,r,evidence,cut)
    v=np.where(valid&np.isfinite(velocity)&(velocity>0),velocity,np.nan)
    qv,fraction=zip(*(quantiles(a,v) for a in q)) if len(q) else ([],[])
    f=Frame(i,int(utc),p,q,valid)
    return Observation(f,v,np.array(qv).reshape(-1,3),np.asarray(fraction),mass,selected),w,r,res


def scores(left,right,pa,radius,speeds,rsun,timing):
    a,b=left.frame,right.frame
    elapsed=(b.utc-a.utc)/1e9
    if not len(a.params) or not len(b.params):
        return []
    tick=perf_counter()
    edges=connections(a,b,pa,radius,speeds,rsun)
    timing["exhaustive_seconds"]+=perf_counter()-tick
    tick=perf_counter()
    rep=[transport(x,left.quant[i,1],b.valid,radius,rsun,elapsed) for i,x in enumerate(a.q)]
    timing["representative_transport_seconds"]+=perf_counter()-tick
    tick=perf_counter()
    fwd=[transport(x,left.velocity,b.valid,radius,rsun,elapsed) for x in a.q]
    timing["forward_seconds"]+=perf_counter()-tick
    tick=perf_counter()
    back=[transport(x,right.velocity,a.valid,radius,rsun,elapsed,-1) for x in b.q]
    timing["backward_seconds"]+=perf_counter()-tick
    tick=perf_counter()
    for r in edges:
        i,j=r["old"],r["new"]
        m,n=left.mass[i],right.mass[j]
        x,y=overlap(fwd[i][0],b.q[j],m,n),overlap(back[j][0],a.q[i],n,m)
        r.update(V0=r["aligned"],V1=overlap(rep[i][0],b.q[j],m,n),V2=x,V3=min(x,y),
                 forward=x,backward=y,disagreement=abs(x-y),median=float(left.quant[i,1]),
                 velocity_quantiles=left.quant[i].tolist(),velocity_mass_fraction=float(left.coverage[i]),
                 predicted_displacement_px=float(kms_to_px_per_sec(left.quant[i,1],rsun)*elapsed),
                 forward_mass=fwd[i][1].tolist(),backward_mass=back[j][1].tolist(),
                 representative_mass=rep[i][1].tolist(),source_mass=float(m),current_mass=float(n))
    timing["overlap_seconds"]+=perf_counter()-tick
    return edges


@dataclass
class Tracker:
    mass_cut:float
    association_cut:float=.25
    history:list=field(default_factory=list)
    counters:dict=field(default_factory=lambda:{m:1 for m in MODES})
    last:int|None=None

    def update(self,obj,available,pa,radius,speeds,rsun):
        f=obj.frame
        old={m:{int(x) for h in (self.history if attributes(m)[2]=="T3" else self.history[-1:])
                 for x in h.frame.ids[m] if x} for m in MODES}
        if not available or self.last is not None and f.utc-self.last>1.25*HOUR:
            self.history=[]
        self.last=f.utc
        self.history=[h for h in self.history if f.utc-h.frame.utc<=6*HOUR]
        timing={k:0. for k in ("exhaustive_seconds","representative_transport_seconds","forward_seconds","backward_seconds","overlap_seconds","association_seconds")}
        edges=[]
        log=[]
        if available:
            for h in self.history:
                edges.extend(scores(h,obj,pa,radius,speeds,rsun,timing))
            tick=perf_counter()
            for m in MODES:
                e,v,kind=attributes(m)
                current=np.flatnonzero(obj.selected) if e else np.arange(len(f.params))
                history=[Frame(h.frame.idx,h.frame.utc,h.frame.params,h.frame.q,h.frame.valid,
                               {kind:h.frame.ids[m]}) for h in self.history]
                candidates={int(j):i for i,j in enumerate(current)}
                admissible=[{**r,"new":candidates[r["new"]],"aligned":r[f"V{v}"],"snapshot_new":r["new"]}
                            for r in edges if r["new"] in candidates and
                            (kind=="T3" or r["previous"]==f.idx-1)]
                subset=Frame(f.idx,f.utc,f.params[current],f.q[current],f.valid)
                keep,self.counters[m],rows=decision(admissible,kind,self.association_cut,history,subset,self.counters[m])
                ids=np.zeros(len(f.params),np.int32)
                ids[current]=keep
                f.ids[m]=ids
                for r in rows:
                    r["component"]=int(current[r["component"]])
                    r["mode"]=m
                log.extend(rows)
                log.extend(dict(mode=m,frame=f.idx,component=int(j),track=0,reason="mass_rejected",
                                candidate_ids=[]) for j in np.flatnonzero(~obj.selected) if e)
            timing["association_seconds"]=perf_counter()-tick
            self.history.append(obj)
        else:
            f.ids={m:np.zeros(len(f.params),np.int32) for m in MODES}
        now={m:{int(x) for h in (self.history if attributes(m)[2]=="T3" else self.history[-1:])
                 for x in h.frame.ids[m] if x} for m in MODES}
        ends=[(m,t) for m in MODES for t in sorted(old[m]-now[m])]
        return edges,log,ends,timing
