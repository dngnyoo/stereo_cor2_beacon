"""Persistent motion association with D31-conditioned fixed-membership support."""
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from numba import njit

from experiments.ret_tracking.d30_ridge import RESET,WINDOW,kms_to_px_per_sec,corridor
from experiments.ret_tracking.d31_global import discovery,prepared


def distance(a,b):
    return np.abs((a-b+180.)%360.-180.)


def domain(pa,cpa,sigma,k):
    return np.arange(len(pa)) if k is None else np.flatnonzero(distance(pa,cpa)<=k*sigma)


@dataclass(frozen=True)
class Model:
    pa: float
    radius: float
    velocity: float
    utc: int

    @classmethod
    def from_ridge(cls,h,utc):
        return cls(h["angle"],h["radius"],h["velocity"],utc)

    def at(self,utc,rsun):
        return self.radius+kms_to_px_per_sec(self.velocity,rsun)*(utc-self.utc)/1e9

    def row(self):
        return dict(pa=self.pa,radius=self.radius,velocity=self.velocity,utc=self.utc)


@dataclass
class Witness:
    frame: int
    slot: int
    utc: int
    cpa: float
    sigma: float
    profile: np.ndarray
    valid: np.ndarray
    floor: np.ndarray
    absolute: np.ndarray
    mass: float

    @property
    def key(self):
        return self.frame,self.slot


def frames_witness(f,pa):
    if not len(f.q):
        return []
    mask=np.broadcast_to(f.valid,f.q.shape)
    a,b,c,d=prepared(f.q,mask,pa,"S2")
    return [Witness(f.idx,j,f.utc,*pars[:2],p,v,g,z,float(q.sum()))
            for j,(pars,p,v,g,z,q) in enumerate(zip(f.params,a,b,c,d,f.q))]


def support(model,members,pa,radius,rsun):
    a=int(np.argmin(distance(pa,model.pa)))
    result=[]
    for o in members:
        r=float(model.at(o.utc,rsun))
        coords=np.asarray([r])
        x,n=corridor(o.profile[a],o.valid[a],coords,radius,2)
        absolute,_=corridor(o.absolute[a],o.valid[a],coords,radius,2)
        result.append(dict(frame=o.frame,component=o.slot,utc=o.utc,predicted_radius=r,
            score=float(x[0]),raw=float(absolute[0]*5*o.mass),full_fraction=float(absolute[0]*5),
            samples=int(n[0]),angular_eligible=bool(np.isfinite(o.floor[a])),
            qualified=bool(n[0] and x[0]>=o.floor[a])))
    return result


@njit(cache=True)
def sample(profile,valid,u):
    lo=int(np.floor(u))
    frac=u-lo
    val=0.
    for off in range(-2,3):
        ll=lo+off
        hh=ll+int(frac>1e-10)
        if ll>=0 and hh<len(profile) and valid[ll] and valid[hh]:
            val+=(1.-frac)*profile[ll]+frac*profile[hh]
    return val/5.


@njit(cache=True)
def fixed_grid(profile,valid,floor,shifts,angles):
    """All qualified witnesses must support a candidate grid line."""
    members,_,radii=profile.shape
    nv=shifts.shape[1]
    best=(-1.,-1,-1,-1)
    per_angle=np.zeros(len(angles))
    possible=0
    for i in range(len(angles)):
        a=angles[i]
        eligible=True
        for j in range(members):
            if not np.isfinite(floor[j,a]):
                eligible=False
                break
        if not eligible:
            continue
        for r in range(radii):
            now=sample(profile[-1,a],valid[-1,a],float(r))
            if now<floor[-1,a]:
                continue
            for v in range(nv):
                possible+=1
                if abs(shifts[0,v])<1:
                    continue
                score=now
                passes=True
                for j in range(members-2,-1,-1):
                    s=sample(profile[j,a],valid[j,a],r+shifts[j,v])
                    if s<floor[j,a]:
                        passes=False
                        break
                    score+=s
                if passes:
                    score/=members
                    per_angle[i]=max(per_angle[i],score)
                    if score>best[0]:
                        best=(score,a,r,v)
    return best,possible,per_angle


def refinement(members,angles,pa,rad,speeds,rsun):
    dt=(np.array([o.utc for o in members],np.int64)-members[-1].utc)/1e9
    shifts=dt[:,None]*kms_to_px_per_sec(speeds,rsun)[None]/np.diff(rad).mean()
    p,v,f=(np.stack([getattr(o,k) for o in members]) for k in ("profile","valid","floor"))
    best,n,curve=fixed_grid(p,v,f,shifts,angles)
    score,a,r,velocity=best
    mod=Model(float(pa[a]),float(rad[r]),float(speeds[velocity]),members[-1].utc) if a>=0 else None
    return mod,n,curve


def matched_null(model,members,pa,radius,rsun,speeds):
    """Matched-object, matched-angle and nominal support stationary/inward control."""
    a=int(np.argmin(distance(pa,model.pa)))
    dr=np.diff(radius).mean()
    time=(np.array([o.utc for o in members],np.int64)-model.utc)/1e9
    v=np.r_[0.,-speeds]
    coords=radius[None]+kms_to_px_per_sec(v,rsun)[:,None,None]*time[None,:,None]
    # Velocity × member × reference radius.
    values=[]
    for i,o in enumerate(members):
        x,n=corridor(o.profile[a],o.valid[a],coords[:,i,:],radius,2)
        values.append(np.where((n>0)&(x>=o.floor[a]),x,0.))
    val=np.array(values)
    count=(val>0).sum(0)
    score=val.mean(0)
    choices={}
    for name,slice0 in (("stationary",slice(0,1)),("inward",slice(1,None))):
        c=count[slice0]
        s=score[slice0]
        i=int(np.argmax(np.where(c==c.max(),s,-np.inf)))
        choices[name]=(int(c.ravel()[i]),float(s.ravel()[i]))
    selected=support(model,members,pa,radius,rsun)
    outward=(sum(r["qualified"] for r in selected),float(np.mean([r["score"] if r["qualified"] else 0. for r in selected])))
    return dict(outward=outward,**choices,stationary_delta=outward[1]-choices["stationary"][1])


@dataclass
class Track:
    initial: Model
    current: Model
    history: list
    confirmation: int
    versions: list = field(default_factory=list)


@dataclass
class Persistent:
    pa: np.ndarray
    radius: np.ndarray
    speeds: np.ndarray
    rsun: float
    policy: str
    k: float | None = None
    null_gate: bool = False
    tracks: dict = field(default_factory=dict)
    done: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    delayed: dict = field(default_factory=dict)
    witness: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    previous: int | None = None
    next_id: int = 1
    next_pending: int = 1

    def update(self,f,available,discovered=None,current=None,detail=False):
        tick=perf_counter()
        reset=not available or self.previous is not None and f.utc-self.previous>RESET
        self.previous=f.utc
        expired=[]
        for tid,t in list(self.tracks.items()):
            if reset or f.utc-t.history[-1].utc>RESET:
                expired.append(tid)
                self.done[tid]=self.tracks.pop(tid)
        if reset:
            self.history.clear()
            self.witness.clear()
        self.history=[x for x in self.history if f.utc-x.utc<=WINDOW]
        self.witness={k:w for k,w in self.witness.items() if f.utc-w.utc<=WINDOW}
        ids=np.zeros(len(f.params),np.int32)
        timers=dict(support=0.,domain=0.,refine=0.,selection=0.,discovery=0.)
        if not available:
            return ids,[],[],[],[],expired,timers
        self.history.append(f)
        if current is None:
            current=frames_witness(f,self.pa)
        self.witness.update({w.key:w for w in current})
        edges=[]; state=[]; trials=[]
        for tid,t in self.tracks.items():
            anchor=t.history[-1]
            tick=perf_counter()
            angular=domain(self.pa,anchor.cpa,anchor.sigma,self.k)
            timers["domain"]+=perf_counter()-tick
            base=t.history if self.policy in ("P2","P4") else [z for z in t.history if f.utc-z.utc<=WINDOW]
            state.append(dict(track=tid,anchor=anchor.key,anchor_utc=anchor.utc,cpa=anchor.cpa,sigma=anchor.sigma,
                initial=t.initial.row(),old=t.current.row(),predicted_px=t.current.at(f.utc,self.rsun),
                domain_bins=len(angular),bounds=None if self.k is None else [float((anchor.cpa-self.k*anchor.sigma)%360),
                                                                              float((anchor.cpa+self.k*anchor.sigma)%360)],
                wrap=bool(self.k is not None and self.k*anchor.sigma<180 and
                          (anchor.cpa-self.k*anchor.sigma<0 or anchor.cpa+self.k*anchor.sigma>=360)),
                domain=angular.tolist() if detail else None,
                old_in_domain=int(np.argmin(distance(self.pa,t.current.pa))) in angular))
            for obj in current:
                witnesses=[*base,obj]
                tick=perf_counter()
                before=support(t.current,witnesses,self.pa,self.radius,self.rsun)
                timers["support"]+=perf_counter()-tick
                old_ok=all(z["qualified"] for z in before)
                row=dict(track=tid,component=obj.slot,old=t.current.row(),proposed=None,
                         old_support=before,new_support=None,n_grid=0,accepted=None)
                picked=t.current if old_ok else None
                chosen=before if old_ok else None
                if self.policy!="P1" and len(witnesses)>=2:
                    tick=perf_counter()
                    proposed,examined,curve=refinement(witnesses,angular,self.pa,self.radius,self.speeds,self.rsun)
                    timers["refine"]+=perf_counter()-tick
                    row["n_grid"]=examined
                    row["pa_score"]=curve.tolist() if detail else None
                    if proposed is not None:
                        after=support(proposed,witnesses,self.pa,self.radius,self.rsun)
                        row.update(proposed=proposed.row(),new_support=after,
                                   delta_pa=float(distance(t.current.pa,proposed.pa)),
                                   delta_v=proposed.velocity-t.current.velocity,
                                   delta_r=float(proposed.at(f.utc,self.rsun)-t.current.at(f.utc,self.rsun)),
                                   shared_max_delta_r=max(abs(proposed.at(w.utc,self.rsun)-t.current.at(w.utc,self.rsun))
                                                         for w in base))
                        if all(z["qualified"] for z in after) and (not old_ok or
                                np.mean([z["score"] for z in after])>np.mean([z["score"] for z in before])+1e-12):
                            picked,chosen=proposed,after
                if picked is None:
                    row["reason"]="no_line_preserves_all_witnesses"
                else:
                    row["reason"]="admissible"
                    edges.append((tid,obj,picked,chosen,row))
                trials.append(row)
        tick=perf_counter()
        per_track=Counter(edge[0] for edge in edges)
        per_obj=Counter(edge[1].slot for edge in edges)
        blocked=set()
        fit={}
        for tid,obj,model,scores,row in edges:
            if per_track[tid]!=1 or per_obj[obj.slot]!=1:
                row["reason"]="exclusive_conflict"
                blocked.add(obj.slot)
                continue
            t=self.tracks[tid]
            row["reason"]="fixed" if model==t.current else "refined"
            row["accepted"]=model.row()
            t.versions.append((f.idx,model))
            t.current=model
            t.history.append(obj)
            self.members[obj.key]=self.delayed[obj.key]=tid
            ids[obj.slot]=tid
            fit[obj.slot]=dict(angle=model.pa,radius=model.at(f.utc,self.rsun),velocity=model.velocity,
                               n=len(scores),support=scores,decision="continue")
        timers["selection"]+=perf_counter()-tick
        tick=perf_counter()
        if discovered is None:
            discovered=discovery(self.history,self.pa,self.radius,self.speeds,self.rsun,width=2,score="S2")
        hypotheses=discovered[0]
        decisions=[]
        for h in hypotheses:
            keys=[tuple(k) for k in h["members"]]
            slot=keys[-1][1]
            reason="pending"
            extra={}
            if any(key in self.members for key in keys):
                reason="reserved_confirmed_membership"
            elif slot in blocked:
                reason="unresolved_continuation"
            elif h["n"]>=3:
                mod=Model.from_ridge(h,f.utc)
                accepted=[self.witness[key] for key in keys]
                if self.null_gate:
                    extra["direction_test"]=matched_null(mod,accepted,self.pa,self.radius,self.rsun,self.speeds)
                a=extra.get("direction_test")
                if a is not None and a["outward"]<=max(a["stationary"],a["inward"]):
                    reason="matched_null_not_worse"
                else:
                    tid=self.next_id
                    self.next_id+=1
                    self.tracks[tid]=Track(mod,mod,accepted,f.utc,[(f.idx,mod)])
                    for key in keys:
                        self.members[key]=self.delayed[key]=tid
                    ids[slot]=tid
                    reason="confirm"
                    fit[slot]=dict(**{k:v for k,v in h.items() if k!="decision"},decision=reason,**extra)
            decisions.append(dict(**h,decision=reason,**extra))
        timers["discovery"]+=perf_counter()-tick
        rows=[]
        for obj,tid in zip(current,ids):
            best=fit.get(obj.slot) or next((h for h in decisions if h["members"][-1][1]==obj.slot),None)
            members=best.get("members",[]) if best else []
            p=next((self.pending[tuple(k)] for k in members if tuple(k) in self.pending),None)
            if p is None:
                p=self.next_pending
                self.next_pending+=1
            self.pending[obj.key]=p
            rows.append(dict(component=obj.slot,track=int(tid),group=p,
                state=best["decision"] if tid else ("ambiguous" if obj.slot in blocked else "pending"),
                support=best["n"] if best else 1,fit=best))
        for row in state:
            row["state"]="associated" if row["track"] in ids else "temporarily_unsupported"
        return ids,rows,decisions,trials,state,expired,timers
