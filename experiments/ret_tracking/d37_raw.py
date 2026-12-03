"""S2 ablations over the frozen C2 scientific contract."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from experiments.ret_tracking.d30_ridge import RESET, WINDOW, kms_to_px_per_sec
from experiments.ret_tracking.d31_global import scan, discovery, prepared
from experiments.ret_tracking.d33_model import (Persistent, Track, Model, domain, distance,
    frames_witness, support, refinement, fixed_grid, sample)
from experiments.ret_tracking.d34_compete import TOL, transport, overlap, resolve

MODES = ("T0","T1","T2","T3")


def raw_profile(witnesses):
    raw = np.stack([o.absolute * o.mass for o in witnesses])
    valid = np.stack([o.valid for o in witnesses])
    floor = np.stack([np.where(np.isfinite(o.floor), np.nextafter(TOL/5,np.inf), np.inf)
                      for o in witnesses])
    return raw,valid,floor


def usable(row):
    return bool(row["samples"] and row["angular_eligible"] and row["raw"] > TOL)


@njit(cache=True)
def rank_raw_qualified_s2(profile,normal,valid,floor,shifts,angles):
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
            if sample(normal[-1,a],valid[-1,a],float(r))<floor[-1,a]:
                continue
            for v in range(nv):
                possible+=1
                if abs(shifts[0,v])<1:
                    continue
                score=now
                passes=True
                for j in range(members-2,-1,-1):
                    s=sample(profile[j,a],valid[j,a],r+shifts[j,v])
                    if sample(normal[j,a],valid[j,a],r+shifts[j,v])<floor[j,a]:
                        passes=False
                        break
                    score+=s
                if passes:
                    score/=members
                    per_angle[i]=max(per_angle[i],score)
                    if score>best[0]:
                        best=(score,a,r,v)
    return best,possible,per_angle


def raw_refinement(members,angles,pa,rad,speeds,rsun,*,retain_s2=False):
    dt=(np.asarray([o.utc for o in members],dtype=np.int64)-members[-1].utc)/1e9
    shifts=dt[:,None]*kms_to_px_per_sec(speeds,rsun)[None]/np.diff(rad).mean()
    p,v,f=raw_profile(members)
    if retain_s2:
        normal=np.stack([o.profile for o in members])
        floor=np.stack([o.floor for o in members])
        best,n,curve=rank_raw_qualified_s2(p,normal,v,floor,shifts,angles)
    else:
        best,n,curve=fixed_grid(p,v,f,shifts,angles)
    _,a,r,vel=best
    model=Model(float(pa[a]),float(rad[r]),float(speeds[vel]),members[-1].utc) if a>=0 else None
    return model,n,curve*5*len(members)


def raw_discovery(history,pa,radius,speeds,rsun):
    if len(history)<2 or not len(history[-1].params):
        return [],None,None
    keys=[(f.idx,j) for f in history for j in range(len(f.params))]
    if len(keys)>128:
        raise ValueError("Native discovery supports at most 128 objects")
    field=np.concatenate([f.q for f in history])
    mask=np.concatenate([np.broadcast_to(f.valid,f.q.shape) for f in history])
    _,valid,s2_floor,absolute=prepared(field,mask,pa,"S2")
    raw=absolute*field.sum(axis=(1,2))[:,None,None]
    floor=np.where(np.isfinite(s2_floor),np.nextafter(TOL/5,np.inf),np.inf)
    starts=np.r_[0,np.cumsum([len(f.params) for f in history])]
    utc=np.asarray([f.utc for f in history])
    velocity=np.r_[speeds,0.,-speeds]
    dr=np.diff(radius)
    np.testing.assert_allclose(dr,dr.mean(),rtol=1e-5)
    shift=(utc-utc[-1])[:,None]/1e9*kms_to_px_per_sec(velocity,rsun)[None]/dr.mean()
    found,maps,volume=scan(raw,valid,starts,shift,floor,2,2,False)
    output=[]
    for (m0,m1),(score,a,r,v,total) in found.items():
        bits=int(m0)|(int(m1)<<64)
        members=[j for j in range(len(keys)) if bits & (1<<j)]
        parts=[]
        for j in members:
            f=np.searchsorted(starts,j,side="right")-1
            x=r+shift[f,v]+np.arange(-2,3)
            lo=np.floor(x).astype(int).clip(0,len(radius)-1)
            hi=np.ceil(x).astype(int).clip(0,len(radius)-1)
            good=(x>=0)&(x<=len(radius)-1)&valid[j,a,lo]&valid[j,a,hi]
            strength=np.where(good,np.interp(x,np.arange(len(radius)),raw[j,a]),0.).sum()
            mass=field[j].sum()
            parts.append(dict(frame=keys[j][0],component=keys[j][1],utc=int(utc[f]),
                full_fraction=float(strength/mass) if mass else 0.,raw=float(strength),
                valid_samples=int(good.sum()),outside_samples=int(((x<0)|(x>len(radius)-1)).sum())))
        output.append(dict(members=[keys[j] for j in members],n=len(members),score=score*5*len(history),
            angle=float(pa[a]),radius=float(radius[r]),velocity=float(speeds[v]),
            alternatives=total-1,support=parts))
    output.sort(key=lambda h:(-h["n"],-h["score"],h["members"],h["angle"],h["radius"],h["velocity"]))
    return output,maps,volume


@dataclass
class RawCompetition(Persistent):
    """C2 update order, reservation, and lifecycle retained from D34 Competition."""
    method: str = "T1"

    def update(self,f,available,discovered=None,current=None,detail=False):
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
        tm=dict(support=0.,absolute=0.,transport=0.,overlap=0.,competition=0.,refine=0.,birth=0.)
        if not available:
            return ids,[],[],[],[],expired,tm
        self.history.append(f)
        if current is None:
            current=frames_witness(f,self.pa)
        self.witness.update({o.key:o for o in current})
        frames={x.idx:x for x in self.history}
        by_slot={x.slot:x for x in current}
        domains={}
        states=[]; rows=[]
        # Every comparison below uses the immutable model at the start of this observation.
        for tid,t in sorted(self.tracks.items()):
            last=t.history[-1]
            old=t.current
            pa_bins=domain(self.pa,last.cpa,last.sigma,self.k)
            domains[tid]=pa_bins
            state=dict(track=tid,anchor=last.key,anchor_utc=last.utc,cpa=last.cpa,sigma=last.sigma,
                       initial=t.initial.row(),old=old.row(),predicted_px=old.at(f.utc,self.rsun),
                       domain_bins=len(pa_bins),bounds=[float((last.cpa-self.k*last.sigma)%360),
                                                       float((last.cpa+self.k*last.sigma)%360)],
                       domain=pa_bins.tolist() if detail else None,
                       old_in_domain=int(np.argmin(distance(self.pa,old.pa))) in pa_bins)
            states.append(state)
            if not current:
                continue
            last_frame=frames[last.frame]
            previous_q=last_frame.q[last.slot]
            dt=(f.utc-last.utc)/1e9
            ds=kms_to_px_per_sec(old.velocity,self.rsun)*dt/np.diff(self.radius).mean()
            tick=perf_counter()
            adv=transport(previous_q,last_frame.valid,f.valid,ds)
            direct=transport(previous_q,last_frame.valid,f.valid,0.)
            tm["transport"]+=perf_counter()-tick
            angle=int(np.argmin(distance(self.pa,old.pa)))
            for o in current:
                tick=perf_counter()
                b=support(old,[o],self.pa,self.radius,self.rsun)[0]
                tm["support"]+=perf_counter()-tick
                tick=perf_counter()
                conditioned=float(o.absolute[angle].sum())
                tm["absolute"]+=perf_counter()-tick
                tick=perf_counter()
                j0=overlap(previous_q,f.q[o.slot],direct)
                j1=overlap(previous_q,f.q[o.slot],adv)
                tm["overlap"]+=perf_counter()-tick
                rows.append(dict(track=tid,component=o.slot,old=old.row(),old_support=[b],predicted_px=b["predicted_radius"],
                    cpa=o.cpa,sigma=o.sigma,mass=o.mass,angular_fraction=conditioned,
                    conditioned_mass=conditioned*o.mass,s2=b["score"],absolute=b["raw"],direct=j0,aligned=j1,
                    shift_bins=float(ds),unmatched_previous_mass=float(previous_q.sum()-adv.sum()),
                    eligible=usable(b),s2_eligible=b["qualified"],refinements=0,n_grid=0,
                    reason="frozen_model_ineligible",accepted=None,proposed=None,new_support=None))
        tick=perf_counter()
        winners,blocked=resolve(rows,"C2")
        tm["competition"]+=perf_counter()-tick
        accepted={}
        for row in winners:
            tid=row["track"]
            obj=by_slot[row["component"]]
            t=self.tracks[tid]
            witnesses=[*t.history,obj]
            tick=perf_counter()
            old=t.current
            before=support(old,witnesses,self.pa,self.radius,self.rsun)
            args=witnesses,domains[tid],self.pa,self.radius,self.speeds,self.rsun
            if self.method=="T1":
                proposed,n,curve=refinement(*args)
            else:
                proposed,n,curve=raw_refinement(*args,retain_s2=self.method=="T2-R")
            model=old
            chosen=before
            row.update(old_support=before,refinements=1,n_grid=n,pa_score=curve.tolist() if detail else None)
            row["refinement_decision"]="no_admissible_grid_model"
            if proposed is not None:
                after=support(proposed,witnesses,self.pa,self.radius,self.rsun)
                row.update(proposed=proposed.row(),new_support=after,
                           delta_pa=float(distance(old.pa,proposed.pa)),delta_v=proposed.velocity-old.velocity,
                           delta_r=float(proposed.at(f.utc,self.rsun)-old.at(f.utc,self.rsun)))
                if self.method=="T1":
                    eligible=all(z["qualified"] for z in after)
                    improve=not all(z["qualified"] for z in before) or (
                        np.mean([z["score"] for z in after])>np.mean([z["score"] for z in before])+TOL)
                else:
                    gate=(lambda z:z["qualified"]) if self.method=="T2-R" else usable
                    eligible=all(gate(z) for z in after)
                    improve=sum(z["raw"] for z in after)>sum(z["raw"] for z in before)+TOL
                row["refinement_decision"]="ineligible" if not eligible else "no_improvement"
                if eligible and improve:
                    model,chosen=proposed,after
                    row["refinement_decision"]="accepted"
            tm["refine"]+=perf_counter()-tick
            row["accepted"]=model.row()
            row["reason"]="fixed" if model==old else "refined"
            t.versions.append((f.idx,model))
            t.current=model
            t.history.append(obj)
            self.members[obj.key]=self.delayed[obj.key]=tid
            ids[obj.slot]=tid
            accepted[obj.slot]=dict(angle=model.pa,radius=model.at(f.utc,self.rsun),velocity=model.velocity,
                                     n=len(chosen),support=chosen,decision="continue")
        tick=perf_counter()
        if discovered is None:
            if self.method=="T3":
                discovered=raw_discovery(self.history,self.pa,self.radius,self.speeds,self.rsun)
            else:
                discovered=discovery(self.history,self.pa,self.radius,self.speeds,self.rsun,width=2,score="S2")
        hypotheses=[]
        for h in discovered[0]:
            keys=[tuple(k) for k in h["members"]]
            slot=keys[-1][1]
            reason="pending"
            if any(key in self.members for key in keys):
                reason="reserved_confirmed_membership"
            elif slot in blocked:
                reason="unresolved_continuation"
            elif h["n"]>=3:
                t=Model.from_ridge(h,f.utc)
                tid=self.next_id
                self.next_id+=1
                self.tracks[tid]=Track(t,t,[self.witness[key] for key in keys],f.utc,[(f.idx,t)])
                for key in keys:
                    self.members[key]=self.delayed[key]=tid
                ids[slot]=tid
                reason="confirm"
                accepted[slot]=dict(**h,decision=reason)
            hypotheses.append(dict(**h,decision=reason))
        tm["birth"]+=perf_counter()-tick
        output=[]
        for obj,tid in zip(current,ids):
            best=accepted.get(obj.slot) or next((h for h in hypotheses if h["members"][-1][1]==obj.slot),None)
            keys=best.get("members",[]) if best else []
            p=next((self.pending[tuple(k)] for k in keys if tuple(k) in self.pending),None)
            if p is None:
                p=self.next_pending
                self.next_pending+=1
            self.pending[obj.key]=p
            output.append(dict(component=obj.slot,track=int(tid),group=p,
                state=best["decision"] if tid else ("ambiguous" if obj.slot in blocked else "pending"),
                support=best["n"] if best else 1,fit=best))
        for state in states:
            state["state"]="associated" if state["track"] in ids else "temporarily_unsupported"
        assert len(set(ids[ids>0]))==np.count_nonzero(ids)
        return ids,output,hypotheses,rows,states,expired,tm
