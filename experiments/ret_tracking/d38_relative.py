"""Maximum-relative continuation, layered over the D34 C2 contract."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from experiments.ret_tracking.d30_ridge import RESET, WINDOW, kms_to_px_per_sec
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d33_model import (Persistent, Track, Model, domain, distance,
    frames_witness, support, refinement, sample)
from experiments.ret_tracking.d34_compete import TOL, transport, overlap, resolve
from experiments.ret_tracking.d37_raw import usable

MODES=("M0","M1","M2","M3","M4","M5","M6-A","M6-B")
THRESHOLDS={"M3":.75,"M4":.50,"M5":.25,"M6-B":.50}


def native_corridors(witness):
    """Five-bin sums at exact native centers; invalid/outside samples contribute zero."""
    source=np.where(witness.valid,witness.absolute*witness.mass,0.)
    padded=np.pad(source,[(0,0),(2,2)])
    n=source.shape[-1]
    return sum(padded[:,start:start+n] for start in range(5))


def relative(raw, profile, radius, predicted):
    peak=float(np.max(profile,initial=0.))
    maxima=np.flatnonzero(abs(profile-peak)<=TOL) if peak>TOL else np.empty(0,int)
    return dict(e_max=peak,relative=raw/peak if peak>TOL else None,
                maxima=radius[maxima].tolist(),
                nearest_max=float(np.min(abs(radius[maxima]-predicted))) if len(maxima) else None)


def gate(mode, row, diagnostic, spacing):
    if mode in ("M0","M6-A"):
        return row["qualified"]
    if not usable(row):
        return False
    if mode=="M1":
        return True
    if diagnostic["relative"] is None:
        return False
    if mode=="M2":
        return diagnostic["nearest_max"]<=2*spacing+TOL
    return row["raw"]>=THRESHOLDS[mode]*diagnostic["e_max"]


@njit(cache=True)
def anchored_m4_grid(profile,valid,floor,shifts,angles,current_allowed):
    """Original same-witness mean S2 with M4 as the current eligibility gate."""
    members,_,radii=profile.shape
    best=(-1.,-1,-1,-1)
    for a in angles:
        for r in range(radii):
            if not current_allowed[a,r]:
                continue
            now=sample(profile[-1,a],valid[-1,a],float(r))
            for v in range(shifts.shape[1]):
                if abs(shifts[0,v])<1:
                    continue
                score=now
                for j in range(members-2,-1,-1):
                    s=sample(profile[j,a],valid[j,a],r+shifts[j,v])
                    if s<floor[j,a]:
                        break
                    score+=s
                else:
                    score/=members
                    if score>best[0]:
                        best=(score,a,r,v)
    return best


def adapt(mode,old,members,angles,pa,rad,speeds,rsun,native):
    before=support(old,members,pa,rad,rsun)
    if mode=="M6-A":
        proposed,_,_=refinement(members,angles,pa,rad,speeds,rsun)
    else:
        dt=(np.asarray([o.utc for o in members],dtype=np.int64)-members[-1].utc)/1e9
        shifts=dt[:,None]*kms_to_px_per_sec(speeds,rsun)[None]/np.diff(rad).mean()
        p,v,f=(np.stack([getattr(o,name) for o in members]) for name in ("profile","valid","floor"))
        peak=native.max(axis=1,keepdims=True)
        current=(native>=.50*peak)&(native>TOL)&np.isfinite(f[-1,:,None])
        _,a,r,j=anchored_m4_grid(p,v,f,shifts,angles,current)
        proposed=Model(float(pa[a]),float(rad[r]),float(speeds[j]),members[-1].utc) if a>=0 else None
    old_a=int(np.argmin(distance(pa,old.pa)))
    old_rel=relative(before[-1]["raw"],native[old_a],rad,before[-1]["predicted_radius"])
    result=dict(old=old.row(),before=before,old_relative=old_rel["relative"],proposed=None,
                after=None,new_relative=None,gain=None,admissible=False,reason="no_admissible_grid_model")
    if proposed is None:
        return proposed,result
    after=support(proposed,members,pa,rad,rsun)
    a=int(np.argmin(distance(pa,proposed.pa)))
    rel=relative(after[-1]["raw"],native[a],rad,after[-1]["predicted_radius"])
    gain=float(np.mean([x["score"] for x in after])-np.mean([x["score"] for x in before]))
    ok=all(x["qualified"] for x in after[:-1]) and gate(mode,after[-1],rel,np.diff(rad).mean())
    reason="eligible" if ok and gain>TOL else "witness_ineligible" if not ok else "no_objective_improvement"
    result.update(proposed=proposed.row(),after=after,new_relative=rel["relative"],gain=gain,
                  admissible=reason=="eligible",reason=reason)
    return proposed,result


@dataclass
class RelativeCompetition(Persistent):
    """C2 update order, reservation, and lifecycle retained from D34 Competition."""
    method: str = "M4"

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
        native={o.slot:native_corridors(o) for o in current}
        spacing=float(np.diff(self.radius).mean())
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
                rel=relative(b["raw"],native[o.slot][angle],self.radius,b["predicted_radius"])
                rows.append(dict(**rel,track=tid,component=o.slot,old=old.row(),old_support=[b],predicted_px=b["predicted_radius"],
                    cpa=o.cpa,sigma=o.sigma,mass=o.mass,angular_fraction=conditioned,
                    conditioned_mass=conditioned*o.mass,s2=b["score"],absolute=b["raw"],direct=j0,aligned=j1,
                    shift_bins=float(ds),unmatched_previous_mass=float(previous_q.sum()-adv.sum()),
                    eligible=gate(self.method,b,rel,spacing),s2_eligible=b["qualified"],refinements=0,n_grid=0,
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
            proposed,n,curve=refinement(witnesses,domains[tid],self.pa,self.radius,self.speeds,self.rsun)
            model=old
            chosen=before
            row.update(old_support=before,refinements=1,n_grid=n,pa_score=curve.tolist() if detail else None)
            row["refinement_decision"]="no_admissible_grid_model"
            if proposed is not None:
                after=support(proposed,witnesses,self.pa,self.radius,self.rsun)
                row.update(proposed=proposed.row(),new_support=after,
                           delta_pa=float(distance(old.pa,proposed.pa)),delta_v=proposed.velocity-old.velocity,
                           delta_r=float(proposed.at(f.utc,self.rsun)-old.at(f.utc,self.rsun)))
                eligible=all(z["qualified"] for z in after)
                improve=not all(z["qualified"] for z in before) or (
                    np.mean([z["score"] for z in after])>np.mean([z["score"] for z in before])+TOL)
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
        if self.method in ("M6-A","M6-B"):
            frozen_eligible={row["track"] for row in rows if row["eligible"]}
            by_track={}
            contender_count=Counter()
            for row in rows:
                tid,slot=row["track"],row["component"]
                if tid in frozen_eligible or ids[slot] or slot in blocked:
                    continue
                track=self.tracks[tid]
                obj=by_slot[slot]
                proposed,test=adapt(self.method,track.current,[*track.history,obj],domains[tid],
                                    self.pa,self.radius,self.speeds,self.rsun,native[slot])
                row["adaptive"]=test
                if test["admissible"]:
                    by_track.setdefault(tid,[]).append((row,proposed))
                    contender_count[slot]+=1
            for tid,attempts in by_track.items():
                for row,model in attempts:
                    slot=row["component"]
                    if len(attempts)>1 or contender_count[slot]>1:
                        row["adaptive"]["reason"]="adaptive_conflict"
                        blocked.add(slot)
                        continue
                    obj=by_slot[slot]
                    track=self.tracks[tid]
                    row["accepted"]=model.row()
                    row["reason"]="adaptive"
                    row["adaptive"]["reason"]="accepted"
                    track.versions.append((f.idx,model))
                    track.current=model
                    track.history.append(obj)
                    self.members[obj.key]=self.delayed[obj.key]=tid
                    ids[slot]=tid
                    chosen=row["adaptive"]["after"]
                    accepted[slot]=dict(angle=model.pa,radius=model.at(f.utc,self.rsun),velocity=model.velocity,
                        n=len(chosen),support=chosen,decision="continue")
        tick=perf_counter()
        if discovered is None:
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
