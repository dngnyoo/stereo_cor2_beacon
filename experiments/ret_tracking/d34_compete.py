"""Freeze established models for exclusive assignment, then refine winners."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d30_ridge import RESET,WINDOW,kms_to_px_per_sec
from experiments.ret_tracking.d33_model import (Persistent,Track,Model,domain,distance,
                                                  frames_witness,support,refinement)
from experiments.ret_tracking.d31_global import discovery

SCORE={"C1":"s2","C2":"absolute","C3":"aligned"}
TOL=1e-12


def transport(q,valid,target,delta):
    """D27-style linear pull, with out-of-support mass excluded from intersection."""
    rad=np.arange(q.shape[1],dtype=float)-delta
    lo=np.floor(rad).astype(int)
    frac=rad-lo
    hi=lo+(frac>0)
    inside=(lo>=0)&(hi<q.shape[1])
    lo=lo.clip(0,q.shape[1]-1)
    hi=hi.clip(0,q.shape[1]-1)
    ok=inside&valid[:,lo]&valid[:,hi]&target
    return np.where(ok,(1-frac)*q[:,lo]+frac*q[:,hi],0.)


def overlap(old,current,adv):
    """Include full original masses, including unmatched or clipped transport."""
    part=float(np.minimum(adv,current).sum())
    total=float(old.sum()+current.sum()-part)
    return part/total if total>0 else 0.


def resolve(rows,method):
    by_track=defaultdict(list)
    by_obj=Counter()
    for row in rows:
        if row["eligible"]:
            by_track[row["track"]].append(row)
            by_obj[row["component"]]+=1
    winners=[]; blocked=set()
    for tid,group in sorted(by_track.items()):
        multi=any(by_obj[r["component"]]>1 for r in group)
        rankings={}
        for key in SCORE.values():
            order=sorted(group,key=lambda r:(-r[key],r["component"]))
            rankings[key]=order
            for j,r in enumerate(order):
                r[f"rank_{key}"]=j+1
        criterion=SCORE.get(method,"s2")
        ordered=rankings[criterion]
        top=ordered[0]
        second=ordered[1][criterion] if len(ordered)>1 else None
        margin=top[criterion]-second if second is not None else None
        tie=margin is not None and margin<=TOL
        for r in group:
            r.update(eligible_count=len(group),multi_track=multi,winner_score=top[criterion],
                     runner_score=second,margin=margin,rank_metric=criterion)
        if multi or len(group)>1 and (method=="C0-F" or tie):
            reason="multi_track_conflict" if multi else ("abstain_frozen" if method=="C0-F" else "numeric_tie")
            for row in group:
                row["reason"]=reason
                blocked.add(row["component"])
        else:
            winners.append(top)
            for row in group:
                row["reason"]="selected" if row is top else "lost_competition"
    return winners,blocked


@dataclass
class Competition(Persistent):
    method: str = "C1"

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
                    eligible=b["qualified"],refinements=0,n_grid=0,
                    reason="frozen_model_ineligible",accepted=None,proposed=None,new_support=None))
        tick=perf_counter()
        winners,blocked=resolve(rows,self.method)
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
            if proposed is not None:
                after=support(proposed,witnesses,self.pa,self.radius,self.rsun)
                row.update(proposed=proposed.row(),new_support=after,
                           delta_pa=float(distance(old.pa,proposed.pa)),delta_v=proposed.velocity-old.velocity,
                           delta_r=float(proposed.at(f.utc,self.rsun)-old.at(f.utc,self.rsun)))
                if all(z["qualified"] for z in after) and (not all(z["qualified"] for z in before) or
                        np.mean([z["score"] for z in after])>np.mean([z["score"] for z in before])+TOL):
                    model,chosen=proposed,after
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
