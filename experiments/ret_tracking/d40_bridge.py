"""Signed-RD bridge hypotheses and isolated C2 continuation ablations."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from experiments.ret_tracking.d30_ridge import RESET,WINDOW,kms_to_px_per_sec
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d33_model import (Persistent,Track,Model,domain,distance,
    frames_witness,support,refinement)
from experiments.ret_tracking.d34_compete import TOL,transport,overlap,resolve

MODES=("B0","B5-A","B5-B","B5-best","B6-A","B6-B")


@njit(cache=True)
def scan_bridge(field,current,shifts):
    """Linear PA-preserving radial pull, with both source neighbors valid."""
    h,w=field.shape
    result=np.zeros((len(shifts),3),np.float64)
    for t in range(len(shifts)):
        shift=shifts[t]
        offset=int(np.floor(-shift))
        fraction=-shift-offset
        for a in range(h):
            for r in range(max(0,-offset),min(w,w-offset-int(fraction>0.))):
                lo=r+offset
                hi=lo+int(fraction>0.)
                left=field[a,lo]
                right=field[a,hi]
                dest=current[a,r]
                if not np.isfinite(left) or not np.isfinite(right) or not np.isfinite(dest):
                    continue
                v=left+fraction*(right-left)
                result[t,0]+=min(v,dest)
                result[t,1]+=v
                result[t,2]+=dest
    return result


class BridgeContext:
    def __init__(self,signed,weights,meta,radius,velocities,rsun):
        self.signed=signed
        self.weights=weights
        self.meta=meta
        self.dr=float(np.diff(radius).mean())
        self.velocity=np.r_[velocities,0.,-velocities]
        self.rsun=rsun
        self.last=-1
        self.profiles={}
        self.maps={}

    def evaluate(self,i,previous,candidate,velocity):
        if i==0 or self.meta.status.iloc[i]!="available":
            return dict(status=str(self.meta.status.iloc[i]))
        if previous[0]!=i-1:
            return dict(status="previous_track_observation_not_immediate")
        if self.last!=i:
            self.last=i
            self.maps={}
            self.profiles={}
        oldslot=previous[1]
        pairkey=(oldslot,candidate)
        if oldslot not in self.maps:
            a,b=self.signed[i-1:i+1]
            w=self.weights[i-1][oldslot,:,None]
            p=np.maximum(a,0)
            n=np.where(np.isfinite(a),np.maximum(-b,0),np.nan)
            p=np.where(np.isfinite(b),p,np.nan)
            c0=np.minimum(w*p,n)
            c1=w*np.minimum(p,n)
            self.maps[oldslot]=(c0,c1,p*w,n)
        c0,c1,p,n=self.maps[oldslot]
        dt=float(self.meta.current_rd_seconds.iloc[i])
        factor=float(kms_to_px_per_sec(1.,self.rsun))*dt/self.dr
        curr=np.maximum(self.signed[i],0)*self.weights[i][candidate,:,None]
        if pairkey not in self.profiles:
            self.profiles[pairkey]=scan_bridge(c1,curr,self.velocity*factor)
        curve=self.profiles[pairkey]
        k=(len(self.velocity)-1)//2
        j=int(curve[:k,0].argmax())
        l=k+1+int(curve[k+1:,0].argmax())
        pred=scan_bridge(c1,curr,np.array([velocity*factor]))[0]
        mass=float(np.nansum(c1))
        out=float(curve[j,0])
        null=float(max(curve[k,0],curve[l,0]))
        candidate_mass=float(np.nansum(curr))
        return dict(status="available" if mass>TOL and candidate_mass>TOL else "zero_bridge_or_candidate",
            bridge=mass,c0=float(np.nansum(c0)),previous_positive=float(np.nansum(p)),
            current_negative=float(np.nansum(n)),candidate_positive=candidate_mass,
            old_velocity=velocity,predicted_displacement=velocity*factor*self.dr,
            predicted=float(pred[0]),predicted_valid_mass=float(pred[1]),
            predicted_candidate_valid_mass=float(pred[2]),predicted_fov_loss=max(0.,mass-float(pred[1])),
            best_outward=out,best_outward_speed=float(self.velocity[j]),best_outward_shift=float(self.velocity[j]*factor*self.dr),
            stationary=float(curve[k,0]),inward=float(curve[l,0]),inward_speed=float(self.velocity[l]),
            outward_maxima=int((abs(curve[:k,0]-out)<=TOL).sum()),
            fraction_bridge=float(pred[0]/mass) if mass else None,
            fraction_candidate=float(pred[0]/candidate_mass) if candidate_mass else None,
            predicted_pass=bool(velocity>0 and pred[0]>null+TOL),
            best_pass=bool(pred[0]>TOL and out>null+TOL and abs(self.velocity[j]-velocity)*factor<=2+TOL))


def ranked_bridge(rows,context,tracks,i,mode):
    """Keep C2's conservative exclusivity; bridge never arbitrates multi-track claims."""
    by_track=defaultdict(list)
    by_component=Counter()
    for row in rows:
        if row["eligible"]:
            by_track[row["track"]].append(row)
            by_component[row["component"]]+=1
    winners,blocked=resolve(rows,"C2")
    if mode.startswith("B6"):
        for tid,group in by_track.items():
            if len(group)<2 or any(by_component[r["component"]]>1 for r in group):
                continue
            front=sorted(group,key=lambda r:(-r["absolute"],r["component"]))
            tie=front[0]["absolute"]-front[1]["absolute"]<=TOL
            pool=[r for r in front if front[0]["absolute"]-r["absolute"]<=TOL] if mode=="B6-A" else front
            if len(pool)<2:
                continue
            for r in pool:
                r["bridge"]=context.evaluate(i,tracks[tid].history[-1].key,r["component"],r["old"]["velocity"])
            pool=[r for r in pool if r["bridge"].get("predicted_pass")]
            order=sorted(pool,key=lambda r:(-r["bridge"]["predicted"],r["component"]))
            if not order or len(order)>1 and order[0]["bridge"]["predicted"]-order[1]["bridge"]["predicted"]<=TOL:
                continue
            if len(pool)<2 and not tie and mode=="B6-B":
                # A single supported candidate cannot be compared against an unavailable bridge.
                if not all(r["bridge"]["status"]=="available" for r in front):
                    continue
            winner=order[0]
            winners=[r for r in winners if r["track"]!=tid]+[winner]
            for r in group:
                r["reason"]="selected" if r is winner else "lost_competition"
                r["bridge_ranking"]=True
                blocked.discard(r["component"])
        return sorted(winners,key=lambda r:r["track"]),blocked

    free={r["component"] for r in winners}|blocked
    attempts=[]
    originals={}
    for r in rows:
        tid=r["track"]
        slot=r["component"]
        if tid in by_track or slot in free or not r["old_support"][-1]["angular_eligible"] or r["mass"]<=TOL:
            continue
        v=context.evaluate(i,tracks[tid].history[-1].key,slot,r["old"]["velocity"])
        r["bridge"]=v
        eligible=v.get("best_pass") if mode=="B5-best" else v.get("predicted_pass")
        if eligible:
            key=(tid,slot)
            score=v["best_outward"] if mode=="B5-B" else r["absolute"]
            attempts.append(dict(r,eligible=True,absolute=score))
            originals[key]=r
    found,blocked2=resolve(attempts,"C2")
    for r in attempts:
        originals[r["track"],r["component"]]["bridge_decision"]=r["reason"]
    for r in found:
        pick=originals[r["track"],r["component"]]
        pick["bridge_association"]=True
        winners.append(pick)
    return sorted(winners,key=lambda r:r["track"]),blocked|blocked2


@dataclass
class BridgeCompetition(Persistent):
    method: str = "B5-A"
    context: BridgeContext | None = None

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
        winners,blocked=ranked_bridge(rows,self.context,self.tracks,f.idx,self.method)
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
