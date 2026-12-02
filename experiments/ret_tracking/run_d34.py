"""Replay fixed D32 snapshots through D34 competition-first methods."""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass,replace
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import load,INPUTS,FOCUS,d29
from experiments.ret_tracking.d33_model import Persistent,distance,frames_witness
from experiments.ret_tracking.d30_ridge import RESET,WINDOW
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.run_d31 import frame_at,patch,pending_patch,write
from experiments.ret_tracking.d29_review import ref,reference_summary
from experiments.ret_tracking.d34_audits import ROOT,D33,patch_decomposition
from experiments.ret_tracking.d34_compete import Competition

PRIMARY=("C0","C0-F","C1","C2","C3")
SECONDARY=("C0","C1","C3")
SENSITIVITY=("C0","C1")


@dataclass
class Replay:
    pa: np.ndarray
    rad: np.ndarray
    velocities: np.ndarray
    rsun: float
    modes: tuple=PRIMARY
    k: float=1.
    previous: int | None=None

    def __post_init__(self):
        self.history=[]
        coord=self.pa,self.rad,self.velocities,self.rsun
        self.engines={m:Persistent(*coord,"P4",k=self.k) if m=="C0" else Competition(
            *coord,"P4",k=self.k,method=m) for m in self.modes}

    def step(self,f,available,detail=False):
        start=perf_counter()
        if not available or self.previous is not None and f.utc-self.previous>RESET:
            self.history.clear()
        self.previous=f.utc
        self.history=[p for p in self.history if f.utc-p.utc<=WINDOW]
        if available:
            self.history.append(f)
            hypotheses=discovery(self.history,self.pa,self.rad,self.velocities,self.rsun,width=2,score="S2")
        else:
            hypotheses=([],None,None)
        discover=perf_counter()-start
        t=perf_counter()
        current=frames_witness(f,self.pa) if available else []
        prepare=perf_counter()-t
        for m,track in self.engines.items():
            t=perf_counter()
            ids,o,h,tr,st,ex,phase=track.update(f,available,hypotheses,current,detail)
            ans=dict(ids=ids.tolist(),objects=o,hypotheses=h,trials=tr,states=st,expired=ex)
            yield m,ans,dict(global_s=discover,prepare_s=prepare,mode_s=perf_counter()-t,**phase)


def available_birth_diagnostic(replay,method,f,ans):
    """Focused counterfactual for representative witness reservation, no state update."""
    state=replay.engines[method]
    losers={r["component"] for r in ans["trials"] if r["reason"]=="lost_competition"}
    ambiguous={o["component"] for o in ans["objects"] if o["state"]=="ambiguous"}
    if not losers:
        return []
    history=[]; identities={}
    for z in replay.history:
        idx=[j for j in range(len(z.params)) if (z.idx,j) not in state.members and
             not (z.idx==f.idx and j in ambiguous)]
        identities[z.idx]=idx
        history.append(Frame(z.idx,z.utc,z.params[idx],z.q[idx],z.valid))
    found,_,_=discovery(history,replay.pa,replay.rad,replay.velocities,replay.rsun,width=2,score="S2")
    return [dict(component=j,original_representative=max((h["n"] for h in ans["hypotheses"]
            if h["members"][-1][1]==j),default=0),original_reserved=max((h["n"] for h in ans["hypotheses"]
            if h["members"][-1][1]==j and h["decision"]=="reserved_confirmed_membership"),default=0),
            available_only=max((h["n"] for h in found if identities[f.idx][h["members"][-1][1]]==j),default=0))
            for j in sorted(losers)]


def run(root,day,key,k=1.):
    start=perf_counter()
    d,rad,rsun,models,src=load(day,key)
    loc=root/day/(key if k==1 else f"{key}-sigma{k:g}")
    loc.mkdir(parents=True)
    aroot=D33/day/key
    prior_sigma={.5:"P4-0.5",1.:"P4-1",2.:"P4-2"}[k]
    prior=[]
    with gzip.open(aroot/"decisions.jsonl.gz","rt") as r:
        for z in map(json.loads,r):
            prior.append(z["modes"][prior_sigma])
    with np.load(aroot/"ownership.npz") as old:
        j=list(old["methods"]).index(prior_sigma)
        original={m:old[m][j] for m in ("online","pending","delayed")}
    modes=(PRIMARY if key=="B2-100" else SECONDARY) if k==1 else SENSITIVITY
    replay=Replay(d.pa,rad,d29.prior.V,rsun,modes,k)
    tested=key=="B2-100" and k==1
    cutoff=37 if day=="20101212" else 118
    index={m:j for j,m in enumerate(modes)}
    imgs=np.zeros((len(modes),*d.states.shape),np.int32)
    p0=np.zeros_like(imgs); later=np.zeros_like(imgs)
    frame_rows=[]; timings=[]; expected=[]; causal=[]; residual=[]; comps=[]
    refinements=[]; track_rows=[]; births=[]; losers=[]; regions=[]; birth_audit=[]
    pending_losers=defaultdict(set)
    read_s=perf_counter()-start
    reference=None
    if day=="20101212" and tested:
        rd=ref.d19.d18.Inputs(day)
        z,*_=ref.read(d29.base.D22,day)
        reference=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"]
    with gzip.open(loc/"decisions.jsonl.gz","wt") as f:
        for i,row in enumerate(models):
            t=perf_counter()
            x,keep,_,frame=frame_at(d,i,row)
            input_s=perf_counter()-t
            ok=bool(d.accepted[i] and d.valid[i].any())
            pair=int(d.pairs[i])
            focus=pair in FOCUS[day] and key=="B2-100"
            ans0={}
            for m,ans,tm in replay.step(frame,ok,focus):
                ans0[m]=ans
                j=index[m]
                ids=np.asarray(ans["ids"],np.int32)
                t=perf_counter()
                a,p,res=patch(d,i,x,keep,ids)
                scientific_s=perf_counter()-t
                t=perf_counter()
                pending=pending_patch(d,i,x,keep,ans["objects"],a)
                pending_s=perf_counter()-t
                imgs[j,i],p0[j,i]=a,pending
                assert not np.any((a>0)&(pending>0))
                if m=="C0":
                    assert d29.base.fmt(ans)==d29.base.fmt(prior[i])
                    np.testing.assert_array_equal(a,original["online"][i])
                    np.testing.assert_array_equal(pending,original["pending"][i])
                t=perf_counter()
                if tested and ((day=="20101212" and pair==37) or (np.any(ids) and not a.any() and len(p)>0)):
                    for q in patch_decomposition(d,i,x,keep,ids):
                        residual.append(dict(mode=m,**q))
                residual_s=perf_counter()-t
                if focus and m in ("C1","C2","C3"):
                    for q in available_birth_diagnostic(replay,m,frame,ans):
                        birth_audit.append(dict(mode=m,pair=pair,**q))
                states={r["track"]:r for r in ans["states"]}
                current_obj={r["component"]:r for r in ans["objects"]}
                old_fail=defaultdict(list)
                for r in ans["trials"]:
                    if m not in ("C0",):
                        s=states[r["track"]]
                        comps.append(dict(mode=m,pair=pair,utc=frame.utc,track=r["track"],component=r["component"],
                            old_pa=r["old"]["pa"],old_velocity=r["old"]["velocity"],anchor_frame=s["anchor"][0],
                            anchor_cpa=s["cpa"],anchor_sigma=s["sigma"],**{
                            z:r.get(z) for z in ("predicted_px","cpa","sigma","mass","angular_fraction","conditioned_mass",
                                "s2","absolute","direct","aligned","eligible","rank_s2","rank_absolute","rank_aligned",
                                "winner_score","runner_score","margin","multi_track","eligible_count","reason","shift_bins",
                                "unmatched_previous_mass")},
                            winner=bool(r["accepted"]),final_track=current_obj[r["component"]]["track"],
                            birth_status=current_obj[r["component"]]["state"],proposed=r["proposed"],accepted=r["accepted"]))
                        if r["reason"]=="lost_competition":
                            key0=i,r["component"]
                            pending_losers[m].add(key0)
                            losers.append(dict(mode=m,pair=pair,frame=i,component=r["component"],lost_to_track=r["track"],
                                               final_current_track=current_obj[r["component"]]["track"],
                                               final_current_state=current_obj[r["component"]]["state"]))
                    else:
                        old=bool(r["old_support"][-1]["qualified"])
                        proposed=r["new_support"]
                        old_fail[r["track"]].append((old,bool(proposed and all(w["qualified"] for w in proposed)),r["component"]))
                for tid,r in old_fail.items():
                    if not any(valid for valid,_,_ in r) and any(alt for _,alt,_ in r):
                        refinements.append(dict(pair=pair,utc=frame.utc,track=tid,
                            compatible_refined=";".join(str(j) for _,yes,j in r if yes)))
                for h in ans["hypotheses"]:
                    if h["decision"]=="confirm":
                        w=[tuple(v) for v in h["members"]]
                        births.append(dict(mode=m,pair=pair,utc=frame.utc,component=w[-1][1],witnesses=";".join(
                            f"{d.pairs[k]}/{j}" for k,j in w),from_loser_history=any(q in pending_losers[m] for q in w)))
                stat=Counter(o["state"] for o in ans["objects"])
                counts=Counter(q["status"] for q in p)
                frame_rows.append(dict(mode=m,frame=i,pair=pair,utc=frame.utc,target=bool(d.target[i]),available=ok,
                    candidates=len(ids),assigned_objects=int((ids>0).sum()),scientific=int((a>0).sum()),
                    pending=int((pending>0).sum()),residual_mass=res,residual_p04=counts["residual"],zero_p04=counts["zero_evidence"],
                    birth=stat["confirm"],continued=stat["continue"],ambiguous=stat["ambiguous"],
                    unsupported=sum(s["state"]=="temporarily_unsupported" for s in states.values()),
                    refinements=sum(r.get("refinements",int(r.get("pa_score") is not None or r.get("n_grid",0)>0))
                                    for r in ans["trials"]) if m!="C0" else len(ans["trials"]),
                    grid_lines=sum(r.get("n_grid",0) for r in ans["trials"]),
                    reserved_birth_hypotheses=sum(h["decision"]=="reserved_confirmed_membership" for h in ans["hypotheses"]),
                    expired=len(ans["expired"])))
                timings.append(dict(mode=m,frame=i,input_s=input_s,scientific_s=scientific_s,
                                    pending_s=pending_s,residual_s=residual_s,**tm))
                if reference is not None and focus:
                    regions.append(dict(mode=m,pair=pair,**reference_summary(a,reference[i])))
            record=d29.base.fmt(dict(frame=i,pair=pair,utc=frame.utc,modes=ans0))
            expected.append(record)
            f.write(record+"\n")
            if i==cutoff and tested:
                checkpoint=pickle.dumps(replay,protocol=pickle.HIGHEST_PROTOCOL)
                (loc/"checkpoint.pkl").write_bytes(checkpoint)
    for i,row in enumerate(models):
        x,keep,_,frame=frame_at(d,i,row)
        for m,s in replay.engines.items():
            j=index[m]
            ids=np.asarray([s.delayed.get((i,k0),0) for k0 in range(len(frame.params))],np.int32)
            later[j,i]=patch(d,i,x,keep,ids)[0]
            if m=="C0":
                np.testing.assert_array_equal(later[j,i],original["delayed"][i])
            frame_rows[i*len(modes)+j]["delayed"]=int((later[j,i]>0).sum())
    for r in losers:
        r["eventual_delayed_id"]=replay.engines[r["mode"]].delayed.get((r["frame"],r["component"]),0)
    for m,s in replay.engines.items():
        path=loc/"model_history"/m
        path.mkdir(parents=True)
        for tid,t in {**s.done,**s.tracks}.items():
            a=[]
            for i,mod in t.versions:
                obj=next(w for w in t.history if w.frame==i)
                a.append(dict(pair=int(d.pairs[i]),utc=obj.utc,component=obj.slot,cpa=obj.cpa,sigma=obj.sigma,
                    angle=mod.pa,radius=mod.at(obj.utc,rsun),ref_radius=mod.radius,ref_utc=mod.utc,
                    velocity=mod.velocity,drift=float(distance(mod.pa,t.initial.pa))))
            write(path/f"T{tid:03d}.csv",a)
            track_rows.append(dict(mode=m,track=tid,first_pair=int(d.pairs[t.history[0].frame]),birth_pair=a[0]["pair"],
                last_pair=a[-1]["pair"],duration_min=(t.history[-1].utc-t.history[0].utc)/6e10,
                latency_min=(t.confirmation-t.history[0].utc)/6e10,ended=tid in s.done,
                witnesses=len(t.history),max_drift=max(z["drift"] for z in a)))
    if tested:
        for tag in ("prefix","future","resume"):
            edge=cutoff+1
            if tag=="resume":
                x=pickle.loads(checkpoint); a0,b0=edge,len(models); v=d
            else:
                x=Replay(d.pa,rad,d29.prior.V,rsun,modes,k); a0,b0=0,edge; v=d.slice(edge)
                if tag=="future":
                    t,e,y=d.times.copy(),d.evidence.copy(),d.projection.copy()
                    t[edge:]+=3600*10**9
                    e[edge:]*=2
                    y[edge:]*=2
                    v=replace(d,times=t,evidence=e,projection=y)
            for i in range(a0,b0):
                p,k0,_,f=frame_at(v,i,models[i])
                pair=int(v.pairs[i])
                old=json.loads(expected[i])["modes"]
                for m,r,_ in x.step(f,bool(v.accepted[i] and v.valid[i].any()),pair in FOCUS[day]):
                    assert d29.base.fmt(r)==d29.base.fmt(old[m])
                    own=patch(v,i,p,k0,np.asarray(r["ids"],np.int32))[0]
                    np.testing.assert_array_equal(own,imgs[index[m],i])
                    np.testing.assert_array_equal(pending_patch(v,i,p,k0,r["objects"],own),p0[index[m],i])
            if tag=="resume":
                for m in modes:
                    assert x.engines[m].delayed==replay.engines[m].delayed
            causal.extend(dict(mode=m,check=tag,frames=b0-a0,exact=True) for m in modes)
    np.savez_compressed(loc/"ownership.npz",methods=modes,online=imgs,pending=p0,delayed=later,utc=d.times,pair=d.pairs,target=d.target)
    for name,items in (("frames",frame_rows),("runtime_frames",timings),("competition",comps),("tracks",track_rows),
                       ("causality",causal),("patch_residuals",residual),("births",births),("competition_losers",losers),
                       ("birth_witness_diagnostic",birth_audit),("refinement_only",refinements),("reference_regions",regions)):
        write(loc/f"{name}.csv",items)
    write(loc/"c0_parity.csv",[dict(frames=len(models),archived_mode=prior_sigma,online=True,pending=True,
                                    delayed=True,exact_decisions_and_models=True)])
    (loc/"inputs.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in [*src,aroot/"ownership.npz",
                                                                            aroot/"decisions.jsonl.gz"]},indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(total_s=perf_counter()-start,load_s=read_s,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rsun_px=rsun)))
    print(day,key,k,"complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",choices=d29.DAYS,required=True)
    p.add_argument("--input",choices=INPUTS,default="B2-100")
    p.add_argument("--sigma",choices=(.5,1.,2.),default=1.,type=float)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(ROOT/a.run_id,a.date,a.input,a.sigma)


if __name__=="__main__":
    main()
