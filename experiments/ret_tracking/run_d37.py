"""Comparative online replay using immutable D36 Gaussian fields."""
import argparse
from dataclasses import replace
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d30_ridge import RESET,WINDOW
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d33_inputs import FOCUS, load,d29,records
from experiments.ret_tracking.d33_model import frames_witness
from experiments.ret_tracking.d34_compete import Competition
from experiments.ret_tracking.run_d31 import frame_at,patch,pending_patch
from experiments.ret_tracking.run_d36 import OUT as D36
from experiments.ret_tracking.d37_raw import MODES, RawCompetition, raw_discovery

OUT = D36.parent/"ret_d37_raw_evidence_tracking"
ARCHIVE = D36/"v01"
INPUTS = {"G0":"O0","G1":"E5","G2":"E7"}
WEDGES = {"upper_left":(20,80),"main":(90,150)}


class Replay:
    def __init__(self,pa,rad,vel,rsun,modes):
        self.coord = pa,rad,vel,rsun
        self.last = None
        self.history = []
        self.engines = {
            m:Competition(*self.coord,"P4",k=1.,method="C2") if m=="T0" else
            RawCompetition(*self.coord,"P4",k=1.,method=m) for m in modes
        }

    def step(self,f,available,detail=False):
        if not available or self.last is not None and f.utc-self.last>RESET:
            self.history.clear()
        self.last=f.utc
        self.history=[p for p in self.history if f.utc-p.utc<=WINDOW]
        if available:
            self.history.append(f)
        baseline=raw=None
        current=frames_witness(f,self.coord[0]) if available else []
        for m,engine in self.engines.items():
            start=perf_counter()
            if m=="T3":
                raw=raw_discovery(self.history,*self.coord) if available else ([],None,None)
                hypotheses=raw
            else:
                if baseline is None:
                    baseline=discovery(self.history,*self.coord,width=2,score="S2") if available else ([],None,None)
                hypotheses=baseline
            elapsed=perf_counter()-start
            ids,o,h,tr,st,ex,phase=engine.update(f,available,hypotheses,current,detail)
            yield m,dict(ids=ids.tolist(),objects=o,hypotheses=h,trials=tr,states=st,expired=ex),dict(
                discovery_seconds=elapsed,seconds=perf_counter()-start,**{key+"_seconds":v for key,v in phase.items()})


def run(root,day,group,causal=True,modes=MODES):
    loc=root/day/group
    loc.mkdir(parents=True)
    start=perf_counter()
    d,rad,rsun,_,src=load(day,"B2-100")
    mode=INPUTS[group]
    base=ARCHIVE/day
    fits=base/"fitting/models.jsonl.gz"
    logs=base/"tracking/decisions.jsonl.gz"
    array=base/"tracking/ownership.npz"
    rows=[a["model"] for a in records(fits) if a["mode"]==mode]
    old=[a for a in records(logs) if a["mode"]==mode]
    with np.load(array) as f:
        ix=list(f["methods"]).index(mode)
        old_arrays={name:f[name][ix] for name in ("online","pending","delayed")}
    (loc/"input_sha256.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in [*src,fits,logs,array]},indent=2))
    rd=ref.d19.d18.Inputs(day)
    footprint={k:(rd.geometry.patch_pa>=lo)&(rd.geometry.patch_pa<=hi) for k,(lo,hi) in WEDGES.items()}
    replay=Replay(d.pa,rad,d29.prior.V,rsun,modes)
    online=np.zeros((len(modes),*d.states.shape),np.int32)
    pending=np.zeros_like(online)
    delayed=np.zeros_like(online)
    checks=[]; metrics=[]; candidates=[]; birth=[]; witnesses=[]; lifecycle=[]
    expected={m:[] for m in modes}
    cut=38 if day=="20101212" else 118
    with gzip.open(loc/"decisions.jsonl.gz","wt") as output:
        for i,row in enumerate(rows):
            pair=int(d.pairs[i])
            x,k,_,f=frame_at(d,i,row)
            ok=bool(d.accepted[i] and d.valid[i].any())
            for j,(m,a,tm) in enumerate(replay.step(f,ok,pair in FOCUS[day])):
                ids=np.asarray(a["ids"],dtype=np.int32)
                s,_,resid=patch(d,i,x,k,ids)
                p=pending_patch(d,i,x,k,a["objects"],s)
                online[j,i],pending[j,i]=s,p
                assert not np.any((s>0)&(p>0))
                compact=d29.base.fmt(a)
                expected[m].append(compact)
                if m=="T0":
                    assert compact==d29.base.fmt({k:v for k,v in old[i].items() if k not in ("mode","frame","pair")})
                    np.testing.assert_array_equal(s,old_arrays["online"][i])
                    np.testing.assert_array_equal(p,old_arrays["pending"][i])
                output.write(d29.base.fmt(dict(mode=m,frame=i,pair=pair,**a))+"\n")
                common=dict(mode=m,frame=i,pair=pair,utc=pd.Timestamp(int(f.utc),unit="ns",tz="UTC").isoformat(),
                            target=bool(d.target[i]),valid=ok)
                metrics.append(dict(**common,k=len(ids),associated=int((ids>0).sum()),birth=sum(o["state"]=="confirm" for o in a["objects"]),
                    continuation=sum(o["state"]=="continue" for o in a["objects"]),expiry=len(a["expired"]),
                    science=int((s>0).sum()),pending=int((p>0).sum()),residual_mass=resid,
                    **{f"{r}_science":int((s[mask]>0).sum()) for r,mask in footprint.items()},**tm))
                for o in a["objects"]:
                    fit=o.get("fit") or {}
                    slot=o["component"]
                    lifecycle.append(dict(**common,**{key:o[key] for key in ("track","state","group","support","component")},
                        cpa=f.params[slot,0],sigma=f.params[slot,1],q_mass=f.q[slot].sum(),
                        velocity=fit.get("velocity"),angle=fit.get("angle"),radius=fit.get("radius"),
                        patch_count=int((s==o["track"]).sum()) if o["track"] else 0))
                for t in a["trials"]:
                    candidates.append(dict(**common,**{key:t.get(key) for key in (
                        "track","component","cpa","sigma","mass","absolute","s2","angular_fraction","predicted_px",
                        "s2_eligible","eligible","reason","rank_s2","rank_absolute","refinement_decision")},
                        old_angular=t["old"]["pa"],old_velocity=t["old"]["velocity"],
                        accepted_velocity=(t.get("accepted") or {}).get("velocity")))
                    if t.get("new_support"):
                        for before,after in zip(t["old_support"],t["new_support"]):
                            witnesses.append(dict(**common,track=t["track"],witness_pair=int(d.pairs[before["frame"]]),
                                old_raw=before["raw"],new_raw=after["raw"],old_s2=before["score"],new_s2=after["score"],
                                old_radius=before["predicted_radius"],new_radius=after["predicted_radius"],
                                old_qualified=before["qualified"],new_qualified=after["qualified"],
                                accepted=t["reason"]=="refined"))
                h=a["hypotheses"]
                birth.append(dict(**common,hypotheses=len(h),confirm=sum(z["decision"]=="confirm" for z in h),
                    reserved=sum(z["decision"]=="reserved_confirmed_membership" for z in h),
                    max_support=max((z["n"] for z in h),default=0),
                    weak_witnesses=sum(v["raw"]>0 and v["raw"]<=1 for z in h for v in z["support"])))
            if i==cut:
                snap=pickle.dumps(replay)
            if (i+1)%10==0:
                print(day,group,pair,flush=True)
    for j,m in enumerate(modes):
        registry=replay.engines[m].delayed
        for i,row in enumerate(rows):
            x,k,_,f=frame_at(d,i,row)
            ids=np.array([registry.get((i,k0),0) for k0 in range(len(f.params))],np.int32)
            delayed[j,i]=patch(d,i,x,k,ids)[0]
            if m=="T0":
                np.testing.assert_array_equal(delayed[j,i],old_arrays["delayed"][i])
            metrics[i*len(modes)+j]["delayed"]=int((delayed[j,i]>0).sum())
    checks.append(dict(mode="T0",test="archive_exact",frames=len(rows),exact=True))
    if causal:
        for case in ("prefix","future_mutation","resume"):
            if case=="resume":
                machine=pickle.loads(snap)
                view=d
                first,last=cut+1,len(rows)
            else:
                machine=Replay(d.pa,rad,d29.prior.V,rsun,modes)
                first,last=0,cut+1
                view=d.slice(last)
                if case=="future_mutation":
                    evidence,times=d.evidence.copy(),d.times.copy()
                    evidence[last:]*=3
                    times[last:]+=3600*10**9
                    view=replace(d,evidence=evidence,times=times)
            for i in range(first,last):
                x,k,_,f=frame_at(view,i,rows[i])
                pair=int(d.pairs[i])
                ok=bool(view.accepted[i] and view.valid[i].any())
                for j,(m,a,_) in enumerate(machine.step(f,ok,pair in FOCUS[day])):
                    assert d29.base.fmt(a)==expected[m][i]
                    np.testing.assert_array_equal(patch(view,i,x,k,np.array(a["ids"],np.int32))[0],online[j,i])
            for m in modes:
                if case=="resume":
                    assert machine.engines[m].delayed==replay.engines[m].delayed
                checks.append(dict(mode=m,test=case,frames=last-first,exact=True))
    np.savez_compressed(loc/"ownership.npz",methods=modes,online=online,pending=pending,delayed=delayed,
        target=d.target,pair=d.pairs,utc=d.times)
    for name,data in dict(frames=metrics,candidate_raw_vs_s2=candidates,birth_discovery_comparison=birth,
        refinement_witness_evidence=witnesses,track_lifecycle=lifecycle,causality=checks).items():
        pd.DataFrame(data).to_csv(loc/f"{name}.csv",index=False)
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
    print(day,group,"verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",required=True,choices=d29.DAYS)
    parser.add_argument("--group",default="G0",choices=INPUTS)
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--skip-causal",action="store_true")
    parser.add_argument("--modes",nargs="+",choices=(*MODES,"T2-R"),default=MODES)
    args=parser.parse_args()
    run(OUT/args.run_id,args.date,args.group,not args.skip_causal,tuple(args.modes))
