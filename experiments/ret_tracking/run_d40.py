"""Patch-independent replay using verified signed RD fields and frozen Gaussian fits."""
import argparse
import gzip
import json
import pickle
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d30_ridge import RESET,WINDOW
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d33_inputs import FOCUS,d29,records
from experiments.ret_tracking.d33_model import frames_witness,distance
from experiments.ret_tracking.d34_compete import Competition
from experiments.ret_tracking.d38_relative import native_corridors,relative
from experiments.ret_tracking.d39_accumulate import events
from experiments.ret_tracking.run_d39 import Inputs as ReferenceInputs,OUT as D39_OUT,D38,ARCHIVE
from experiments.ret_tracking.d40_bridge import BridgeContext,BridgeCompetition,MODES

OUT=D39_OUT.parent/"ret_d40_negative_bridge_tracking"
D39=D39_OUT/"v01"


class Inputs(ReferenceInputs):
    def __init__(self,day,group="G0"):
        super().__init__(day)
        self.group=group
        if group=="G2":
            self.fits=[r["model"] for r in records(ARCHIVE/day/"fitting/models.jsonl.gz") if r["mode"]=="E7"]
            self.parts=[(d29.model(fit["parameters"],fit["background"],self.projection[i],self.pa),
                         np.asarray(fit["keep"],bool)) for i,fit in enumerate(self.fits)]
        self.weights=[x["w"][k] for x,k in self.parts]

    def context(self):
        return BridgeContext(self.signed,self.weights,self.meta,self.rad,d29.prior.V,self.rsun)


class Replay:
    def __init__(self,d,modes=MODES):
        self.coord=d.pa,d.rad,d29.prior.V,d.rsun
        self.context=d.context()
        self.engines={m:Competition(*self.coord,"P4",k=1.,method="C2") if m=="B0" else
            BridgeCompetition(*self.coord,"P4",k=1.,method=m,context=self.context)
            for m in modes}
        self.history=[]
        self.previous=None

    def step(self,f,available,detail=False):
        if not available or self.previous is not None and f.utc-self.previous>RESET:
            self.history.clear()
        self.previous=f.utc
        self.history=[p for p in self.history if f.utc-p.utc<=WINDOW]
        if available:
            self.history.append(f)
        hypotheses=discovery(self.history,*self.coord,width=2,score="S2") if available else ([],None,None)
        current=frames_witness(f,self.coord[0]) if available else []
        for m,engine in self.engines.items():
            start=perf_counter()
            ids,o,h,tr,st,ex,tm=engine.update(f,available,hypotheses,current,detail)
            yield m,dict(ids=ids.tolist(),objects=o,hypotheses=h,trials=tr,states=st,expired=ex),perf_counter()-start


def run(root,day,group,causal):
    loc=root/day/group
    loc.mkdir(parents=True)
    d=Inputs(day,group)
    duration=perf_counter()
    engine=Replay(d)
    reference=[a for a in records(D38/day/group/"decisions.jsonl.gz") if a["mode"]=="M0"]
    source=D39/day/"signed_rd_and_candidates.npz"
    diagnostics=[]; compare=[]; life=[]; metrics=[]; members=[]; verification=[]
    profiles={}; direct={}; tracked={m:[] for m in MODES}; changed={}
    mode_target={"G0":MODES,"G2":MODES}
    cut=38 if day=="20101212" else 118
    with np.load(source) as frozen,gzip.open(loc/"decisions.jsonl.gz","wt") as out:
        for i,prior in enumerate(reference):
            f=d.frame(i)
            pair=int(d.pair[i])
            ok=bool(d.available[i] and d.ret_valid[i].any())
            detail=pair in FOCUS[day]
            if group=="G0":
                np.testing.assert_array_equal(f.q,frozen[f"p{pair}_q"])
                np.testing.assert_array_equal(d.weights[i],frozen[f"p{pair}_w"])
            current={}
            for m,a,seconds in engine.step(f,ok,detail):
                current[m]=a
                tracked[m].append(a)
                out.write(d29.base.fmt(dict(mode=m,frame=i,pair=pair,**a))+"\n")
                metrics.append(dict(mode=m,frame=i,pair=pair,target=bool(d.target[i]),valid=ok,
                    birth=sum(o["state"]=="confirm" for o in a["objects"]),
                    continuation=sum(o["state"]=="continue" for o in a["objects"]),
                    expired=len(a["expired"]),fallback=sum(bool(r.get("bridge_association")) for r in a["trials"]),
                    bridge_rankings=sum(r.get("bridge_ranking",False) and r["accepted"] is not None for r in a["trials"]),
                    seconds=seconds))
                for o in a["objects"]:
                    life.append(dict(mode=m,frame=i,pair=pair,utc=d.utc[i],track=o["track"],
                        slot=o["component"],state=o["state"],support=o["support"],
                        velocity=(o.get("fit") or {}).get("velocity")))
            a=current["B0"]
            assert d29.base.fmt(a)==d29.base.fmt({k:v for k,v in prior.items() if k not in ("mode","frame","pair")})
            context=engine.context
            old_state={s["track"]:s for s in a["states"]}
            current_native=[native_corridors(w) for w in frames_witness(f,d.pa)] if a["trials"] else []
            for t in a["trials"]:
                state=old_state[t["track"]]
                slot=t["component"]
                old=tuple(state["anchor"])
                v=context.evaluate(i,old,slot,t["old"]["velocity"])
                angle=int(np.argmin(distance(d.pa,t["old"]["pa"])))
                rel=relative(t["absolute"],current_native[slot][angle],d.rad,t["predicted_px"])
                diagnostics.append(dict(pair=pair,frame=i,track=t["track"],slot=slot,prev_pair=int(d.pair[old[0]]),
                    previous_slot=old[1],model_radius=t["predicted_px"],cpa=f.params[slot,0],sigma=f.params[slot,1],
                    q_mass=t["mass"],s2=t["s2"],coverage=t["angular_fraction"],raw=t["absolute"],
                    relative=rel["relative"],baseline=t["reason"],**v))
                if v["status"] in ("available","zero_bridge_or_candidate"):
                    key=f"p{pair}_old{old[1]}_g{slot}"
                    if key not in profiles:
                        profiles[key]=context.profiles[old[1],slot]
                    if 30<=pair<=50 and day=="20101212":
                        bkey=f"p{pair}_old{old[1]}"
                        c0,c1,_,_=context.maps[old[1]]
                        direct[bkey+"_c0"]=c0
                        direct[bkey+"_c1"]=c1
                        direct[f"p{pair}_g{slot}_positive"]=np.maximum(d.signed[i],0)*d.weights[i][slot,:,None]
            for m,b in current.items():
                if m=="B0":
                    continue
                for t in b["trials"]:
                    if t.get("bridge"):
                        compare.append(dict(mode=m,pair=pair,frame=i,track=t["track"],slot=t["component"],
                            reason=t["reason"],bridge_reason=t.get("bridge_decision"),
                            fallback=bool(t.get("bridge_association")),eligible=t["eligible"],
                            s2=t["s2"],raw=t["absolute"],**t["bridge"]))
                if a["ids"]!=b["ids"]:
                    for slot,(previous,now) in enumerate(zip(a["ids"],b["ids"])):
                        if previous!=now and now:
                            key=f"p{pair}_g{slot}"
                            if key not in changed:
                                native,cart,_=d.maps(i,slot)
                                changed[key+"_polar"]=native
                                changed[key+"_cart"]=cart
            if i==cut and causal:
                checkpoint=pickle.dumps(engine)
            if (i+1)%20==0:
                print(day,group,pair,flush=True)
    for m in MODES:
        for row in events(tracked[m]):
            members.append(dict(mode=m,pair=d.pair[row["frame"]],utc=d.utc[row["frame"]],**row))
    if causal:
        for test in ("prefix","future_mutation","resume"):
            replay=pickle.loads(checkpoint) if test=="resume" else Replay(d)
            start,end=(cut+1,len(reference)) if test=="resume" else (0,cut+1)
            if test=="future_mutation":
                mutated=d.signed.copy()
                mutated[end:]*=-20
                replay.context.signed=mutated
            for i in range(start,end):
                f=d.frame(i)
                for m,a,_ in replay.step(f,bool(d.available[i] and d.ret_valid[i].any()),int(d.pair[i]) in FOCUS[day]):
                    assert d29.base.fmt(a)==d29.base.fmt(tracked[m][i])
            if test=="resume":
                assert all(replay.engines[m].delayed==engine.engines[m].delayed for m in MODES)
            verification.extend(dict(mode=m,test=test,exact=True,frames=end-start) for m in MODES)
    for name,table in dict(bridge_candidate_evaluation=diagnostics,bridge_fallback_decisions=compare,
        frames=metrics,track_lifecycle=life,track_membership=members,causality=verification).items():
        pd.DataFrame(table).to_csv(loc/f"{name}.csv",index=False)
    np.savez_compressed(loc/"displacement_profiles.npz",velocity=engine.context.velocity,
        columns=["overlap","translated_valid_bridge_mass","matched_domain_candidate_mass"],**profiles)
    np.savez_compressed(loc/"direct_bridge_arrays.npz",pa=d.pa,radius=d.rad,unit="DN/s",**direct)
    np.savez_compressed(loc/"changed_association_maps.npz",pa=d.pa,radius=d.rad,**changed)
    d.meta.to_csv(loc/"shared_rd_observations.csv",index=False)
    sources=[source,D38/day/group/"decisions.jsonl.gz",D39/day/"shared_rd_observations.csv",
             ARCHIVE/day/"fitting/models.jsonl.gz"]
    (loc/"inputs.json").write_text(json.dumps({str(x):d29.raw.sha(x) for x in sources},indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-duration,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,parity=True,observations=len(reference))))
    print(day,group,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    p.add_argument("--group",default="G0",choices=("G0","G2"))
    a=p.parse_args()
    run(OUT/a.run_id,a.date,a.group,a.group=="G0")
