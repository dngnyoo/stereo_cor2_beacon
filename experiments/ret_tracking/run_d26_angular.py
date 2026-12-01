"""Chronological D26 replay from fixed F0 evidence."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d25_causal_gaussian as prior
from experiments.ret_tracking.d26_angular import State, start_state, step, profiles, allocation

OUT=prior.OUT.parent/"ret_d26_online_angular_gaussian"
D25=prior.OUT/"v01"
DAYS=prior.DAYS
MODES=("G1","G2","G3")


def play(data,mode,budget=8,*,start=0,state=None,collect=True):
    n=len(data.times)
    slots=budget
    state=start_state() if state is None else state
    owners=np.zeros(data.states.shape,np.int32)
    model=np.zeros((n,slots,len(data.pa)),float) if collect else None
    ids=np.zeros((n,slots),np.int32) if collect else None
    rows,patches,checks,checkpoints=[],[],[],{}
    wanted=prior.checkpoints_for(data) if collect else []
    for i in range(start,n):
        tick=perf_counter()
        e=prior.d24.base.raw.project(data.evidence[i:i+1],data.valid[i:i+1],2)[0][0]
        pa_seconds=perf_counter()-tick
        np.testing.assert_array_equal(e,data.projection[i])
        r=step(state,mode,i,int(data.times[i]),e,bool(data.accepted[i]),data.pa,budget)
        patch=[]
        if r is None:
            r=dict(i=i,utc=int(data.times[i]),available=False,segment=-1)
        else:
            tic=perf_counter()
            ow,rm,patch=prior.ownership(data,i,r["parameters"],r["ids"],0.,
                                        weights_fn=allocation,nparams=3)
            owners[i]=ow
            r.update(assigned=int((ow>0).sum()),detected=int((data.states[i]==1).sum()),residual=rm,
                     owner_seconds=perf_counter()-tic)
            if collect:
                model[i,:r["k"]]=profiles(r["parameters"],data.pa)
                ids[i,:r["k"]]=r["ids"]
        r.update(pair=int(data.pairs[i]),target=bool(data.target[i]),pa_projection_seconds=pa_seconds)
        tic=perf_counter()
        hold=state.checkpoint()
        packed=prior.fmt(hold)
        r["state_seconds"]=perf_counter()-tic
        r["state_bytes"]=len(packed.encode())
        r["update_seconds"]=perf_counter()-tick
        if collect:
            rows.append(r)
            patches.extend(patch)
            if i in wanted or i==n-1:
                checkpoints[i]=packed
        checks.append(prior.digest(dict(history=r,state=hold,owners=owners[i].tolist(),patches=patch)))
    return rows,owners,model,ids,patches,checks,checkpoints


def audit(data,mode,checks,checkpoints):
    rows=[]
    cut=prior.checkpoints_for(data)
    for k in cut:
        x=play(data.slice(k+1),mode,collect=False)[5]
        assert x==checks[:k+1]
        rows.append(dict(mode=mode,cutoff_pair=data.pairs[k],test="independent_truncation",n=len(x),exact=True))
    k=cut[1]
    short=data.slice(min(len(data.times),k+5))
    e=short.evidence.copy()
    e[k+1:]*=7
    valid=short.valid.copy()
    accepted=short.accepted.copy()
    accepted[-1]=False
    valid[-1]=False
    projection=prior.d24.base.raw.project(e,valid,2)[0]
    times=short.times.copy()
    times[k+1:]+=2*3_600_000_000_000
    m=replace(short,evidence=e,valid=valid,accepted=accepted,projection=projection,times=times)
    x=play(m,mode,collect=False)[5]
    assert x[:k+1]==checks[:k+1]
    assert x[k+1:]!=checks[k+1:len(x)]
    rows.append(dict(mode=mode,cutoff_pair=data.pairs[k],test="mutated_available_future_and_gap",n=k+1,exact=True))
    st=State.resume(json.loads(checkpoints[k]),nparams=3)
    x=play(data,mode,start=k+1,state=st,collect=False)[5]
    assert x==checks[k+1:]
    rows.append(dict(mode=mode,cutoff_pair=data.pairs[k],test="checkpoint_resume",n=len(x),exact=True))
    return rows


def run(root,day,budget):
    tick=perf_counter()
    loc=root/day
    loc.mkdir(parents=True)
    d=prior.load(day)
    np.savez_compressed(loc/"current_profiles.npz",observed=d.projection,utc=d.times,pair=d.pairs,
                        target=d.target,pa=d.pa,available=d.accepted)
    proof=[]
    for m in (MODES if budget==8 else ("G2","G3")):
        target=loc/m
        target.mkdir()
        rows,own,model,ids,patches,checks,checkpoints=play(d,m,budget)
        with (target/"history.jsonl").open("x") as f:
            for row in rows:
                f.write(prior.fmt(row)+"\n")
        np.savez_compressed(target/"online.npz",owners=own,profiles=model,ids=ids,
                            reconstruction=model.sum(1),residual=d.projection-model.sum(1),
                            digests=checks,pair=d.pairs,utc=d.times,target=d.target)
        pd.DataFrame(patches).to_csv(target/"patches.csv.gz",index=False)
        pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in rows]).to_csv(target/"frames.csv",index=False)
        for i,st in checkpoints.items():
            (target/f"checkpoint_{i:03d}.json").write_text(st+"\n")
        if budget==8:
            proof+=audit(d,m,checks,checkpoints)
        print(day,m,"complete",flush=True)
    if proof:
        pd.DataFrame(proof).to_csv(loc/"causality.csv",index=False)
    paths=(prior.d24.D23/day/"S0-P"/"evidence.npz",prior.D22/day/"inputs.npz",
           D25/day/"G2"/"online.npz",D25/day/"G2"/"history.jsonl")
    (loc/"inputs.json").write_text(json.dumps({str(p):prior.d24.base.raw.sha(p) for p in paths},indent=2)+"\n")
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",choices=DAYS,required=True)
    p.add_argument("--run-id",default="v01")
    p.add_argument("--budget",choices=(8,12),default=8,type=int)
    a=p.parse_args()
    root=OUT/a.run_id
    run(root if a.budget==8 else root/"budget12",a.date,a.budget)


if __name__=="__main__":
    main()
