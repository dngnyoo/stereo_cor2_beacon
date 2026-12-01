"""Replay fixed D24 F0 evidence through G1 and G2 without retrospective steps."""
import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import d24_fusion_review as d24
from experiments.ret_tracking.d25_causal_gaussian import State, step, allocation, prediction

ref=d24.ref
OUT=d24.OUT.parent/"ret_d25_causal_gaussian_tracking"
D24=d24.OUT/"v01"
D22=d24.D22
DAYS=d24.base.raw.DAYS


@dataclass
class Inputs:
    evidence: np.ndarray
    valid: np.ndarray
    projection: np.ndarray
    times: np.ndarray
    pairs: np.ndarray
    pa: np.ndarray
    accepted: np.ndarray
    target: np.ndarray
    states: np.ndarray
    cache: list

    def slice(self,n):
        return replace(self,**{k:getattr(self,k)[:n] for k in
                       ("evidence","valid","projection","times","pairs","accepted","target","states","cache")})


def load(day):
    z,_,_,source=ref.read(D22,day)
    a=d24.read(D24,day,"F0",("evidence","publication_valid","pa_time_sum","utc_ns","pair"))
    np.testing.assert_array_equal(a["utc_ns"],source["timestamp_ns"])
    np.testing.assert_array_equal(a["pair"],source["pair"])
    v=a["publication_valid"]
    assert not v[~source["accepted"]].any()
    y=d24.base.raw.project(a["evidence"],v,2)[0]
    np.testing.assert_array_equal(y,a["pa_time_sum"])
    data=ref.d19.d18.Inputs(day)
    cache=ref.d19.patch_cache(data,v,z["radius_px"])
    return Inputs(np.where(v,a["evidence"],0.),v,y,a["utc_ns"],a["pair"],z["pa_deg"],
                  source["accepted"],source["subset"]=="EVALUATION",data.states,cache)


def ownership(data,i,pars,ids,h,*,weights_fn=allocation,nparams=5):
    pars=np.asarray(pars).reshape(-1,nparams)
    active=(pars[:,2]>0)&(np.asarray(ids)>0)
    weights,residual=weights_fn(pars[active],np.array([h]),data.pa,data.projection[i:i+1])
    w,r=weights[:,0],residual[0]
    p=data.evidence[i]
    residual_mass=float((p*r[:,None]).sum())
    row,col,own,status,n,score,win,runner=ref.d19.score(p,w,r,data.cache[i],np.asarray(ids)[active])
    out=np.zeros(data.states.shape[1:],np.int32)
    out[row,col]=own
    assert not np.any((out>0)&(data.states[i]!=1))
    patches=[dict(frame=i,pair=int(data.pairs[i]),patch_id=int(yy*data.states.shape[2]+xx),
                  owner=int(o),status=s,valid_px=int(npix),best=float(b),runner=float(ru),residual=float(rr))
             for yy,xx,o,s,npix,b,ru,rr in zip(row,col,own,status,n,win,runner,score[-1])]
    return out,residual_mass,patches


def fmt(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=True)


def scientific(x):
    if isinstance(x,dict):
        return {k:scientific(v) for k,v in x.items() if "seconds" not in k}
    if isinstance(x,list):
        return [scientific(y) for y in x]
    return x


def digest(x):
    return hashlib.sha256(fmt(scientific(x)).encode()).hexdigest()


def sequence(data,mode,budget=8,start=0,state=None,dest=None,checkpoints=(),collect=True,restored_owner=None):
    state=State() if state is None else state
    n=len(data.times)
    owners=np.zeros(data.states.shape,np.int32)
    records=[]
    patches=[]
    digests=[]
    prev=restored_owner
    checkpoints=set(checkpoints)
    sizes=[]
    for i in range(start,n):
        begin=perf_counter()
        r=step(state,mode,i,int(data.times[i]),data.projection[i],data.accepted[i],data.pa,budget)
        if r is None:
            r=dict(frame=i,utc=int(data.times[i]),available=False,segment=-1)
            patch=[]
        else:
            tic=perf_counter()
            own,res,patch=ownership(data,i,r["parameters"],r["ids"],r["hours"][-1])
            owners[i]=own
            if mode=="G2" and len(r["indices"])>1:
                last=r["indices"][-2]
                changed,_,_=ownership(data,last,r["parameters"],r["ids"],r["hours"][-2])
                # The immediate immutable comparison is derived from the saved checkpoint on resume below.
                baseline=prev if prev is not None else restored_owner
                hit=(baseline>0)|(changed>0)
                r["revised_previous_assigned"]=int((changed>0).sum())
                r["revised_previous_changed"]=int((baseline[hit]!=changed[hit]).sum())
            r.update(available=True,assigned=int((own>0).sum()),detected=int((data.states[i]==1).sum()),
                     residual=res,owner_seconds=perf_counter()-tic)
            prev=own.copy()
        r.update(pair=int(data.pairs[i]),target=bool(data.target[i]))
        st=state.checkpoint()
        st["previous_owner"]=(prev.tolist() if prev is not None else
                             (restored_owner.tolist() if start and restored_owner is not None else None))
        tic=perf_counter()
        packed=fmt(st)
        sizes.append(len(packed.encode()))
        serial=perf_counter()-tic
        if dest is not None and (i in checkpoints or i==n-1):
            (dest/f"checkpoint_{i:03d}.json").write_text(packed+"\n")
        serial+=perf_counter()-tic-serial
        r["state_seconds"]=serial
        r["state_bytes"]=sizes[-1]
        r["update_seconds"]=perf_counter()-begin
        if collect:
            records.append(r)
            patches.extend(patch)
        dg=dict(state=st,frame=r,owner=owners[i].tolist(),patches=patch)
        digests.append(digest(dg))
        if i%15==0 and dest is not None:
            print(mode,i,n,flush=True)
    return records,owners,patches,digests


def resume(path):
    x=json.loads(path.read_text())
    owner=x.pop("previous_owner")
    return State.resume(x), np.asarray(owner,np.int32) if owner is not None else None


def revision(data,history):
    out=np.zeros(data.states.shape,np.int32)
    end={}
    for r in history:
        if r["available"]:
            end[r["segment"]]=r
    for r in end.values():
        for i,h in zip(r["indices"],r["hours"]):
            out[i],_,_=ownership(data,i,r["parameters"],r["ids"],h)
    return out


def checkpoints_for(data):
    ids=np.flatnonzero(data.target&data.accepted&np.isfinite(data.projection).any(1))
    return sorted(set(map(int,ids[[0,len(ids)//3,(2*len(ids))//3]])))


def audit(data,mode,full,dest,cutoffs):
    rows=[]
    for cutoff in cutoffs:
        _,_,_,prefix=sequence(data.slice(cutoff+1),mode,collect=False)
        assert prefix==full[:cutoff+1]
        rows.append(dict(mode=mode,cutoff=cutoff,pair=int(data.pairs[cutoff]),test="independent_truncation",
                         compared=len(prefix),scientific_state_identical=True))
    k=cutoffs[1]
    limited=data.slice(min(k+4,len(data.times)))
    altered=replace(limited,projection=limited.projection.copy(),times=limited.times.copy(),
                    accepted=limited.accepted.copy(),evidence=limited.evidence.copy())
    altered.projection[k+1:]=np.where(np.isfinite(altered.projection[k+1:]),
                                      9+10*altered.projection[k+1:],np.nan)
    altered.times[k+1:]+=2*3_600_000_000_000
    altered.accepted[k+1:]=False
    altered.evidence[k+1:]*=10
    _,_,_,changed=sequence(altered,mode,collect=False)
    assert changed[:k+1]==full[:k+1]
    assert changed[k+1:]!=full[k+1:len(changed)]
    rows.append(dict(mode=mode,cutoff=k,pair=int(data.pairs[k]),test="future_value_qc_and_timing_mutation",
                     compared=k+1,scientific_state_identical=True))
    state,old=resume(dest/f"checkpoint_{k:03d}.json")
    _,_,_,restored=sequence(data,mode,start=k+1,state=state,collect=False,restored_owner=old)
    assert restored==full[k+1:]
    rows.append(dict(mode=mode,cutoff=k,pair=int(data.pairs[k]),test="checkpoint_resume",
                     compared=len(restored),scientific_state_identical=True))
    return rows


def run(root,day,budget,only=None):
    tick=perf_counter()
    dest=root/day
    dest.mkdir(parents=True,exist_ok=only is not None)
    data=load(day)
    points=checkpoints_for(data)
    proof=[]
    modes=(only,) if only is not None else (("G1","G2") if budget==8 else ("G2",))
    for mode in modes:
        loc=dest/mode
        loc.mkdir()
        history,ownership_online,patches,hashes=sequence(data,mode,budget,dest=loc,checkpoints=points)
        with (loc/"history.jsonl").open("x") as stream:
            for r in history:
                stream.write(fmt(r)+"\n")
        np.savez_compressed(loc/"online.npz",owners=ownership_online,pair=data.pairs,utc=data.times,
                            target_day=data.target,digests=hashes)
        pd.DataFrame(patches).to_csv(loc/"patches.csv.gz",index=False)
        metrics=pd.DataFrame([{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in history])
        metrics.to_csv(loc/"frames.csv",index=False)
        if mode=="G2":
            revised=revision(data,history)
            np.savez_compressed(loc/"final_revised.npz",owners=revised,pair=data.pairs,utc=data.times,target_day=data.target)
        if budget==8:
            at=perf_counter()
            proof.extend(audit(data,mode,hashes,loc,points))
            print(day,mode,"causality exact",round(perf_counter()-at,2),flush=True)
    meta=dest if only is None else dest/only
    if proof:
        pd.DataFrame(proof).to_csv(meta/"causality.csv",index=False)
    (meta/"runtime.json").write_text(fmt(dict(seconds=perf_counter()-tick,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run-id",default="v01")
    a.add_argument("--date",choices=DAYS,required=True)
    a.add_argument("--budget",type=int,choices=(8,12),default=8)
    a.add_argument("--only",choices=("G1","G2"))
    o=a.parse_args()
    root=OUT/o.run_id
    run(root if o.budget==8 else root/"budget12",o.date,o.budget,o.only)


if __name__=="__main__":
    main()
