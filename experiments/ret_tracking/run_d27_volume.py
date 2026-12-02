"""Run T1–T3 with fixed D26 G1 observations and D25 P04 sampling."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d25_causal_gaussian as base
from experiments.ret_tracking import run_d26_angular as d26
from experiments.ret_tracking.d27_volume import Frame,Tracker,METHODS,PRIMARY,guided

OUT=d26.OUT.parent/"ret_d27_gaussian_volume_tracking"
D26=d26.OUT/"v01"
DAYS=base.DAYS
raw=base.d24.base.raw
V=base.d24.base.VELOCITY


def inputs(day):
    data=base.load(day)
    with np.load(D26/day/"current_profiles.npz") as f:
        np.testing.assert_array_equal(f["pair"],data.pairs)
        np.testing.assert_array_equal(f["utc"],data.times)
        np.testing.assert_array_equal(f["observed"],data.projection)
    with np.load(base.D22/day/"inputs.npz") as f:
        radius=f["radius_px"]
        rsun=float(f["rsun"])
    hist=[]
    with (D26/day/"G1"/"history.jsonl").open() as f:
        for r in map(json.loads,f):
            hist.append(np.asarray(r.get("parameters",[]),float).reshape(-1,3)[
                np.asarray(r.get("parameters",[]),float).reshape(-1,3)[:,2]>0])
    with np.load(D26/day/"G1"/"online.npz") as f:
        np.testing.assert_array_equal(f["utc"],data.times)
        for i,p in enumerate(hist):
            from experiments.ret_tracking.d26_angular import profiles
            np.testing.assert_array_equal(profiles(p,data.pa).sum(0),f["reconstruction"][i])
    return data,hist,radius,rsun


def patch_output(data,i,weights,residual,ids):
    tids=np.unique(ids[ids>0])
    combined=np.array([weights[ids==x].sum(0) for x in tids],float).reshape(-1,len(data.pa))
    r=residual+weights[ids==0].sum(0)
    np.testing.assert_allclose(r+combined.sum(0),1.,atol=1e-12,rtol=0)
    row,col,owner,status,n,scores,best,runner=base.ref.d19.score(data.evidence[i],combined,r,data.cache[i],tids)
    out=np.zeros(data.states.shape[1:],np.int32)
    out[row,col]=owner
    assert not np.any((out>0)&(data.states[i]!=1))
    patches=[dict(frame=i,pair=int(data.pairs[i]),patch_id=int(a*64+b),owner=int(x),status=s,
                  valid_px=int(c),best=float(h),runner=float(g),residual=float(z))
             for a,b,x,s,c,h,g,z in zip(row,col,owner,status,n,best,runner,scores[-1])]
    return out,patches,float((r[:,None]*data.evidence[i]).sum())


def checkpoint(path,tracker):
    meta=dict(last=tracker.last,cut=tracker.cut,counters=tracker.counters,
              nodes=[dict(idx=f.idx,utc=f.utc,ids={m:v.tolist() for m,v in f.ids.items()}) for f in tracker.history])
    arrays={f"{key}{j}":getattr(f,key) for j,f in enumerate(tracker.history) for key in ("params","q","valid")}
    np.savez_compressed(path,meta=base.fmt(meta),**arrays)


def restore(path):
    with np.load(path) as x:
        m=json.loads(x["meta"].item())
        frames=[Frame(f["idx"],f["utc"],x[f"params{j}"],x[f"q{j}"],x[f"valid{j}"],
                      {k:np.asarray(v,np.int32) for k,v in f["ids"].items()})
                for j,f in enumerate(m["nodes"])]
    return Tracker(m["cut"],frames,m["counters"],m["last"])


def play(data,hist,radius,rsun,*,start=0,tracker=None,dest=None,cutoff=-1):
    tr=Tracker() if tracker is None else tracker
    owners={m:np.zeros(data.states.shape,np.int32) for m in METHODS}
    weights_saved=np.zeros((len(data.times),8,len(data.pa)),float) if dest else None
    residual_saved=np.ones((len(data.times),len(data.pa)),float) if dest else None
    tags={m:np.zeros((len(data.times),8),np.int32) for m in METHODS} if dest else None
    rows,patches,digests=[],[],[]
    from contextlib import ExitStack
    with ExitStack() as stack:
        if dest:
            graph=stack.enter_context(gzip.open(dest/"candidate_edges.jsonl.gz","wt"))
            nodes=stack.enter_context(gzip.open(dest/"decisions.jsonl.gz","wt"))
        for i in range(start,len(data.times)):
            tick=perf_counter()
            p=hist[i]
            q,res,w,r=guided(p,data.pa,data.projection[i],data.evidence[i],data.valid[i])
            f=Frame(i,int(data.times[i]),p,q,data.valid[i])
            available=bool(data.accepted[i] and np.isfinite(data.projection[i]).any())
            edges,decisions,ended,assoc=tr.update(f,available,data.pa,radius,V,rsun)
            observed=dict(frame=i,pair=int(data.pairs[i]),utc=f.utc,available=available,
                          target=bool(data.target[i]),objects=len(p),ends=ended)
            if dest:
                if len(p):
                    weights_saved[i,:len(p)]=w
                residual_saved[i]=r
                for d in edges:
                    graph.write(base.fmt(d)+"\n")
            details=[]
            for m in METHODS:
                ids=f.ids[m]
                if dest:
                    tags[m][i,:len(ids)]=ids
                ow,ps,mass=patch_output(data,i,w,r,ids)
                owners[m][i]=ow
                observed.update({f"{m}_assigned":int((ow>0).sum()),f"{m}_residual_mass":mass,
                                 f"{m}_n_tracks":len(set(ids)-{0}),
                                 f"{m}_ambiguous":int((ids==0).sum())})
                details.extend(dict(mode=m,**x) for x in ps)
            for record in decisions:
                j=record["component"]
                record.update(pair=int(data.pairs[i]),amplitude=float(p[j,2]),
                              angular_mass=float(w[j]@np.nan_to_num(data.projection[i])),
                              spatial_mass=float(q[j].sum()),pa=float(p[j,0]),width=float(p[j,1]))
                if dest:
                    nodes.write(base.fmt(record)+"\n")
            if dest:
                rows.append(dict(observed,runtime_seconds=perf_counter()-tick,association_seconds=assoc))
                patches.extend(details)
                if i==cutoff:
                    checkpoint(dest/"checkpoint.npz",tr)
                if i%30==0:
                    print(i,len(data.times),"frames",flush=True)
            # Include every geometric candidate, IDs, ownership, and the causal window's node IDs.
            digests.append(base.digest(dict(frame=observed,edges=edges,decisions=decisions,
                window=[(h.idx,h.utc,{m:x.tolist() for m,x in h.ids.items()}) for h in tr.history],
                counters=tr.counters.copy(),patches=details,owners={m:owners[m][i].tolist() for m in METHODS})))
    if dest:
        pd.DataFrame(rows).to_csv(dest/"frames.csv",index=False)
        pd.DataFrame(patches).to_csv(dest/"patches.csv.gz",index=False)
        np.savez_compressed(dest/"volume_factorization.npz",weights=weights_saved,residual=residual_saved,
                            pa=data.pa,radius_px=radius,utc=data.times,pair=data.pairs,
                            observed=data.projection,target=data.target,component_count=np.array([len(p) for p in hist]),
                            **{m+"_ids":v for m,v in tags.items()})
        np.savez_compressed(dest/"online.npz",utc=data.times,pair=data.pairs,digest=digests,**owners)
    return digests


def run(root,day):
    tick=perf_counter()
    loc=root/day
    loc.mkdir(parents=True)
    d,hist,radius,rsun=inputs(day)
    targets=np.flatnonzero(d.target&d.accepted)
    cut=int(targets[len(targets)//3])
    full=play(d,hist,radius,rsun,dest=loc,cutoff=cut)
    prefix=play(d.slice(cut+1),hist[:cut+1],radius,rsun)
    assert prefix==full[:cut+1]
    st=restore(loc/"checkpoint.npz")
    reproduced=play(d,hist,radius,rsun,start=cut+1,tracker=st)
    assert reproduced==full[cut+1:]
    n=min(len(d.times),cut+4)
    a=d.slice(n)
    m=a.evidence.copy()
    m[cut+1:]*=3
    t=a.times.copy()
    t[cut+1:]+=2*3_600_000_000_000
    changed=replace(a,evidence=m,projection=raw.project(m,a.valid,2)[0],times=t)
    changed_h=hist[:n]
    changed_h=[x.copy() for x in changed_h]
    for z in changed_h[cut+1:]:
        z[:,2]*=3
    after=play(changed,changed_h,radius,rsun)
    assert after[:cut+1]==full[:cut+1] and after[cut+1:]!=full[cut+1:n]
    pd.DataFrame(dict(test=["truncate","checkpoint_resume","future_evidence_and_UTC_mutation"],
                      cutoff_pair=d.pairs[cut],frames=[len(prefix),len(reproduced),cut+1],
                      exact=True)).to_csv(loc/"causality.csv",index=False)
    paths=(base.d24.D23/day/"S0-P"/"evidence.npz",base.D22/day/"inputs.npz",
          D26/day/"G1"/"history.jsonl",D26/day/"G1"/"online.npz",D26/day/"G2"/"online.npz")
    (loc/"inputs.json").write_text(json.dumps({str(p):raw.sha(p) for p in paths},indent=2)+"\n")
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cutoff=int(d.pairs[cut])),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=DAYS)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
