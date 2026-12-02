"""Frozen-snapshot replay across D31 configurations."""
import argparse
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d30_ridge import RidgeTracker
from experiments.ret_tracking.run_d30_ridge import OUT as D30ROOT, SOURCE, INPUTS, d29, frame_at, patch, records,write
from experiments.ret_tracking.d31_global import GlobalTracker
from experiments.ret_tracking.d31_group import Expanded,audit

OUT=D30ROOT.parent/"ret_d31_global_3d_ridge_tracking"
D30=D30ROOT/"v02"
METHODS=("M0","M1","M2","M3","M4","M4-n2","M4-n4")
FOCUS={"20101212":(34,35,36,37,38,39,40,41,42,43,44,47,48,49),
       "20240503":tuple(range(106,119)),"20240510":tuple(range(110,117))}
NATIVE={"20101212":36,"20240503":112,"20240510":113}


def machines(pa,rad,speed,rsun):
    coords=pa,rad,speed,rsun
    return dict(M0=RidgeTracker(*coords),M1=Expanded(*coords),M2=Expanded(*coords,width=2,score="S2"),
                M3=GlobalTracker(*coords),M4=GlobalTracker(*coords,score="S2",width=2),
                **{"M4-n2":GlobalTracker(*coords,score="S2",width=2,confirmation=2),
                   "M4-n4":GlobalTracker(*coords,score="S2",width=2,confirmation=4)})


def step(name,tr,f,available,save=False,discovered=None):
    result=tr.update(f,available,save=save,discovered=discovered) if isinstance(tr,GlobalTracker) else tr.update(f,available)
    if name=="M0":
        ids,rows,expired,hyp=result
    elif isinstance(tr,Expanded):
        ids,rows,hyp,expired=result
    else:
        return result
    return ids,rows,hyp,None,None,expired


def pending_patch(data,i,x,keep,rows,scientific):
    ids=np.zeros(int(keep.sum()),np.int32)
    for row in rows:
        if row["state"]=="pending":
            ids[row["component"]]=row["group"]
    diagnostic=patch(data,i,x,keep,ids)[0]
    diagnostic[scientific>0]=0
    return diagnostic


def run(root,day,label, only=None):
    start=perf_counter()
    data,_,radius,rsun,_,source,_,_=d29.prior.load(day)
    mode=INPUTS[label]
    rows=[r for r in records(SOURCE/day/"models.jsonl.gz") if r["method"]==mode]
    dest=root/day/label
    dest.mkdir(parents=True)
    tr=machines(data.pa,radius,d29.prior.V,rsun)
    if only:
        tr={m:tr[m] for m in only}
    modes=list(tr)
    indexes={m:k for k,m in enumerate(modes)}
    dimensions=(len(tr),*data.states.shape)
    online=np.zeros(dimensions,np.int32)
    history=np.zeros_like(online)
    diagnostic=np.zeros_like(online)
    scan_maps=np.zeros((len(rows),4,len(data.pa),len(radius)),np.float32)
    archived=records(D30/day/f"{label}_decisions.jsonl.gz")
    with np.load(D30/day/f"{label}_ownership.npz") as a:
        k=list(a["methods"]).index("T4")
        original_online,original_delayed=a["online"][k],a["delayed"][k]
    metrics=[]; audits=[]; results=[]; runtime=[]
    checkpoint=None
    with gzip.open(dest/"decisions.jsonl.gz","wt") as file:
        for i,row in enumerate(rows):
            t=perf_counter()
            x,keep,_,f=frame_at(data,i,row)
            input_s=perf_counter()-t
            avail=bool(data.accepted[i] and np.isfinite(data.projection[i]).any())
            pair=int(data.pairs[i])
            frame_rows={}
            reuse={}
            if label=="G1" and "M0" in tr and pair in FOCUS[day] and avail:
                audits.extend(dict(pair=pair,**a) for a in audit(tr["M0"],f))
            for m in modes:
                t=perf_counter()
                focus=label=="G1" and pair==NATIVE[day] and m in ("M3","M4")
                ids,obj,hyp,maps,volume,expired=step(m,tr[m],f,avail,focus,reuse.get("M4") if m in ("M4-n2","M4-n4") else None)
                if m=="M4" and avail:
                    reuse[m]=tr[m].discovered
                association_s=perf_counter()-t
                if m=="M0":
                    assert ids.tolist()==archived[i]["ids"]["T4"]
                    assert json.loads(d29.base.fmt(obj))==archived[i]["ridge"]["T4"]["objects"]
                if maps is not None:
                    if m=="M4":
                        scan_maps[i]=maps
                    if focus:
                        np.savez_compressed(dest/f"Pair{pair:03d}_{m}_grid.npz",volume=volume,maps=maps,
                                            pa=data.pa,radius=radius,velocity=d29.prior.V)
                t=perf_counter()
                own,_,residual=patch(data,i,x,keep,ids)
                science_s=perf_counter()-t
                t=perf_counter()
                pending=pending_patch(data,i,x,keep,obj,own)
                pending_s=perf_counter()-t
                j=indexes[m]
                if m=="M0":
                    np.testing.assert_array_equal(own,original_online[i])
                online[j,i]=own
                diagnostic[j,i]=pending
                frame_rows[m]=dict(ids=ids.tolist(),objects=obj,hypotheses=hyp,expired=expired)
                states=[o["state"] for o in obj]
                metrics.append(dict(frame=i,pair=pair,utc=f.utc,target=bool(data.target[i]),available=avail,method=m,
                                    candidates=len(ids),pending=states.count("pending"),ambiguous=states.count("ambiguous"),
                                    confirmed=np.count_nonzero(ids),birth=states.count("confirm"),
                                    continuation=states.count("continue"),assigned=np.count_nonzero(own),
                                    pending_p04=np.count_nonzero(pending),alternatives=sum(h.get("alternatives",0) for h in hyp),
                                    residual=residual))
                runtime.append(dict(frame=i,pair=pair,method=m,input_s=input_s,association_s=association_s,
                                    scientific_p04_s=science_s,pending_p04_s=pending_s))
            line=dict(frame=i,pair=pair,utc=f.utc,available=avail,methods=frame_rows)
            file.write(d29.base.fmt(line)+"\n")
            results.append(frame_rows)
            if i==15:
                checkpoint=pickle.dumps(tr)
                (dest/"checkpoint.pkl").write_bytes(checkpoint)
    for i,row in enumerate(rows):
        x,keep,_,f=frame_at(data,i,row)
        for m in modes:
            ids=np.array([tr[m].delayed.get((i,j),0) for j in range(len(f.params))],np.int32)
            j=indexes[m]
            history[j,i]=patch(data,i,x,keep,ids)[0]
            metrics[i*len(modes)+j]["delayed_p04"]=int(np.count_nonzero(history[j,i]))
            if m=="M0":
                np.testing.assert_array_equal(history[j,i],original_delayed[i])
    verified=[]
    for m in modes:
        if m not in ("M0","M4"):
            continue
        for kind in ("prefix","future_mutation","resume"):
            state=pickle.loads(checkpoint)[m] if kind=="resume" else machines(data.pa,radius,d29.prior.V,rsun)[m]
            a,b=(16,len(rows)) if kind=="resume" else (0,16)
            replay=data if kind=="resume" else data.slice(b)
            if kind=="future_mutation":
                from dataclasses import replace
                e,y,t=data.evidence.copy(),data.projection.copy(),data.times.copy()
                e[b:]*=7
                y[b:]*=7
                t[b:]+=3600*10**9
                replay=replace(data,evidence=e,projection=y,times=t)
            for i in range(a,b):
                x,keep,_,f=frame_at(replay,i,rows[i])
                avail=bool(replay.accepted[i] and np.isfinite(replay.projection[i]).any())
                ids,obj,hyp,_,_,exp=step(m,state,f,avail)
                np.testing.assert_array_equal(online[indexes[m],i],patch(replay,i,x,keep,ids)[0])
                assert d29.base.fmt(dict(ids=ids.tolist(),objects=obj,hypotheses=hyp,expired=exp))==d29.base.fmt(results[i][m])
            if kind=="resume":
                assert state.delayed==tr[m].delayed
            verified.append(dict(method=m,check=kind,examined=b-a,exact=True))
    np.savez_compressed(dest/"ownership.npz",methods=modes,pairs=data.pairs,utc=data.times,target=data.target,
        online_confirmed_ownership=online,delayed_event_history_ownership=history,pending_diagnostic_ownership=diagnostic)
    if "M4" in tr:
        np.savez_compressed(dest/"search_maps.npz",maps=scan_maps,pa=data.pa,radius=radius,velocity=d29.prior.V)
    write(dest/"frames.csv",metrics)
    write(dest/"runtime_frames.csv",runtime)
    write(dest/"causality.csv",verified)
    if audits:
        with gzip.open(dest/"d30_rejection_audit.jsonl.gz","wt") as f:
            for row in audits:
                f.write(d29.base.fmt(row)+"\n")
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
    (dest/"inputs.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in (
        source,SOURCE/day/"models.jsonl.gz",D30/day/f"{label}_decisions.jsonl.gz",
        D30/day/f"{label}_ownership.npz")},indent=2))
    print(day,label,"complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=d29.DAYS)
    p.add_argument("--input",required=True,choices=INPUTS)
    p.add_argument("--run-id",default="v01")
    p.add_argument("--methods",nargs="+",choices=METHODS)
    a=p.parse_args()
    run(OUT/a.run_id,a.date,a.input,a.methods)


if __name__=="__main__":
    main()
