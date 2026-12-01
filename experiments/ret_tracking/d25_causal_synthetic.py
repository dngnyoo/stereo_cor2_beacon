"""Focused, labeled synthetic PA-time streams for causal tracking evaluation."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d25_causal_gaussian import HOUR, prediction
from experiments.ret_tracking.run_d25_causal_gaussian import Inputs, sequence, revision, fmt

PA=np.arange(0.,360.,5.)
DEFAULT=((90.,12.,12.,3.4,1.30),)


def scenarios():
    irregular=np.r_[0,np.cumsum([.5,.47,.6,.48,.55,.4,.57,.42,.57,.51,.5,.55,.48,.5,.54])]
    setup={
        "gradual_M1":(DEFAULT,(0,),None),
        "amplitude_rise":(DEFAULT,(2,),"rise"),
        "PA_broadening":(DEFAULT,(2,),"broad"),
        "PA_center_drift":(DEFAULT,(2,),"drift"),
        "internal_peaks":(DEFAULT,(2,),"double"),
        "independent_different_times":(DEFAULT+((205.,13.,9.,5.5,.9),),(0,7),None),
        "adjacent_independent":(DEFAULT+((125.,10.,9.,4.8,.85),),(0,6),None),
        "partially_overlapping":(DEFAULT+((111.,12.,9.,4.9,1.),),(0,6),None),
        "sequential_same_PA":(((90.,12.,12.,2.,.7),(90.,12.,11.,5.9,.7)),(0,8),None),
        "strong_then_weak":(DEFAULT+((204.,8.,1.1,6.4,.65),),(0,9),None),
        "weak_during_strong":(DEFAULT+((205.,9.,1.,3.6,.7),),(0,5),None),
        "empty_then_event":(DEFAULT,(5,),"cut"),
        "temporary_missing":(DEFAULT,(0,),"missing"),
        "irregular":(DEFAULT,(0,),"irregular"),
        "cadence_reset":(DEFAULT,(0,),"gap"),
        "transient_and_background":((),(),"noise"),
    }
    for name,(parameters,onsets,shape) in setup.items():
        utc=irregular.copy() if shape=="irregular" else np.arange(16)/2
        if shape=="gap":
            utc[8:]+=2.
        p=np.array(parameters,float).reshape(-1,5)
        maps=prediction(p,utc,PA)
        centers=np.broadcast_to(p[:,0,None],(len(p),len(utc))).copy()
        if shape in ("broad","drift","double"):
            for j,t in enumerate(utc):
                row=p.copy()
                if shape=="broad":
                    row[:,1]*=.55+t/4
                if shape=="drift":
                    row[:,0]+=3.5*t
                centers[:,j]=row[:,0]
                maps[:,j]=prediction(row,utc[j:j+1],PA)[:,0]
                if shape=="double":
                    row[:,0]+=29.
                    row[:,2]*=.65
                    maps[:,j]+=prediction(row,utc[j:j+1],PA)[:,0]
        if shape=="rise":
            maps *= ((utc/max(utc))**2)[None,:,None]
        if shape=="cut":
            maps[:,:onsets[0]]=0
        observed=maps.sum(0)
        rng=np.random.default_rng(25)
        if shape=="noise":
            observed=rng.uniform(0,.075,(len(utc),len(PA)))
            observed[6,32]+=3
        accepted=np.ones(len(utc),bool)
        if shape=="missing":
            accepted[6:8]=False
        observed[~accepted]=np.nan
        valid=np.isfinite(observed[...,None])
        patch=np.ones((len(utc),1,len(PA)),np.int8)
        patch[~accepted]=0
        # One synthetic detected cell per PA bin with one reusable polar sample.
        cache=[]
        for n,ok in enumerate(accepted):
            cols=np.arange(len(PA)) if ok else np.empty(0,int)
            count=len(cols)
            cache.append((np.zeros(count,int),cols,np.ones((count,1),bool),cols[None,:,None],
                          np.zeros((1,count,1),int),np.ones((1,count,1))))
        data=Inputs(np.nan_to_num(observed[...,None]),valid,observed,
                    np.rint(utc*HOUR).astype(np.int64),np.arange(len(utc))+1,PA,accepted,
                    np.ones(len(utc),bool),patch,cache)
        region=np.zeros(maps.shape,bool)
        for e, onset in enumerate(onsets):
            distance=abs((PA[None,:]-centers[e,:,None]+180)%360-180)
            region[e]=distance <= 2*p[e,1]
            region[e,:onset]=False
            region[e,~accepted]=False
        if name=="sequential_same_PA":
            region[0,onsets[1]:]=False
        yield name,data,region,onsets


def diagnostics(rows,owners,truth,onsets,utc,name,mode):
    events=[]
    for e,roi in enumerate(truth):
        hist=[]
        overlap=[]
        for i in range(len(owners)):
            ids,counts=np.unique(owners[i,0][roi[i] & (owners[i,0]>0)],return_counts=True)
            hist.append(int(ids[np.argmax(counts)]) if len(ids) else 0)
            overlap.append(len(ids))
        first=next((i for i,x in enumerate(hist) if x>0),None)
        used=[x for x in hist if x>0]
        events.append(dict(case=name,mode=mode,event=e+1,onset=onsets[e],first_assigned=first,
                           latency_hours=(utc[first]-utc[onsets[e]])/HOUR if first is not None else np.nan,
                           dominant_history=json.dumps(hist),unique_ids=(len(set(used)) if mode=="G2" else np.nan),
                           dominant_switches=sum(a!=b for a,b in zip(used,used[1:])) if mode=="G2" else np.nan,
                           max_simultaneous_ids=max(overlap)))
    counts=[r["k"] for r in rows if r["available"]]
    return events,dict(case=name,mode=mode,first_k=next((r["frame"] for r in rows if r.get("k",0)>0),None),
                       max_k=max(counts),last_k=counts[-1],tracks_created=sum(len(r.get("new_ids",[])) for r in rows),
                       out_of_truth_assignments=int(np.count_nonzero((owners[:,0]>0)&~np.any(truth,axis=0))),
                       assigned=int((owners>0).sum()))


def run(root):
    start=perf_counter()
    root.mkdir(parents=True)
    table=[]
    events=[]
    for name,data,truth,onsets in scenarios():
        loc=root/name
        loc.mkdir()
        with (loc/"input.npz").open("xb") as f:
            np.savez_compressed(f,y=data.projection,utc=data.times,pa=data.pa,truth=truth)
        for mode in ("G1","G2"):
            a,own,_,_=sequence(data,mode)
            revised=revision(data,a)
            ev,row=diagnostics(a,own,truth,onsets,data.times,name,mode)
            row["revised_changed"]=int((own!=revised).sum())
            row["revised_assigned"]=int((revised>0).sum())
            table.append(row)
            events.extend(ev)
            np.savez_compressed(loc/f"{mode}.npz",online=own,final_revised=revised)
            with (loc/f"{mode}.jsonl").open("x") as f:
                for rec in a:
                    f.write(fmt(rec)+"\n")
        print(name,flush=True)
    pd.DataFrame(table).to_csv(root/"summary.csv",index=False)
    pd.DataFrame(events).to_csv(root/"events.csv",index=False)
    (root/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start))+"\n")
