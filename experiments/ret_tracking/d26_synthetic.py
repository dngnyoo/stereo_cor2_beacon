"""Ground-truth angular-profile and numerical-scale controls."""
from dataclasses import replace
from time import perf_counter
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking import d25_causal_synthetic as old
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.run_d26_angular import play,MODES,prior


def controls():
    reuse={"PA_broadening","PA_center_drift","internal_peaks","independent_different_times",
           "partially_overlapping","strong_then_weak","weak_during_strong","sequential_same_PA",
           "temporary_missing","irregular","cadence_reset"}
    for args in old.scenarios():
        if args[0] in reuse:
            yield args
    _,data,_,_=next(old.scenarios())
    n,pa=len(data.times),data.pa
    k=np.arange(n)
    center=np.full(n,90.)
    rng=np.random.default_rng(26)
    scenarios={
        "empty":(np.zeros(n),None),
        "numerical_background":(np.full(n,1e-9),None),
        "random_background":(np.zeros(n),rng.uniform(0.,1.,(n,len(pa)))),
        "isolated_transient":(np.zeros(n),np.eye(n)[:,6,None]*profiles([[147.,3.,9.]],pa)),
        "fixed_geometry_rising":(np.geomspace(.01,100,n),None),
        "declining":(np.geomspace(100,.01,n),None),
        "irregular_amplitude":(rng.uniform(.1,10,n),None),
        "disappearance_reappearance":(np.where((k>=6)&(k<10),0.,4.),None),
        "PA_wrap":(np.full(n,4.),None),
    }
    backgrounds={"empty","numerical_background","random_background","isolated_transient"}
    for name,(amp,background) in scenarios.items():
        mu=(348+2*k)%360 if name=="PA_wrap" else center
        y=np.array([profiles([[a,14.,b]],pa)[0] for a,b in zip(mu,amp)])
        if background is not None:
            y+=background
        truth=np.zeros((0,n,len(pa)),bool) if name in backgrounds else (
            (abs((pa[None,:]-mu[:,None]+180)%360-180)<=28)&(amp[:,None]>0))[None]
        yield name,replace(data,projection=y,evidence=y[...,None]),truth,(() if name in backgrounds else (0,))


def run(root):
    start=perf_counter()
    root.mkdir()
    event_rows,summary,scales=[],[],[]
    for name,d,truth,onsets in controls():
        loc=root/name
        loc.mkdir()
        np.savez_compressed(loc/"input.npz",y=d.projection,utc=d.times,pa=d.pa,truth=truth)
        for m in MODES:
            rows,own,model,ids,*_=play(d,m)
            adapted=[dict(r,frame=r["i"],new_ids=r.get("births",[])) for r in rows]
            events,stats=old.diagnostics(adapted,own,truth,onsets,d.times,name,m)
            # D25's cold-only exclusion for G1 is still applicable; G3 also has persistent IDs.
            if m=="G3":
                for event in events:
                    used=[a for a in json.loads(event["dominant_history"]) if a]
                    event.update(unique_ids=len(set(used)),dominant_switches=sum(a!=b for a,b in zip(used,used[1:])))
            stats["reactivations"]=sum(x["reactivated"] for r in rows for x in r.get("changes",[]))
            event_rows+=events
            summary.append(stats)
            with (loc/f"{m}.jsonl").open("x") as f:
                for r in rows:
                    f.write(prior.fmt(r)+"\n")
            np.savez_compressed(loc/f"{m}.npz",owners=own,profiles=model,ids=ids)
        if name=="fixed_geometry_rising":
            for factor in (1.,1e-6,1e-12,1e-18):
                s=replace(d,projection=d.projection*factor,evidence=d.evidence*factor)
                for m in MODES:
                    for r in play(s,m)[0]:
                        scales.append(dict(mode=m,factor=factor,frame=r["i"],requested=r["k"],active=r["active"],
                             ids=prior.fmt(r["ids"]),births=prior.fmt(r["births"]),mass=r["mass"],
                             energy=r["energy"],maximum=r["maximum"],normalized_sse=r["r"],gain=r["selected_gain"]))
        print(name,flush=True)
    pd.DataFrame(summary).to_csv(root/"summary.csv",index=False)
    pd.DataFrame(event_rows).to_csv(root/"events.csv",index=False)
    pd.DataFrame(scales).to_csv(root/"scale_invariance.csv",index=False)
    (root/"runtime.json").write_text(prior.fmt(dict(seconds=perf_counter()-start))+"\n")
