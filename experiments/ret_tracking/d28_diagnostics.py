"""Separate qualification/quantile timing and controlled historical edge errors."""
from collections import defaultdict
from time import perf_counter
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.d26_angular import allocation
from experiments.ret_tracking.d28_transport import qualify,quantiles
from experiments.ret_tracking.d28_tracker import scores
from experiments.ret_tracking.d28_synthetic import examples,fit_case,PA,R,SPEED,RSUN
from experiments.ret_tracking.run_d28_velocity import OUT,DAYS,load


def historical(root):
    rows=[]
    for args in examples():
        if args[0] not in ("fragment_gap","same_pa_sequential","differential","accidental","accelerating","biased"):
            continue
        name,t,valid,truth,frames,_=fit_case(*args,"ideal")
        lab={}
        for o in frames:
            i=o.frame.idx
            for j,q in enumerate(o.frame.q):
                hit=np.minimum(q[None],truth[:,i]).sum((1,2))
                lab[i,j]=int(hit.argmax()) if hit.max()>0 else -1
        for j,current in enumerate(frames):
            for prior in frames[:j]:
                if (current.frame.utc-prior.frame.utc)/1e9>21600:
                    continue
                for x in scores(prior,current,PA,R,SPEED,RSUN,defaultdict(float)):
                    a=lab[x["previous"],x["old"]]; b=lab[x["current"],x["new"]]
                    rows.append(dict(case=name,elapsed_hours=x["seconds_elapsed"]/3600,
                                     same_reference=a==b and a>=0,**{k:x[k] for k in ("V0","V1","V2","V3")}))
    pd.DataFrame(rows).to_csv(root/"synthetic"/"historical_edge_scores.csv",index=False)


def profile(root,day):
    data,parameters,r,rs,v,*_=load(day)
    import json
    cut=json.loads((root/"synthetic"/"frozen.json").read_text())["mass_cut"]
    rows=[]
    for i,p in enumerate(parameters):
        if not len(p):
            continue
        tick=perf_counter()
        w,left=allocation(p,None,data.pa,data.projection[i:i+1])
        q,m,s,res=qualify(w[:,0],left[0],data.evidence[i],cut)
        qualify_seconds=perf_counter()-tick
        tick=perf_counter()
        for a in q:
            quantiles(a,v[i])
        quantile_seconds=perf_counter()-tick
        rows.append(dict(pair=data.pairs[i],target=data.target[i],qualify_seconds=qualify_seconds,
                         quantile_seconds=quantile_seconds))
    pd.DataFrame(rows).to_csv(root/day/"qualification_profile.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id
    historical(root)
    for day in DAYS:
        profile(root,day)


if __name__=="__main__":
    main()
