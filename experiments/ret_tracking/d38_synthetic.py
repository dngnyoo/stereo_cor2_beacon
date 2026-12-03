"""Known ideal-Q motion and existing synthetic RD→B2→F3 controls."""
from collections import defaultdict
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import candidates,choose
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d32_synthetic import actual,GRID,SUN
from experiments.ret_tracking.d33_synthetic import CASES,new_fixture,VEL
from experiments.ret_tracking.run_d38 import Replay,MODES,d29

EXTRA=("bright_offset","fading","weak_tail","broad_radial")


def ideal_input(case):
    if case not in EXTRA:
        yield from new_fixture(case)
        return
    for f,truth,valid in new_fixture("outward"):
        q=f.q.copy()
        if len(q):
            if case=="bright_offset" and f.idx==4:
                q=35*np.roll(q,4,axis=2)
            elif case=="fading":
                q*=.55**f.idx
            elif case=="weak_tail" and f.idx>=4:
                q=1e-5*q+np.roll(q,25,axis=2)
            elif case=="broad_radial":
                q+=.75*np.roll(q,-3-f.idx//2,axis=2)
        yield replace(f,q=q),truth,valid


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    stats=[]; detail=[]
    for case in (*CASES,*EXTRA):
        engine=Replay(PA,RADIUS,VEL,RSUN,MODES)
        by=defaultdict(list)
        for f,truth,valid in ideal_input(case):
            for m,a,_ in engine.step(f,valid):
                by[m].extend((f.utc,int(t),int(k)) for t,k in zip(truth,a["ids"]))
                for o in a["objects"]:
                    slot=o["component"]
                    fit=o["fit"] or {}
                    detail.append(dict(source="ideal_Q",case=case,mode=m,frame=f.idx,slot=slot,
                        truth=int(truth[slot]),track=o["track"],state=o["state"],
                        velocity=fit.get("velocity"),support=o["support"]))
        stats.extend(truth_metrics(case,"ideal_Q",m,by[m]) for m in MODES)
    for case in ("outward","mixed","weak","ongoing_gap","stationary","two_events"):
        engine=Replay(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,MODES)
        by=defaultdict(list)
        for i,utc,_,truth,ar in actual(case):
            a=ar["B2"]
            valid=a["valid"]
            e=np.where(valid,a["evidence"],0.)
            y=d29.raw.project(e[None],valid[None],2)[0][0]
            fit=choose(candidates(y,GRID.pa_bins,True),100)[0]
            w=d29.model(fit["p"],fit["b"],y,GRID.pa_bins)
            f=Frame(i,int(utc),w["p"],w["w"][:,:,None]*e,valid)
            for m,a,_ in engine.step(f,True):
                for j,q in enumerate(f.q):
                    value,tid=max(((float(q[mask].sum()/max(q.sum(),1e-12)),k)
                                   for k,mask in truth.items()),default=(0.,0))
                    label=tid if value>=.15 else 0
                    by[m].append((int(utc),label,a["ids"][j]))
                    detail.append(dict(source="synthetic_RD",case=case,mode=m,frame=i,slot=j,truth=label,
                        track=a["ids"][j],state=a["objects"][j]["state"]))
        stats.extend(truth_metrics(case,"synthetic_RD",m,by[m]) for m in MODES)
    pd.DataFrame(stats).to_csv(root/"synthetic_truth_metrics.csv",index=False)
    pd.DataFrame(detail).to_csv(root/"synthetic_objects.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
