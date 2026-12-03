"""Truth-labelled weak-tail transfer and bright-witness refinement tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN
from experiments.ret_tracking.d33_synthetic import VEL
from experiments.ret_tracking.run_d38 import Replay,MODES


def generate(case):
    angular=np.exp(-.5*((PA-110)/14.)**2)
    for i in range(9):
        t=1800*i
        true_radius=30+kms_to_px_per_sec(240,RSUN)*t
        true=np.exp(-.5*((RADIUS-true_radius)/1.6)**2)
        q=true
        label=1
        if case=="weak_tail_transfer" and i>=4:
            unrelated=np.exp(-.5*((RADIUS-(true_radius+23))/1.8)**2)
            q=unrelated+1e-5*true
            label=2
        if case=="flat_diffuse" and i>=4:
            q=np.full_like(RADIUS,1e-5)
            label=2
        if case=="weak_concentrated" and i>=4:
            q=1e-7*true
            label=2
        if case=="trailing_dominance" and i>=4:
            q=true+.99*(i-3)*np.exp(-.5*((RADIUS-(true_radius-12))/1.6)**2)
        if case=="bright_witness" and i==5:
            q=50*np.exp(-.5*((RADIUS-(true_radius+3))/1.7)**2)
        yield Frame(i,int(t*1e9),np.array([[110.,14.,1.]]),
                    (angular[:,None]*q[None,:])[None],np.ones((len(PA),len(RADIUS)),bool)),label


def run(root):
    out=[]
    for case in ("weak_tail_transfer","bright_witness","flat_diffuse","weak_concentrated","trailing_dominance"):
        tracker=Replay(PA,RADIUS,VEL,RSUN,MODES)
        initial={}
        for frame,label in generate(case):
            for mode,a,_ in tracker.step(frame,True):
                track=a["ids"][0]
                if track:
                    initial.setdefault((mode,track),label)
                winner=next((r for r in a["trials"] if r["accepted"] is not None),{})
                b=winner.get("old_support",[])
                c=winner.get("new_support") or b
                delta=np.asarray([y["raw"]-x["raw"] for x,y in zip(b,c)])
                out.append(dict(case=case,mode=mode,i=frame.idx,label=label,track=track,
                    incorrect_continuation=bool(track and initial[mode,track]!=label),
                    raw=winner.get("absolute"),s2=winner.get("s2"),reason=winner.get("reason"),
                    proposed_gain=float(delta.sum()),witnesses_degraded=int((delta< -1e-12).sum()),
                    strongest_gain=delta.max(initial=0),velocity=(winner.get("accepted") or {}).get("velocity")))
    pd.DataFrame(out).to_csv(root/"stress_truth_and_refinement.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
