"""Mutate future RET, weights, UTC, and signed images in actual replay inputs."""
import argparse
import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import FOCUS,d29,records
from experiments.ret_tracking.run_d40 import Inputs,OUT,MODES,Replay


def run(root,day):
    d=Inputs(day)
    p=root/day/"G0"
    tr={(r["mode"],r["frame"]):{k:v for k,v in r.items() if k not in ("mode","frame","pair")}
         for r in records(p/"decisions.jsonl.gz")}
    cutoff=39 if day=="20101212" else 119
    d.signed=d.signed.copy(); d.signed[cutoff:]*=-15
    d.ev=d.ev.copy(); d.ev[cutoff:]*=21
    d.utc=d.utc.copy(); d.utc[cutoff:]+=3600*10**9
    d.weights=[w if i<cutoff else w*1.1 for i,w in enumerate(d.weights)]
    model=Replay(d)
    for i in range(cutoff):
        for m,a,_ in model.step(d.frame(i),bool(d.available[i] and d.ret_valid[i].any()),int(d.pair[i]) in FOCUS[day]):
            assert d29.base.fmt(a)==d29.base.fmt(tr[m,i])
    pd.DataFrame([dict(mode=m,prefix=cutoff,exact=True,mutation="signed_rd+ret+ownership_weights+UTC") for m in MODES]).to_csv(
        p/"full_future_mutation.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)
