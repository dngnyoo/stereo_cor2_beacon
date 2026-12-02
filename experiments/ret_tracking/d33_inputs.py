"""Frozen D32 snapshots and standalone D32 association audit."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking.d32_initial import OUT as D32_ROOT, STATIC, FIELDS, splice, d29, records
from experiments.ret_tracking.run_d31 import frame_at,write
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec

D32=D32_ROOT/"v01"
OUT=D32_ROOT.parent/"ret_d33_persistent_motion_tracking"
INPUTS={"B2-100":("B2",100),"B0-100":("B0",100),"B2-200":("B2",200)}
FOCUS={"20101212":(*range(33,45),*range(47,50),*range(53,57)),
       "20240503":tuple(range(106,125)),"20240510":tuple(range(110,127))}


def load(day,key):
    policy,cut=INPUTS[key]
    data,_,rad,rsun,_,legacy,_,_=d29.prior.load(day)
    loc=D32/day
    source=[legacy,loc/"fits.jsonl.gz",loc/"rd_timetable.csv"]
    if policy=="B2":
        archive=STATIC/"v01"/day
        paths=[archive/s/"evidence.npz" for s in ("S0-P","S3-P")]
        arrays=[]
        for path in paths:
            with np.load(path) as f:
                arrays.append({k:f[k] for k in FIELDS})
        timetable=pd.read_csv(loc/"rd_timetable.csv")
        np.testing.assert_array_equal(timetable.utc,data.times)
        np.testing.assert_array_equal(timetable.pair,data.pairs)
        data=splice(data,*arrays,timetable["first"].to_numpy(bool))
        source.extend(paths)
    fits=[row["model"] for row in records(loc/"fits.jsonl.gz") if row["policy"]==policy and row["cut"]==cut]
    assert len(fits)==len(data.times)
    assert all(row["pair"]==pair for row,pair in zip(fits,data.pairs))
    return data,rad,rsun,fits,source


def audit(root):
    day="20101212"
    d,rad,rsun,models,_=load(day,"B2-100")
    loc=D32/day
    archive=records(loc/"B2-100-M4_decisions.jsonl.gz")
    f=pd.read_csv(loc/"frames.csv").query("mode=='B2-100-M4'").set_index("pair")
    target=root/"d32_baseline_audit"
    target.mkdir(parents=True)
    result=[]
    previous={}
    with gzip.open(target/"hypotheses.jsonl.gz","wt") as z:
        for row in archive:
            if not 33<=row["pair"]<=44:
                continue
            for h in row["hypotheses"]:
                h["gaussians"]=[]
                for i,j in h["members"]:
                    x=np.asarray(models[i]["parameters"])[np.asarray(models[i]["keep"],bool)][j]
                    h["gaussians"].append(dict(pair=int(d.pairs[i]),utc=int(d.times[i]),component=j,cpa=x[0],sigma=x[1]))
            z.write(d29.base.fmt(row)+"\n")
            for o in row["objects"]:
                best=o.get("fit") or {}
                tid=o["track"]
                old=previous.get(tid)
                dr=dpa=dv=prior_r=None
                if old and best:
                    sec=(row["utc"]-old["utc"])/1e9
                    prior_r=old["radius"]+kms_to_px_per_sec(old["velocity"],rsun)*sec
                    dr=best["radius"]-prior_r
                    dpa=abs((best["angle"]-old["angle"]+180)%360-180)
                    dv=best["velocity"]-old["velocity"]
                ps=f.loc[row["pair"]]
                result.append(dict(pair=row["pair"],utc=row["utc"],component=o["component"],track=tid,
                    pending=o["group"],state=o["state"],algorithmic_reason=best.get("decision"),
                    ridge_pa=best.get("angle"),radius_px=best.get("radius"),velocity=best.get("velocity"),score=best.get("score"),
                    previous_predicted_px=prior_r,common_utc_change_px=dr,angular_change=dpa,velocity_change=dv,
                    angular_kernel=18,half_corridor_bins=2,support=o["support"],
                    supporting_pairs=";".join(str(d.pairs[i]) for i,_ in best.get("members",[])),
                    absent_old_members=";".join(f"{d.pairs[i]}/{j}" for i,j in old["members"] if [i,j] not in best["members"]) if old else "",
                    confirmed_p04=int(ps.assigned),pending_p04=int(ps.pending_p04)))
                if tid and best:
                    previous[tid]=dict(utc=row["utc"],**best)
    write(target/"association.csv",result)
    (target/"geometry.json").write_text(json.dumps(dict(rsun_px=rsun,radial_bin_px=float(np.diff(rad).mean()))))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    audit(OUT/a.run_id)


if __name__=="__main__":
    main()
