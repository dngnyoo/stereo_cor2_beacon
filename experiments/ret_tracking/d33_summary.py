"""Aggregate real-data diagnostics and verify frozen publications."""
import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import OUT,INPUTS,FOCUS,d29
from experiments.ret_tracking.run_d31 import write


def summarize(root):
    totals=[]; timings=[]; focus=[]; transitions=[]; conflicts=[]
    for day in d29.DAYS:
        for g in INPUTS:
            loc=root/day/g
            f=pd.read_csv(loc/"frames.csv")
            t=pd.read_csv(loc/"runtime_frames.csv")
            aggregate=defaultdict(lambda:dict(recovered=0,rejected=0,old_outside=0,updates=0,grid=0,tries=0))
            tracks=defaultdict(dict)
            with gzip.open(loc/"decisions.jsonl.gz","rt") as stream:
                for row in map(json.loads,stream):
                    i=row["frame"]
                    pair=row["pair"]
                    for mode,data in row["modes"].items():
                        z=aggregate[mode]
                        anchor={s["track"]:s for s in data["states"]}
                        old=tracks[mode]
                        for s in data["states"]:
                            z["old_outside"]+=not s["old_in_domain"]
                            if s["state"]=="associated" and old.get(s["track"])=="temporarily_unsupported":
                                z["recovered"]+=1
                            old[s["track"]]=s["state"]
                        for r in data["trials"]:
                            z["grid"]+=r["n_grid"]
                            z["tries"]+=1
                            z["updates"]+=r["reason"]=="refined"
                            z["rejected"]+=r["reason"]=="no_line_preserves_all_witnesses"
                            s=anchor[r["track"]]
                            if row["pair"] in FOCUS[day]:
                                before=r["old_support"]
                                after=r["new_support"]
                                transitions.append(dict(date=day,input=g,mode=mode,pair=pair,track=r["track"],
                                    candidate=r["component"],reason=r["reason"],anchor_frame=s["anchor"][0],
                                    anchor_utc=s["anchor_utc"],anchor_cpa=s["cpa"],anchor_sigma=s["sigma"],
                                    domain_bins=s["domain_bins"],old_angle=r["old"]["pa"],old_velocity=r["old"]["velocity"],
                                    predicted_radius=s["predicted_px"],old_current_score=before[-1]["score"],
                                    old_current_angular_eligible=before[-1]["angular_eligible"],
                                    old_current_qualified=before[-1]["qualified"],
                                    old_qualified=sum(b["qualified"] for b in before),required=len(before),
                                    proposed_angle=r["proposed"]["pa"] if r["proposed"] else "",
                                    proposed_velocity=r["proposed"]["velocity"] if r["proposed"] else "",
                                    proposed_current_score=after[-1]["score"] if after else "",
                                    delta_px=r.get("delta_r"),delta_angle=r.get("delta_pa"),
                                    delta_v=r.get("delta_v"),max_shared_delta_px=r.get("shared_max_delta_r")))
                        if pair in FOCUS[day]:
                            for a in data["objects"]:
                                h=a.get("fit") or {}
                                ws=h.get("support",[])
                                focus.append(dict(date=day,input=g,mode=mode,pair=pair,component=a["component"],
                                    confirmed=a["track"],state=a["state"],angle=h.get("angle"),radius=h.get("radius"),
                                    velocity=h.get("velocity"),support=h.get("n",a["support"]),
                                    witness_frames=";".join(str(v["frame"]) for v in ws)))
            for m,d in f.groupby("mode"):
                val=d[d.target&d.available]
                totals.append(dict(date=day,input=g,mode=m,**{
                    k:int(val[k].sum()) for k in ("candidates","n_confirmed","birth","continued","ambiguous","pending_p04",
                        "confirmed_p04","delayed_p04","temporarily_unsupported","rejected","conflicts","birth_lines","hypotheses",
                        "updates")},residual=float(val.residual.sum()),**{f"full_{k}":v for k,v in aggregate[m].items()}))
                u=t[t["mode"]==m]
                timing=dict(date=day,input=g,mode=m)
                for a in ("input_s","global_s","prepare_s","support","domain","refine","selection","discovery","mode_s",
                          "scientific_s","pending_s"):
                    if a in u and u[a].notna().any():
                        timing.update({f"{a}_{k}":float(u[a].quantile(q)) for k,q in
                                       (("median",.5),("p95",.95),("max",1))})
                timings.append(timing)
    write(root/"methods_summary.csv",totals)
    write(root/"runtime_summary.csv",timings)
    write(root/"focus_objects.csv",focus)
    write(root/"focused_update_details.csv",transitions)


def seal(root):
    files=sorted(p for p in root.rglob("*") if p.is_file())
    with (root/"artifacts.sha256").open("x") as f:
        for p in files:
            f.write(f"{d29.raw.sha(p)}  {p.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("summary","seal"))
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    (summarize if a.stage=="summary" else seal)(OUT/a.run_id)


if __name__=="__main__":
    main()
