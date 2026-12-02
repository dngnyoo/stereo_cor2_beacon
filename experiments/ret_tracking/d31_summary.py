"""Publication metrics, focused physical proxies, and artifact sealing."""
import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref,reference_summary
from experiments.ret_tracking.run_d31 import OUT,INPUTS,FOCUS,d29,records,write


def summarize(root):
    total=[]; tracks=[]; focus=[]; runtime=[]; ratios=[]; failures=[]; mappings=[]
    for day in d29.DAYS:
        if day=="20101212":
            rd=ref.d19.d18.Inputs(day)
            z,*_=ref.read(d29.base.D22,day)
            reference=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"]
        for g in INPUTS:
            loc=root/day/g
            f=pd.read_csv(loc/"frames.csv")
            timings=pd.read_csv(loc/"runtime_frames.csv")
            rows=records(loc/"decisions.jsonl.gz")
            with np.load(loc/"ownership.npz") as a:
                ownership=a["online_confirmed_ownership"]
                retrospective=a["delayed_event_history_ownership"]
                pending=a["pending_diagnostic_ownership"]
                methods=list(a["methods"])
                assert not np.any((ownership>0)&(pending>0))
            for k,m in enumerate(methods):
                d=f[(f.method==m)&f.target&f.available]
                total.append(dict(date=day,input=g,method=m,observations=len(d),
                    **{col:d[col].sum() for col in ("candidates","pending","ambiguous","confirmed","birth",
                                                   "continuation","assigned","pending_p04","alternatives","residual","delayed_p04")}))
                tm=timings[timings.method==m]
                rec=dict(date=day,input=g,method=m)
                for key in ("input_s","association_s","scientific_p04_s","pending_p04_s"):
                    rec.update({f"{key}_{label}":tm[key].quantile(q) for label,q in (("median",.5),("p95",.95),("max",1.))})
                runtime.append(rec)
                identities=defaultdict(list)
                expired={}
                for r in rows:
                    d=r["methods"][m]
                    for x in d["objects"]:
                        tid=x["track"]
                        if tid:
                            identities[tid].append((r,x))
                        if tid and x["state"]=="confirm":
                            fit=x.get("fit") or {}
                            witnesses=fit.get("support",fit.get("witnesses",[]))
                            for w in witnesses:
                                if not w.get("supports",True):
                                    continue
                                past=rows[w["frame"]]
                                candidates=past["methods"][m]["objects"]
                                origin=next((v for v in candidates if v["component"]==w["component"]),{})
                                mappings.append(dict(date=day,input=g,method=m,track=tid,confirmation_pair=r["pair"],
                                    witness_pair=past["pair"],witness_component=w["component"],
                                    historic_diagnostic_group=origin.get("group"),historic_state=origin.get("state")))
                        if r["pair"] in FOCUS[day]:
                            fit=x.get("fit") or {}
                            member=fit.get("support",fit.get("witnesses",[]))
                            focus.append(dict(date=day,input=g,method=m,pair=r["pair"],track=tid,
                                              component=x["component"],group=x.get("group"),state=x["state"],
                                              velocity=fit.get("velocity"),pa=fit.get("angle"),r=fit.get("radius"),
                                              n=fit.get("n"),score=fit.get("score"),
                                              witness_pairs=";".join(str(rows[w["frame"]]["pair"]) for w in member if w.get("supports",True))))
                    for e in d["expired"]:
                        expired[e]=r["utc"]
                    if day=="20101212" and r["pair"] in FOCUS[day]:
                        for label,array in (("online",ownership),("delayed",retrospective)):
                            measure=reference_summary(array[k,r["frame"]],reference[r["frame"]])
                            ratios.append(dict(input=g,method=m,pair=r["pair"],view=label,**{
                                key:json.dumps(value,sort_keys=True) if isinstance(value,dict) else value for key,value in measure.items()}))
                for identity,seen in identities.items():
                    first,part=seen[0]
                    last,_=seen[-1]
                    fit=part.get("fit") or {}
                    member=fit.get("support",fit.get("witnesses",[]))
                    observed=min([first["utc"],*[w["utc"] for w in member if w.get("supports",True)]])
                    tracks.append(dict(date=day,input=g,method=m,track=identity,confirmation_pair=first["pair"],
                                       first_utc=observed,confirmation_utc=first["utc"],last_utc=last["utc"],
                                       last_pair=last["pair"],latency_min=(first["utc"]-observed)/6e10,
                                       duration_min=(last["utc"]-observed)/6e10,frames=len(seen),
                                       velocity_initial=fit.get("velocity"),
                                       termination_utc=expired.get(part["group"] if m in ("M0","M1","M2") else identity)))
            if g=="G1":
                a=records(loc/"d30_rejection_audit.jsonl.gz")
                for row in a:
                    fit=row.pop("fit")
                    failures.append(dict(date=day,**row,n=fit.get("n") if fit else "",
                                         stationary=fit.get("stationary") if fit else "",
                                         inward=fit.get("inward") if fit else ""))
    write(root/"method_summary.csv",total)
    write(root/"track_histories.csv",tracks)
    write(root/"focus_objects.csv",focus)
    write(root/"runtime_summary.csv",runtime)
    write(root/"reference_regions.csv",ratios)
    write(root/"d30_rejections.csv",failures)
    write(root/"pending_to_confirmed.csv",mappings)


def seal(root):
    files=sorted(f for f in root.rglob("*") if f.is_file())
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
