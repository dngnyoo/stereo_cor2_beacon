"""Aggregate conflict outcomes, counterfactual ranking and deployment cost."""
import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_model import Model,frames_witness,matched_null
from experiments.ret_tracking.d33_synthetic import VEL,new_fixture
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN
from experiments.ret_tracking.d34_audits import ROOT
from experiments.ret_tracking.run_d34 import Replay,d29,write


def null_controls(root):
    data=[]
    for scenario in ("stationary","slow_outward"):
        t=Replay(PA,RADIUS,VEL,RSUN,("C3",),1.)
        witnessed={}
        for f,_,valid in new_fixture(scenario):
            witnessed.update({q.key:q for q in frames_witness(f,PA)})
            for mode,row,_ in t.step(f,valid):
                for q in row["objects"]:
                    if q["state"]=="confirm":
                        h=q["fit"]
                        a=Model.from_ridge(h,f.utc)
                        s=matched_null(a,[witnessed[tuple(k)] for k in h["members"]],PA,RADIUS,RSUN,VEL)
                        data.append(dict(case=scenario,mode=mode,frame=f.idx,velocity=a.velocity,**s,
                                         passes_matched_null=s["outward"]>max(s["stationary"],s["inward"])))
    write(root/"synthetic/stationary_null_diagnostic.csv",data)


def summary(root):
    totals=[]; phase=[]; resolved=[]; unresolved=[]; disagree=[]; old_conflicts=[]; ownership=[]
    for day in d29.DAYS:
        for folder in sorted((root/day).glob("B*")):
            if not (folder/"frames.csv").exists():
                continue
            cfg=folder.name
            f=pd.read_csv(folder/"frames.csv")
            t=pd.read_csv(folder/"runtime_frames.csv")
            q=pd.read_csv(folder/"competition.csv")
            tr=pd.read_csv(folder/"tracks.csv")
            beta=(pd.read_csv(folder/"births.csv") if (folder/"births.csv").exists() else
                  pd.DataFrame(columns=("mode","from_loser_history")))
            for (mode,pair,tid),z in q[q.eligible].groupby(["mode","pair","track"]):
                if len(z)<2:
                    continue
                tops={k:int(z.sort_values([k,"component"],ascending=[False,True]).iloc[0].component)
                      for k in ("s2","absolute","aligned")}
                rec=dict(date=day,input=cfg,mode=mode,pair=pair,track=tid,candidates=len(z),
                         anchor_frame=int(z.anchor_frame.iloc[0]),slots=";".join(map(str,z.component.tolist())),**tops)
                w=z[z.winner]
                if len(w):
                    resolved.append(dict(**rec,winner=int(w.component.iloc[0]),margin=float(w.margin.iloc[0])))
                else:
                    unresolved.append(dict(**rec,reason=";".join(sorted(set(z.reason)))))
                if len(set(tops.values()))>1:
                    disagree.append(dict(**rec,actual_winner=int(w.component.iloc[0]) if len(w) else None))
            for m,g in f.groupby("mode"):
                sub=g[g.target & g.available]
                vals={k:int(sub[k].sum()) for k in ("birth","continued","scientific","pending","delayed","unsupported",
                    "ambiguous","refinements","grid_lines","residual_p04","reserved_birth_hypotheses","expired")}
                arr=tr[tr["mode"]==m]
                totals.append(dict(date=day,input=cfg,mode=m,**vals,all_refinements=int(g.refinements.sum()),
                    all_grid_lines=int(g.grid_lines.sum()),residual_mass=float(sub.residual_mass.sum()),
                    confirmed_zero_patch_frames=int(((sub.assigned_objects>0)&(sub.scientific==0)).sum()),
                    loser_births=int(beta.loc[beta["mode"]==m,"from_loser_history"].sum()),
                    median_latency_min=arr.latency_min.median(),median_duration_min=arr.duration_min.median()))
                for key in t.columns:
                    if key in ("mode","frame") or not t[t["mode"]==m][key].notna().any():
                        continue
                    a=t.loc[t["mode"]==m,key]
                    phase.append(dict(date=day,input=cfg,mode=m,phase=key,median=float(a.median()),
                                      p95=float(a.quantile(.95)),maximum=float(a.max())))
            if cfg!="B2-100":
                continue
            with gzip.open(folder/"decisions.jsonl.gz","rt") as log:
                for x in map(json.loads,log):
                    g=x["modes"]["C0"]
                    prior=defaultdict(list)
                    anchors={t["track"]:t for t in g["states"]}
                    for row in g["trials"]:
                        if row["reason"]=="exclusive_conflict":
                            prior[row["track"]].append(row)
                    for tid,candidates in prior.items():
                        if len(candidates)<2:
                            continue
                        row=dict(date=day,pair=x["pair"],utc=x["utc"],reference_track=tid,
                            c0_slots=";".join(str(a["component"]) for a in candidates),
                            prior_anchor_frame=anchors[tid]["anchor"][0],prior_anchor_slot=anchors[tid]["anchor"][1])
                        for m in ("C1","C2","C3"):
                            alternatives=x["modes"][m]
                            key=anchors[tid]["anchor"]
                            other=next((s["track"] for s in alternatives["states"] if s["anchor"]==key),None)
                            winners=[r["component"] for r in alternatives["trials"] if r["track"]==other and r["accepted"]]
                            row[m]="different_or_no_anchor" if other is None else (winners[0] if winners else "no_winner")
                        old_conflicts.append(row)
            patch_path=folder/"patch_residuals.csv"
            if patch_path.exists():
                r=pd.read_csv(patch_path)
                for (m,pair),a in r.groupby(["mode","pair"]):
                    rest=a[a.status=="residual"]
                    v=rest[["background","unexplained","unconfirmed_q","rejected_q","effective_residual"]].sum()
                    ownership.append(dict(date=day,pair=pair,mode=m,detected=len(a),scientific=int((a.owner>0).sum()),
                        residual_winners=len(rest),zero=int((a.status=="zero_evidence").sum()),**v.to_dict()))
    for name,rows in (("method_summary",totals),("runtime_summary",phase),("resolved_competitions",resolved),
                       ("unresolved_competitions",unresolved),("ranking_disagreements",disagree),
                       ("d33_conflicts_replayed",old_conflicts),("residual_summary",ownership)):
        write(root/f"{name}.csv",rows)
    null_controls(root)


def seal(root):
    paths=sorted(x for x in root.rglob("*") if x.is_file())
    with (root/"artifacts.sha256").open("x") as f:
        for p in paths:
            f.write(f"{d29.raw.sha(p)}  {p.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("summary","seal"))
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    (summary if a.stage=="summary" else seal)(ROOT/a.run_id)


if __name__=="__main__":
    main()
