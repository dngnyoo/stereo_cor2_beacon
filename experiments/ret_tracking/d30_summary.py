"""Summarize confirmed event publication, known fixtures, and focus windows."""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d30_ridge import OUT,INPUTS,d29,records,write


def cases(root):
    data = pd.read_csv(root/"synthetic/controls.csv")
    groups=[]
    for (case,method),z in data.groupby(["case","method"]):
        active=z[z.published>0]
        accepted=set(active.truth)-{0}
        track=active.groupby("published").truth.agg(set)
        starts={}
        fragments=0
        switches=0
        for tid,y in z[z.truth>0].groupby("truth"):
            found=y[y.published>0]
            if not found.empty:
                starts[int(tid)]=(int(found.utc.min())-int(y.utc.min()))/6e10
                fragments+=max(found.published.nunique()-1,0)
                p=found.sort_values("utc").published.to_numpy()
                switches+=int(np.count_nonzero(p[1:]!=p[:-1]))
        groups.append(dict(case=case,method=method,truth_events=int(z[z.truth>0].truth.nunique()),
            confirmed_events=len(accepted),wrong_tracks=int(sum(0 in t for t in track)),
            merged_tracks=int(sum(len(t-{0})>1 for t in track)),id_fragments=fragments,id_switches=switches,
            false_object_observations=int((active.truth==0).sum()),latencies_minutes=json.dumps(starts)))
    write(root/"synthetic/metrics.csv",groups)


def region_audit(root):
    from experiments.ret_tracking.d29_review import ref, reference_summary

    day="20101212"
    rd=ref.d19.d18.Inputs(day)
    z,*_=ref.read(d29.base.D22,day)
    original=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"]
    out=[]
    for g in INPUTS:
        with np.load(root/day/f"{g}_ownership.npz") as f:
            for i,pair in enumerate(f["pair"]):
                if not 34<=pair<=49:
                    continue
                for view in ("online","delayed"):
                    for m,method in enumerate(f["methods"]):
                        stats=reference_summary(f[view][m,i],original[i])
                        for region in ("outer","trailing","lower"):
                            stats[region]=json.dumps(stats[region],sort_keys=True)
                        out.append(dict(input=g,method=method,view=view,pair=int(pair),**stats))
    write(root/day/"reference_regions.csv",out)


def real(root):
    focus={"20101212":set(range(34,50)),"20240503":set(range(106,119)),"20240510":set(range(108,119))}
    totals=[]
    for day in d29.DAYS:
        path=root/day
        frames=pd.read_csv(path/"frames.csv")
        tracks=pd.read_csv(path/"tracks.csv")
        focus_rows=frames[frames.pair.isin(focus[day])]
        detail=[]
        lifecycle=[]
        for g in INPUTS:
            rows=records(path/f"{g}_decisions.jsonl.gz")
            idx=defaultdict(dict)
            expires=defaultdict(dict)
            for row in rows:
                for m,q in row["ridge"].items():
                    for x in q["objects"]:
                        if x["group"]:
                            idx[m][x["group"]]=x
                    for group in q["expired"]:
                        expires[m][group]=row["utc"]
                if row["pair"] in focus[day]:
                    for m,ids in row["ids"].items():
                        for j,tid in enumerate(ids):
                            obj=next((x for x in row["ridge"].get(m,{}).get("objects",[]) if x["component"]==j),{})
                            fit=obj.get("fit",{})
                            detail.append(dict(pair=row["pair"],utc=row["utc"],input=g,method=m,
                                component=j,track=tid,state=obj.get("state","published" if tid else "unpublished"),
                                velocity=fit.get("velocity"),radius=fit.get("radius"),n=fit.get("n"),
                                raw=fit.get("raw"),score=fit.get("score"),eligible_fraction=fit.get("eligible_fraction"),
                                support_frames=";".join(str(rows[w["frame"]]["pair"]) for w in fit.get("witnesses",[]) if w["supports"])))
            for m, groups in idx.items():
                for group, x in groups.items():
                    lifecycle.append(dict(input=g,method=m,group=group,published_id=x.get("track",0),
                        state="ended" if group in expires[m] else "right_censored",
                        termination_utc=expires[m].get(group)))
        write(path/"focus_objects.csv",detail)
        write(path/"ridge_lifecycle.csv",lifecycle)
        focus_rows.to_csv(path/"focus_frames.csv",index=False)
        for (g,m),z in frames[frames.target & frames.available].groupby(["input","method"]):
            tr=tracks[(tracks.input==g)&(tracks.method==m)&tracks.target_birth]
            totals.append(dict(date=day,input=g,method=m,candidates=int(z.objects.sum()),
                owned_objects=int(z.owned_objects.sum()),births=len(tr),online_p04=int(z.assigned.sum()),
                delayed_p04=int(z.delayed_assigned.sum()),pending=int(z.pending.sum()),ambiguous=int(z.ambiguous.sum()),
                residual=float(z.residual.sum()),median_duration_min=tr.duration_minutes.median() if len(tr) else "",
                median_latency_min=tr.latency_minutes.median() if len(tr) else "",
                max_latency_min=tr.latency_minutes.max() if len(tr) else ""))
    write(root/"methods_summary.csv",totals)
    region_audit(root)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v02")
    p.add_argument("--synthetic-only",action="store_true")
    a=p.parse_args()
    root=OUT/a.run_id
    cases(root)
    if not a.synthetic_only:
        real(root)


if __name__=="__main__":
    main()
