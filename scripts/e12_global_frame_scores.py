"""P6-D2c: score frozen common RD anchors with the legacy global sector metric."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_global_frames import global_score

NAMES=("Identity","R1","SEEDS","MVCC","CACTus")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def times(x): return pd.to_datetime(x,utc=True,format="mixed")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("anchors","alignment","reconciled","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    inputs={}
    def read(p):
        inputs[str(p)]=sha(p)
        return pd.read_csv(p,low_memory=False)
    for folder in (a.anchors,a.alignment):
        prov=folder/"provenance.json"
        inputs[str(prov)]=sha(prov)
        for name,digest in json.loads(prov.read_text())["outputs"].items():
            if sha(folder/name)!=digest: raise ValueError("Frozen input changed: "+name)
    m=read(a.anchors/"eligible_rd_manifest.csv")
    m["stamp"]=times(m.stamp)
    m=m.sort_values("stamp").reset_index(drop=True)
    if len(m)!=289878 or m.pair_index.duplicated().any() or m.stamp.duplicated().any(): raise ValueError("Unexpected anchor timeline")
    z=read(a.alignment/"reference_anchor_alignment.csv")
    g=read(a.alignment/"reference_anchor_geometry.csv")
    if z.duplicated(["catalog","pair_index"]).any() or g.duplicated(["catalog","pair_index","id"]).any(): raise ValueError("Duplicate reference geometry")
    aligned={}
    for name in NAMES:
        if name in ("Identity","R1"):
            f=read(a.reconciled/(name.lower()+"_evaluation_frames.csv"))
            f["stamp"]=times(f.timestamp)
            f=f.merge(m[["stamp","pair_index"]].rename(columns={"pair_index":"global_pair_index"}),on="stamp",how="left",validate="many_to_one")
            if f.global_pair_index.isna().any() or f.duplicated(["reconciled_event_id","global_pair_index"]).any(): raise ValueError("Invalid detection frame identity "+name)
            f=f.rename(columns={"cpa_deg":"cpa","angular_width_deg":"width","front_rsun":"height"})
            geom={int(i):v[["cpa","width","height"]].to_numpy(float) for i,v in f.groupby("global_pair_index")}
            aligned[name]=[(geom.get(i,[]),"ELIGIBLE_RD") for i in m.pair_index]
        else:
            v=z[z.catalog.eq(name)].set_index("pair_index")
            if set(v.index)!=set(m.pair_index): raise ValueError("Reference timeline mismatch "+name)
            v=v.loc[m.pair_index]
            if not np.array_equal(times(v.anchor_stamp).to_numpy(),m.stamp.to_numpy()): raise ValueError("Reference timestamp mismatch "+name)
            geom={int(i):v[["cpa","width","height"]].to_numpy(float) for i,v in g[g.catalog.eq(name)].groupby("pair_index")}
            aligned[name]=[(geom.get(i,[]),pol) for i,pol in zip(m.pair_index,v.policy)]
            if any(len(rows)!=n or (pol=="UNKNOWN" and len(rows)) for (rows,pol),n in zip(aligned[name],v.events)): raise ValueError("Reference geometry count mismatch "+name)
    a.out.mkdir(parents=True,exist_ok=False)
    summaries=[]; annual=[]; monthly=[]; daily=[]; status_rows=[]
    dates=m.stamp.dt.strftime("%Y%m%d").to_numpy()
    ids=m.pair_index.to_numpy()
    def summarize(x,l,r,metric,scope,label):
        v=x[metric].dropna()
        return dict(catalog_a=l,catalog_b=r,metric="cactus_liftoff_angular_iou" if "CACTus" in (l,r) else metric,scope=scope,period=label,eligible_rows=len(x),scored_rows=len(v),scored_days=x.loc[v.index,"date"].nunique(),frame_weighted_mean=v.mean() if len(v) else np.nan,day_weighted_mean=x.groupby("date")[metric].mean().mean())
    first=True
    for l,r in itertools.combinations(NAMES,2):
        cactus="CACTus" in (l,r)
        rows=[]
        for i,((x,px),(y,py)) in enumerate(zip(aligned[l],aligned[r])):
            rec=dict(pair_index=ids[i],date=dates[i],catalog_a=l,catalog_b=r,events_a=len(x),events_b=len(y),policy_a=px,policy_b=py,metric_family="cactus_liftoff_proxy" if cactus else "observed_frame_proxy",angular_iou=np.nan,region_iou=np.nan)
            if "UNKNOWN" in (px,py): rec["status"]="UNKNOWN_OBSERVATION"
            elif not len(x) and not len(y): rec["status"]="BOTH_EMPTY"
            else:
                try:
                    score=global_score(x,y,2.7,15)
                    rec.update(status="SCORED",angular_iou=score["angular_iou"])
                    if not cactus: rec["region_iou"]=score["region_iou"]
                except ValueError as exc: rec.update(status="INVALID_ANGLE",reason=str(exc))
            rows.append(rec)
        df=pd.DataFrame(rows)
        if "reason" not in df: df["reason"]=""
        df.to_csv(a.out/"global_frame_scores.csv",index=False,mode="w" if first else "a",header=first)
        first=False
        for metric in (["angular_iou"] if cactus else ["angular_iou","region_iou"]):
            summaries.append(summarize(df,l,r,metric,"full","2007-2026"))
            for label,v in df.groupby(df.date.str[:4]): annual.append(summarize(v,l,r,metric,"year",label))
            for label,v in df.groupby(df.date.str[:6]): monthly.append(summarize(v,l,r,metric,"month",label))
            for label,v in df.groupby("date"): daily.append(summarize(v,l,r,metric,"day",label))
        for status,n in df.status.value_counts().items(): status_rows.append(dict(catalog_a=l,catalog_b=r,status=status,anchors=int(n)))
        print(l,r,df.status.value_counts().to_dict(),"angular mean",df.angular_iou.mean(),flush=True)
    for name,rows in [("period_frame_summary",summaries),("annual_frame_summary",annual),("monthly_frame_summary",monthly),("daily_frame_summary",daily),("pair_status_summary",status_rows)]:
        pd.DataFrame(rows).to_csv(a.out/(name+".csv"),index=False)
    (a.out/"provenance.json").write_text(json.dumps(dict(inputs=inputs,outputs={f.name:sha(f) for f in a.out.glob("*.csv")},policy="Legacy global_score sector union, 2.7–15 Rsun; common QC anchors; unknown and both-empty excluded; CACTus liftoff angular proxy only; no pixel ground truth; no upstream rerun."),indent=2)+"\n")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("P6-D2c COMPLETED",a.out)
if __name__=="__main__": main()
