"""P5-F3/F4: reconcile seven audited annual boundary lineages; retain source rows."""
import argparse
import json
import hashlib
from pathlib import Path
from cme_pipeline.core.stage_lineage import StageArtifacts
import numpy as np
import pandas as pd

MERGES=[
 (2013,"FAM_T4540","FAM_T08"),(2013,"FAM_T4541","FAM_T09"),
 (2015,"FAM_T970","FAM_T05"),(2017,"FAM_T4527","FAM_T13"),
 (2021,"FAM_T4213","FAM_T02"),(2022,"FAM_T5125","FAM_T01"),
 (2024,"FAM_T4740","FAM_T01")]
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    return pd.read_csv(p,float_precision="round_trip")
def summarize(h, solar):
    h=h.copy()
    h["_time"]=pd.to_datetime(h.timestamp,utc=True,format="mixed")
    h=h.sort_values("_time",kind="stable")
    require(h._time.is_unique,"Duplicate merged history time")
    first,last=h._time.iloc[[0,-1]]
    peak=h.loc[h.segmented_pixels.idxmax()]
    sec=(h._time-first).dt.total_seconds().to_numpy()
    heights=h.front_rsun.to_numpy()*solar
    speed=r2=float("nan"); quality="INSUFFICIENT_FRAMES"
    if len(h)>=3:
        slope,intercept=np.polyfit(sec,heights,1)
        total=float(np.sum((heights-heights.mean())**2))
        r2=float(1-np.sum((heights-(slope*sec+intercept))**2)/total) if total>0 else float("nan")
        speed=float(slope)
        quality="EXPLORATORY" if speed>0 and np.isfinite(r2) and r2>=.5 else "LOW_CONFIDENCE"
    return dict(first_observed_time=first.isoformat(),last_observed_time=last.isoformat(),
        duration_min=(last-first).total_seconds()/60,n_observed_frames=len(h),
        total_mask_pixels=int(h.segmented_pixels.sum()),peak_mask_pixels=int(peak.segmented_pixels),
        peak_pair_index=int(peak.pair_index),peak_source_run_year=int(peak.run_year),
        cpa_deg=float(peak.cpa_deg),angular_width_deg=float(peak.angular_width_deg),
        max_front_rsun=float(h.front_rsun.max()),plane_of_sky_speed_km_s=speed,
        speed_fit_r2=r2,speed_fit_frames=len(h),speed_quality=quality)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--union",type=Path,required=True)
    p.add_argument("--ownership",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"Output exists")
    provenance=json.loads((a.union/"integrity_report.json").read_text())
    for name,digest in provenance["output_sha256"].items():
        require(sha(a.union/name)==digest,f"Union hash mismatch {name}")
    evidence=a.ownership/"catalog_linked_overlaps.csv"
    audit=read(evidence)
    for y,f,g in MERGES:
        v=audit[(audit.boundary_year==y+1)&(audit.prev_family==f)&(audit.next_family==g)]
        require(len(v)==1 and bool(v.reciprocal_unique_best.iloc[0]),f"Unverified merge {y} {f} {g}")
    require(int(audit.reciprocal_unique_best.sum())==len(MERGES),"Unexpected reciprocal count")
    outputs={}; maps=[]; changes=[]; dropped=[]; links=[]
    for method,expected in (("identity",25416),("r1",25470)):
        e=read(a.union/f"{method}_catalog.csv")
        f=read(a.union/f"{method}_evaluation_frames.csv")
        h=read(a.union/f"{method}_history_frames.csv")
        # Preserve original source keys, add separate reconciled identifiers.
        for t in (e,f,h):
            t["reconciled_event_id"]=t.global_event_id
            t["reconciled_lineage_key"]=t.lineage_key
        e["boundary_merged"]=False
        e["peak_source_run_year"]=e.run_year
        for y,old,new in MERGES:
            x=e[(e.run_year==y)&(e.family_id==old)]
            z=e[(e.run_year==y+1)&(e.family_id==new)]
            require(len(x)==len(z)==1,f"Missing endpoint {method} {y}")
            prev,nxt=x.iloc[0],z.iloc[0]
            ids=[prev.global_event_id,nxt.global_event_id]
            rid=f"E12_BOUNDARY_{y}_{method.upper()}_{old}_{new}"
            lineage=f"BOUNDARY:{y}:{old}:{new}"
            boundary=pd.Timestamp(f"{y+1}-01-01",tz="UTC")
            hp=h[h.global_event_id.eq(ids[0])]
            hn=h[h.global_event_id.eq(ids[1])]
            tp=pd.to_datetime(hp.timestamp,utc=True,format="mixed")
            tn=pd.to_datetime(hn.timestamp,utc=True,format="mixed")
            require(tp.lt(boundary).all(),"Previous history after boundary")
            # Annual evaluation ownership takes precedence. Preserve next warmup
            # only in audit, not the reconciled history, including unmatched rows.
            discarded=hn[tn.lt(boundary)].copy()
            discarded["present_in_previous_history"]=tn[tn.lt(boundary)].isin(tp).to_numpy()
            discarded["reconciled_event_id"]=rid
            dropped.append(discarded)
            nh=pd.concat([hp,hn[tn.ge(boundary)]],ignore_index=True)
            ef=f[f.global_event_id.isin(ids)]
            require(pd.to_datetime(ef.timestamp,utc=True,format="mixed").is_unique,"Duplicate evaluation time")
            require(len(ef)==int(prev.evaluation_frames+nxt.evaluation_frames),"Evaluation frame count mismatch")
            solar=[]
            for yr in (y,y+1):
                artifacts=StageArtifacts(a.runs/f"e12_{yr}_{method}_002","catalog")
                cfg=artifacts.config_snapshot()
                solar.append(float((cfg.get("catalog") or {}).get("solar_radius_km",695700.0)))
            require(solar[0]==solar[1],"Solar radius constants differ")
            metrics=summarize(nh,solar[0])
            idx=x.index[0]
            for key,val in metrics.items(): e.loc[idx,key]=val
            e.loc[idx,"evaluation_frames"]=len(ef)
            e.loc[idx,"boundary_merged"]=True
            e.loc[idx,"reconciled_event_id"]=rid
            e.loc[idx,"reconciled_lineage_key"]=lineage
            for key in ("last_mask_after_evaluation","track_touches_last_usable","potential_right_censoring"):
                e.loc[idx,key]=nxt[key]
            e=e.drop(z.index)
            for t in (f,h):
                sel=t.global_event_id.isin(ids)
                t.loc[sel,"reconciled_event_id"]=rid
                t.loc[sel,"reconciled_lineage_key"]=lineage
            h=h.drop(h.index[h.global_event_id.eq(ids[1]) & pd.to_datetime(h.timestamp,utc=True,format="mixed").lt(boundary)])
            for src in (prev,nxt):
                maps.append(dict(method=method,source_global_event_id=src.global_event_id,source_lineage_key=src.lineage_key,reconciled_event_id=rid,reconciled_lineage_key=lineage))
            changes.append(dict(method=method,boundary_year=y+1,reconciled_event_id=rid,prev_event_id=ids[0],next_event_id=ids[1],discarded_warmup=len(discarded),warmup_only=int((~discarded.present_in_previous_history).sum()),**metrics))
        require(len(e)==expected and e.reconciled_event_id.is_unique and e.reconciled_lineage_key.is_unique,"Reconciled event count/key mismatch")
        require(len(f)==(230979 if method=="identity" else 249504),"Evaluation row loss")
        require(set(e.reconciled_event_id)==set(f.reconciled_event_id)==set(h.reconciled_event_id),"Foreign key mismatch")
        require(not h.duplicated(["reconciled_event_id","timestamp"]).any(),"Duplicate history key")
        require(e.reconciled_event_id.map(h.groupby("reconciled_event_id").size()).eq(e.n_observed_frames).all(),"History count mismatch")
        require(e.reconciled_event_id.map(h.groupby("reconciled_event_id").segmented_pixels.sum()).eq(e.total_mask_pixels).all(),"Pixel count mismatch")
        for name,t in (("catalog",e),("evaluation_frames",f),("history_frames",h)):
            outputs[f"{method}_{name}.csv"]=t
    l=outputs["identity_catalog.csv"]; r=outputs["r1_catalog.csv"]
    cols=["reconciled_lineage_key","reconciled_event_id"]
    paired=l[cols].merge(r[cols],on="reconciled_lineage_key",how="outer",suffixes=("_identity","_r1"),indicator=True,validate="one_to_one")
    require(int((paired._merge=="both").sum())==25416 and int((paired._merge=="right_only").sum())==54 and not (paired._merge=="left_only").any(),"Lineage reconciliation mismatch")
    outputs["event_lineage_map.csv"]=paired
    outputs["boundary_merge_map.csv"]=pd.DataFrame(maps)
    outputs["boundary_metrics.csv"]=pd.DataFrame(changes)
    outputs["discarded_next_warmup.csv"]=pd.concat(dropped,ignore_index=True)
    a.out.mkdir(parents=True,exist_ok=False)
    for name,t in outputs.items(): t.to_csv(a.out/name,index=False)
    report=dict(status="COMPLETED",policy="seven explicit ownership-based merges; previous history plus next evaluation; source keys retained; warmup-only differences audited; not continuous replay",source_union_report_sha256=sha(a.union/"integrity_report.json"),ownership_sha256=sha(evidence),rows={k:len(v) for k,v in outputs.items()},output_sha256={k:sha(a.out/k) for k in outputs})
    (a.out/"integrity_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["rows"],indent=2))
    print(outputs["boundary_metrics.csv"][["method","boundary_year","n_observed_frames","discarded_warmup","warmup_only","plane_of_sky_speed_km_s","speed_quality"]].to_string(index=False))
    print("P5-F3/F4 COMPLETED",a.out)
if __name__=="__main__":
    main()
