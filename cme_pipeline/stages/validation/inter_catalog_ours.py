"""Compare immutable daily Stage 08 catalogs to external events using shared matching."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_agreement import compare,compare_pa
from cme_pipeline.stages.validation.validate_cactus import sector,merge_intervals
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import align,spatial_score,seeds_frames,convert_height_origin,valid_rows
from cme_pipeline.stages.validation.inter_catalog_agreement import recover_mvcc
from cme_pipeline.core.run_layout import verify_stage

def own_events(frames):
    out=[]
    for ident,g in frames.groupby("event_id",sort=True):
        g=g.sort_values("stamp")
        out.append(dict(id=str(ident),start=g.stamp.iloc[0],end=g.stamp.iloc[-1],
            pa=float(g.cpa_deg.iloc[0]),intervals=merge_intervals([v for r in g.itertuples() for v in sector(r.cpa_deg,r.angular_width_deg)]),frames=len(g)))
    return out

def external_events(path,days):
    import ast
    x=pd.read_csv(path);out=[]
    for r in x.itertuples():
        start=pd.Timestamp(r.start)
        if start.strftime("%Y%m%d") not in days:continue
        values=ast.literal_eval(r.pa_values) if pd.notna(r.pa_values) else (float(r.pa),)
        out.append(dict(id=str(r.id),start=start,end=pd.Timestamp(r.end),pa=float(r.pa),pa_values=values,intervals=json.loads(r.intervals) if pd.notna(r.intervals) else None,frames=int(r.frames)))
    return out

def read_legacy(run,day):
    """Explicit legacy input; validate saved catalog against observation manifest."""
    from datetime import datetime
    if datetime.strptime(day,"%Y%m%d").strftime("%Y%m%d")!=day:raise ValueError("Invalid target date")
    paths=[run/"tables/cme_frame_measurements.csv",run/"tables/cme_event_catalog.csv",
           run/"acquisition/preprocessed/01_rd_manifest.csv"]
    x,e,m=[pd.read_csv(p) for p in paths]
    x["stamp"]=pd.to_datetime(x.timestamp,utc=True,format="ISO8601")
    m["stamp"]=pd.to_datetime(m.end_time,utc=True,format="ISO8601")
    if m.pair_index.duplicated().any() or e.event_id.duplicated().any() or x.duplicated(["event_id","pair_index"]).any():
        raise ValueError("Duplicate legacy identity")
    if day not in set(m.stamp.dt.strftime("%Y%m%d")):raise ValueError("Target date absent from observations")
    j=x.merge(m[["pair_index","stamp"]],on="pair_index",how="left",suffixes=("","_manifest"),validate="many_to_one")
    if j.stamp_manifest.isna().any() or not j.stamp.eq(j.stamp_manifest).all():raise ValueError("Legacy timestamps disagree with manifest")
    if set(x.event_id)!=set(e.event_id):raise ValueError("Legacy event identities disagree")
    for r in e.itertuples():
        g=x[x.event_id.eq(r.event_id)]
        if len(g)!=int(r.n_observed_frames) or not g.family_id.eq(r.family_id).all() or g.segmented_pixels.sum()!=r.total_mask_pixels:
            raise ValueError("Legacy event counts disagree with frames")
        if g.stamp.min()!=pd.Timestamp(r.first_observed_time) or g.stamp.max()!=pd.Timestamp(r.last_observed_time):
            raise ValueError("Legacy event times disagree")
    return x,paths

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--catalog-run",type=Path,nargs="+")
    inputs.add_argument("--legacy-run",type=Path)
    p.add_argument("--legacy-date",help="Explicit target UTC date YYYYMMDD for legacy input")
    p.add_argument("--agreement-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--event-tolerance-min",type=float,default=120)
    p.add_argument("--min-angular-iou",type=float,default=.3)
    p.add_argument("--max-pa-deg",type=float,default=30)
    p.add_argument("--frame-tolerance-sec",type=float,default=60)
    p.add_argument("--rmin",type=float,default=2.7)
    p.add_argument("--rmax",type=float,default=15)
    p.add_argument("--seeds-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--mvcc-height-origin",choices=["center","surface"],required=True)
    a=p.parse_args(argv)
    if not 0<=a.rmin<a.rmax or a.frame_tolerance_sec<0:p.error("Invalid geometry or time tolerance")
    frames=[];days=set();sources={}
    if bool(a.legacy_run)!=bool(a.legacy_date):p.error("--legacy-run and --legacy-date must be supplied together")
    for run in ([a.legacy_run] if a.legacy_run else a.catalog_run):
        if a.legacy_run:
            day=a.legacy_date
            x,paths=read_legacy(run,day)
        else:
            meta=verify_stage(run,"catalog")
            config=json.loads((run/"config_snapshot.json").read_text())
            day=str(config["experiment"]["date"])
            path=run/meta["outputs"]["height_time"]["path"]
            x=pd.read_csv(path)
            paths=[path,run/"config_snapshot.json"]
            x["stamp"]=pd.to_datetime(x.timestamp,utc=True,format="ISO8601")
        if day in days:raise ValueError("Duplicate daily run")
        days.add(day)
        # Only events first observed on the declared target date; warmup is not evaluation.
        first=x.groupby("event_id").stamp.transform("min")
        x=x[first.dt.strftime("%Y%m%d").eq(day)].copy()
        x["event_id"]=day+":"+x.event_id.astype(str)
        if x.duplicated(["event_id","stamp"]).any():raise ValueError("Duplicate own frame")
        if not np.isfinite(x[["cpa_deg","angular_width_deg","front_rsun"]].to_numpy(float)).all():raise ValueError("Invalid own geometry")
        frames.append(x)
        for path in paths:sources[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
    own=pd.concat(frames,ignore_index=True)
    inventory=pd.read_csv(a.agreement_run/"availability.csv",dtype={"date":str})
    method=json.loads((a.agreement_run/"method.json").read_text())
    if method.get("mvcc_angular_only"):raise ValueError("Use strict reference run")
    summaries=[];pairs=[];pa_pairs=[];spatial=[];spatial_events=[]
    for name in ("SEEDS","CACTus","MVCC","Gottingen"):
        common=days&set(inventory.loc[(inventory.catalog==name)&inventory.status.eq("AVAILABLE"),"date"])
        if not common:
            summaries.append(dict(catalog=name,metric="angular",status="NO_COMMON_COVERAGE"));continue
        aa=[e for e in own_events(own) if e["start"].strftime("%Y%m%d") in common]
        bb=external_events(a.agreement_run/(name.lower()+"_normalized_events.csv"),common)
        if name=="Gottingen":bb=[e for e in bb if len(e["pa_values"])==1]
        pp,sm=compare_pa(aa,bb,a.event_tolerance_min,a.max_pa_deg)
        pa_pairs.extend(dict(catalog=name,**r) for r in pp)
        summaries.append(dict(catalog=name,metric="time_pa",common_days=len(common),**sm))
        if name=="Gottingen":continue
        if any(e["intervals"] is None for e in bb):raise ValueError(f"Missing angular intervals for {name}")
        pp,sm=compare(aa,bb,a.event_tolerance_min,a.min_angular_iou)
        pairs.extend(dict(catalog=name,**r) for r in pp)
        summaries.append(dict(catalog=name,metric="angular",common_days=len(common),**sm))
        if name=="CACTus":continue
        ref=[]
        for day in sorted(common):
            if name=="SEEDS":
                path=a.cache_root/"seeds"/day/"seeds_frames.csv"
                ref.append(seeds_frames(path))
            else:
                if method.get("mvcc_raw_recovery"):
                    x,_=recover_mvcc(a.cache_root/"mvcc"/"raw"/day[:6],day)
                else:x=pd.read_csv(a.cache_root/"mvcc"/"normalized"/day/"mvcc_frames.csv")
                ref.append(x.assign(id=x.catalog_event_id.astype(str),stamp=pd.to_datetime(x.timestamp_utc,utc=True,format="ISO8601"),cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun))
        ref=convert_height_origin(pd.concat(ref,ignore_index=True),a.seeds_height_origin if name=="SEEDS" else a.mvcc_height_origin)
        for r in pp:
            if not r["matched"]:continue
            x=own[own.event_id.eq(r["event_a"])].sort_values("stamp").reset_index(drop=True)
            y=ref[ref.id.eq(r["event_b"])].sort_values("stamp").reset_index(drop=True)
            xx=convert_height_origin(x.assign(cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun),"center")
            vx,vy=valid_rows(xx),valid_rows(y)
            scores=[]
            aligned=align(xx,y,a.frame_tolerance_sec)
            for i,j,dt in aligned:
                u,v=xx.iloc[i],y.iloc[j]
                rec=dict(catalog=name,event_a=r["event_a"],event_b=r["event_b"],stamp_a=str(u.stamp),stamp_b=str(v.stamp),pair_index=int(u.pair_index),delta_sec=dt,family_id=u.family_id,cpa_a=u.cpa,width_a=u.width,height_a=u.height,cpa_b=v.cpa,width_b=v.width,height_b=v.height)
                if not vx.iloc[i] or not vy.iloc[j]:
                    spatial.append(dict(rec,status="INVALID_GEOMETRY"));continue
                z=spatial_score((u.cpa,u.width,u.height),(v.cpa,v.width,v.height),a.rmin,a.rmax)
                status="SCORED" if np.isfinite(z["region_iou"]) else "EMPTY_COMMON_FOV"
                spatial.append(dict(rec,status=status,**z))
                if status=="SCORED":scores.append(z["region_iou"])
            spatial_events.append(dict(catalog=name,event_a=r["event_a"],event_b=r["event_b"],aligned=len(aligned),scored=len(scores),frames_a=len(x),frames_b=len(y),mean_region_iou=float(np.mean(scores)) if scores else np.nan))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows in [("agreement_summary",summaries),("event_pair_scores",pairs),("time_pa_pairs",pa_pairs),("spatial_frame_scores",spatial),("spatial_event_scores",spatial_events)]:
        pd.DataFrame(rows).to_csv(a.output/(name+".csv"),index=False)
    (a.output/"method.json").write_text(json.dumps(dict(days=sorted(days),sources=sources,reference_run=str(a.agreement_run.resolve()),input_mode="legacy_explicit_csv_checked" if a.legacy_run else "verified_stage08",parameters={k:str(v) for k,v in vars(a).items()},limitations="Target-date daily products only; no cross-day family stitching. Pairwise common available dates. Sector proxy, matched detected frames only; not actual mask IoU. Daily boundary truncation possible."),indent=2)+"\n")
    print(pd.DataFrame(summaries).to_string(index=False))
    if spatial_events:print(pd.DataFrame(spatial_events).groupby("catalog").mean_region_iou.agg(["count","mean"]).to_string())

if __name__=="__main__":main()
