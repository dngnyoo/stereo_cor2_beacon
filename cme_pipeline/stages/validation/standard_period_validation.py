"""Aggregate verified daily Stage 09 runs; re-match events across the requested period."""
from __future__ import annotations
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.core.run_layout import verify_stage,_hash_file
from cme_pipeline.stages.validation.standard_time_pa_validation import NAMES,PAIR_COLUMNS,evaluate_time_pa
from cme_pipeline.stages.validation.inter_catalog_agreement import compare,compare_pa

def read_day(root):
    root=Path(root).resolve()
    meta=verify_stage(root,"validation")
    manifest=json.loads((root/"run_manifest.json").read_text())
    if manifest["stages"].get("validation")!="COMPLETED":
        raise ValueError("Incomplete validation run")
    if meta.get("implementation")!="external_catalogs:independent_angular_iou":
        raise ValueError("Expected standard external catalog validation")
    config=json.loads((root/"config_snapshot.json").read_text())
    day=str(config["experiment"]["date"])
    def artifact(key):
        return root/meta["outputs"][key]["path"]
    report=json.loads(artifact("evaluation_metrics").read_text())
    if report["date"]!=day:raise ValueError("Validation date mismatch")
    prov=manifest["input_provenance"]
    parent=Path(prov["input_run"]).resolve()
    cm=verify_stage(parent,"catalog")
    if cm["outputs"]!=prov["catalog_outputs"]:
        raise ValueError("Catalog parent changed")
    if str(Path(report["input_catalog_run"]).resolve())!=str(parent):
        raise ValueError("Catalog provenance mismatch")
    cconfig=json.loads((parent/"config_snapshot.json").read_text())
    if str(cconfig["experiment"]["date"])!=day:raise ValueError("Catalog date mismatch")
    raw=pd.read_csv(parent/cm["outputs"]["height_time"]["path"])
    paths={}
    for name,refs in prov["external_references"].items():
        for key,item in refs.items():
            file=Path(item["path"])
            if not file.is_file() or _hash_file(file)!=item["sha256"]:
                raise ValueError(f"External source changed: {file}")
        if name in ("SEEDS","MVCC","CACTus"):
            paths[name]={k:Path(v["path"]) for k,v in refs.items()}
    settings=config["validation"]
    if "event_time_pa" not in report:
        raise ValueError("Daily run must enable event_time_pa")
    # Use the original, hash-verified reference source rather than a new file.
    if "Gottingen" in prov["external_references"]:
        settings=dict(settings,event_time_pa=dict(settings["event_time_pa"],gottingen_csv=prov["external_references"]["Gottingen"]["gottingen_csv"]["path"]))
    else:
        settings=dict(settings,event_time_pa=dict(settings["event_time_pa"],gottingen_csv=None))
    *_,events=evaluate_time_pa(raw,paths,day,settings)
    # Own coverage requires at least one eligible RD observation, not merely a run.
    if report.get("global_frames",{}).get("anchors",0)==0:
        events.pop("Ours",None)
    for e in events.get("Ours",[]):e["id"]=day+":"+e["id"]
    tables={}
    for k in ("global_frame_scores","global_profile_scores"):
        if k in meta["outputs"]:
            file=artifact(k)
            try:tables[k]=pd.read_csv(file)
            except pd.errors.EmptyDataError:tables[k]=pd.DataFrame()
    policies={k:report[k]["settings"] for k in ("global_frames","global_profiles") if k in report}
    return day,events,tables,policies,dict(run=str(root),validation_outputs=meta["outputs"],catalog_outputs=cm["outputs"],external_references=prov["external_references"],config_sha256=_hash_file(root/"config_snapshot.json"),manifest_sha256=_hash_file(root/"run_manifest.json"))

def period_events(by_day,days,tolerance,max_pa,min_iou):
    summaries=[];pairs=[]
    for l,r in itertools.combinations(NAMES,2):
        common=[d for d in days if l in by_day.get(d,{}) and r in by_day.get(d,{})]
        def collect(name):
            out={}
            for d in common:
                for e in by_day[d][name]:
                    ident=e["id"]
                    if ident in out:raise ValueError(f"Duplicate period event {name}/{ident}")
                    out[ident]=e
            return list(out.values())
        a,b=collect(l),collect(r)
        modes=("strict_single_pa","multi_pa_sensitivity") if r=="Gottingen" else ("single_pa","angular")
        for mode in modes:
            rec=dict(catalog_a=l,catalog_b=r,pa_policy=mode,common_days=len(common),requested_days=len(days))
            if not common:
                summaries.append(dict(rec,status="NO_COMMON_COVERAGE"));continue
            bb=[e for e in b if len(e["pa_values"])==1] if mode=="strict_single_pa" else b
            if r=="Gottingen" and not bb:
                summaries.append(dict(rec,status="NO_EVALUABLE_REFERENCE",events_a=len(a),events_b=0,matched=0,agreement_dice=None));continue
            if mode=="angular":rr,sm=compare(a,bb,tolerance,min_iou)
            else:rr,sm=compare_pa(a,bb,tolerance,max_pa)
            summaries.append(dict(rec,status="SCORED" if a and bb else "NO_EVENTS",**sm))
            pairs.extend(dict(rec,**v) for v in rr)
    return summaries,pairs

def aggregate_frames(tables):
    pieces=[]
    for day,t in tables.items():
        for name,table in t.items():
            if table.empty:continue
            if name=="global_frame_scores":
                for metric in ("angular_iou","region_iou"):
                    if metric not in table:continue
                    x=table.copy()
                    if metric=="region_iou":x=x[x.metric_family!="cactus_liftoff_proxy"]
                    x["metric"]=np.where(x.metric_family.eq("cactus_liftoff_proxy"),"cactus_liftoff_angular_iou",metric)
                    x["value"]=x[metric];x["bin_deg"]=0
                    pieces.append(x.assign(date=day)[["date","pair_index","catalog_a","catalog_b","bin_deg","metric","status","value"]])
            else:
                from cme_pipeline.stages.validation.standard_profile_validation import METRICS
                for metric in METRICS:
                    if metric not in table:continue
                    x=table.assign(date=day,catalog_a="Ours",catalog_b="MVCC",metric=metric,value=table[metric])
                    pieces.append(x[["date","pair_index","catalog_a","catalog_b","bin_deg","metric","status","value"]])
    cols=["date","pair_index","catalog_a","catalog_b","bin_deg","metric","status","value"]
    long=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=cols)
    keys=["catalog_a","catalog_b","bin_deg","metric"]
    if long.duplicated(["date","pair_index",*keys]).any():raise ValueError("Duplicate frame metric")
    def summarize(x):
        rows=[]
        for key,g in x.groupby(keys):
            valid=g.dropna(subset=["value"])
            rows.append(dict(zip(keys,key),eligible_rows=len(g),scored_rows=len(valid),days_with_rows=g.date.nunique(),scored_days=valid.date.nunique(),
                frame_weighted_mean=valid.value.mean() if len(valid) else None,
                day_weighted_mean=valid.groupby("date").value.mean().mean() if len(valid) else None))
        return pd.DataFrame(rows,columns=[*keys,"eligible_rows","scored_rows","days_with_rows","scored_days","frame_weighted_mean","day_weighted_mean"])
    daily=[];monthly=[]
    for day,g in long.groupby("date"):daily.append(summarize(g).assign(date=day))
    for month,g in long.groupby(long.date.str[:6]):monthly.append(summarize(g).assign(month=month))
    period = summarize(long)
    daily_summary = pd.concat(daily, ignore_index=True) if daily else period.assign(date="")
    monthly_summary = pd.concat(monthly, ignore_index=True) if monthly else period.assign(month="")
    return long, period, daily_summary, monthly_summary

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",required=True);p.add_argument("--end",required=True)
    p.add_argument("--validation-run",type=Path,nargs="*",default=[])
    p.add_argument("--search-root",type=Path,nargs="*",default=[])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tolerance-min",type=float,default=120)
    p.add_argument("--max-pa-deg",type=float,default=30)
    p.add_argument("--min-angular-iou",type=float,default=.3)
    a=p.parse_args(argv)
    if not np.isfinite([a.tolerance_min,a.max_pa_deg,a.min_angular_iou]).all() or a.tolerance_min<=0 or not 0<a.max_pa_deg<=180 or not 0<a.min_angular_iou<=1:p.error("Invalid thresholds")
    start=pd.to_datetime(a.start,format="%Y%m%d");end=pd.to_datetime(a.end,format="%Y%m%d")
    days=[t.strftime("%Y%m%d") for t in pd.date_range(start,end)]
    if not days:p.error("Empty period")
    candidates=set(r.resolve() for r in a.validation_run)
    for root in a.search_root:
        for path in root.rglob("09_validation/metadata.json"):
            candidates.add(path.parent.parent.resolve())
    by_day={};tables={};sources={};policy={}
    for root in sorted(candidates):
        config=json.loads((root/"config_snapshot.json").read_text())
        if str(config["experiment"]["date"]) not in days:continue
        day,events,t,pol,src=read_day(root)
        if day in by_day:raise ValueError(f"Multiple daily runs for {day}; select explicitly")
        for k,v in pol.items():
            if k in policy and policy[k]!=v:raise ValueError(f"Inconsistent frame/profile policy: {day}/{k}")
            policy[k]=v
        by_day[day]=events;tables[day]=t;sources[day]=src
    if not by_day:raise ValueError("No verified daily runs in requested period")
    availability=[dict(date=d,catalog=n,status="AVAILABLE_SELECTED_EVENTS" if n=="Gottingen" and n in by_day.get(d,{}) else "AVAILABLE" if n in by_day.get(d,{}) else "UNAVAILABLE",events=len(by_day[d][n]) if n in by_day.get(d,{}) else None) for d in days for n in NAMES]
    sm,pp=period_events(by_day,days,a.tolerance_min,a.max_pa_deg,a.min_angular_iou)
    monthly=[];daily=[]
    for d in days:
        x,_=period_events(by_day,[d],a.tolerance_min,a.max_pa_deg,a.min_angular_iou)
        daily.extend(dict(date=d,**r) for r in x)
    for m in sorted({d[:6] for d in days}):
        x,_=period_events(by_day,[d for d in days if d.startswith(m)],a.tolerance_min,a.max_pa_deg,a.min_angular_iou)
        monthly.extend(dict(month=m,**r) for r in x)
    long,frame,dframe,mframe=aggregate_frames(tables)
    a.output.mkdir(parents=True,exist_ok=False)
    for name,table in dict(availability=pd.DataFrame(availability),period_event_summary=pd.DataFrame(sm),period_event_pairs=pd.DataFrame(pp),daily_event_summary=pd.DataFrame(daily),monthly_event_summary=pd.DataFrame(monthly),frame_scores_long=long,period_frame_summary=frame,daily_frame_summary=dframe,monthly_frame_summary=mframe).items():
        table.to_csv(a.output/(name+".csv"),index=False)
    (a.output/"method.json").write_text(json.dumps(dict(requested_days=days,verified_days=sorted(by_day),sources=sources,policies=policy,tolerance_min=a.tolerance_min,max_pa_deg=a.max_pa_deg,min_angular_iou=a.min_angular_iou,limitations="Independent period event matching across adjacent dates with pairwise common onset-day coverage. Daily own event IDs are namespaced, not stitched across midnight. Daily frame scores are reused, not re-aligned across midnight. Event counts and matched-only event means are distinct from frame/day-weighted means. Göttingen selected events only; no IoU. Monthly and daily event matches are independently recomputed, not additive."),indent=2,allow_nan=False)+"\n")
    print(pd.DataFrame(sm).to_string(index=False))

if __name__=="__main__":main()
