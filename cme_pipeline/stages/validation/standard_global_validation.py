"""Opt-in Stage 09 global frame evaluation, independent of event matching."""
from __future__ import annotations
import json,itertools
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_global_frames import global_score,groups,anchor_reports,cactus_anchor_rows
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import seeds_frames,convert_height_origin

def settings_for(settings):
    v=settings.get("global_frames")
    if v is None:return None
    if not isinstance(v,dict) or set(v)-{"absence_policy","frame_tolerance_sec","rmin","rmax","seeds_height_origin","mvcc_height_origin"}:raise ValueError("Invalid validation.global_frames")
    x=dict(absence_policy="report-union",frame_tolerance_sec=60,rmin=2.7,rmax=15,seeds_height_origin="center",mvcc_height_origin="center")
    x.update(v)
    for k in ("frame_tolerance_sec","rmin","rmax"):x[k]=float(x[k])
    if not np.isfinite([x["frame_tolerance_sec"],x["rmin"],x["rmax"]]).all() or x["frame_tolerance_sec"]<0 or not 0<=x["rmin"]<x["rmax"]:raise ValueError("Invalid global frame geometry")
    if x["absence_policy"] not in ("report-union","verified-only") or any(x[k] not in ("center","surface") for k in ("seeds_height_origin","mvcc_height_origin")):raise ValueError("Invalid global frame policy")
    return x

def eligible_anchors(observations,date):
    need={"pair_index","end_time","usable_detection"}
    if not need.issubset(observations):raise ValueError("Global validation requires eligible detection manifest")
    m=observations.copy()
    m["stamp"]=pd.to_datetime(m.end_time,utc=True,format="ISO8601")
    if m.pair_index.duplicated().any() or m.stamp.duplicated().any() or m.stamp.isna().any():raise ValueError("Invalid observation identity")
    flags=m.usable_detection.astype(str).str.lower()
    if not flags.isin(["true","false"]).all():raise ValueError("Invalid usable_detection")
    m=m.loc[flags.eq("true")&m.stamp.dt.strftime("%Y%m%d").eq(date)].sort_values("stamp")
    return m[["pair_index","stamp"]]

def evaluate_global(raw,observations,paths_by_name,date,settings):
    a=settings_for(settings)
    m=eligible_anchors(observations,date)
    anchors=list(m.stamp)
    own=raw.assign(stamp=pd.to_datetime(raw.timestamp,utc=True,format="ISO8601"),cpa=raw.cpa_deg,width=raw.angular_width_deg,height=raw.front_rsun)
    own=groups(own)
    aligned={"Ours":[dict(rows=own.get(t,[]),policy="ELIGIBLE_RD",stamp=t,delta_sec=0.) for t in anchors]}
    for name,paths in paths_by_name.items():
        if name=="CACTus":
            x=pd.read_csv(paths["cactus_events_csv"])
            z=cactus_anchor_rows(x,anchors,a["frame_tolerance_sec"])
            aligned[name]=[dict(rows=z[t],policy="LIFTOFF_WINDOW_PROXY",stamp=None,delta_sec=None) for t in anchors]
            continue
        if name=="SEEDS":x=seeds_frames(paths["seeds_frames_csv"])
        else:
            x=pd.read_csv(paths["mvcc_frames_csv"])
            x=x.assign(stamp=pd.to_datetime(x.timestamp_utc,utc=True,format="ISO8601"),cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun)
        x=convert_height_origin(x,a[name.lower()+"_height_origin"])
        aligned[name]=anchor_reports(anchors,x,a["frame_tolerance_sec"],assume_absence=a["absence_policy"]=="report-union")
    return score_aligned(m, aligned, a)

def score_aligned(m, aligned, a):
    """Shared scoring of already aligned catalogs on a fixed RD timeline."""
    anchors=list(m.stamp)
    rows=[];summaries=[]
    for l,r in itertools.combinations(aligned,2):
        pair=[]
        cactus="CACTus" in (l,r)
        for i,t in enumerate(anchors):
            x,y=aligned[l][i],aligned[r][i]
            rec=dict(pair_index=int(m.pair_index.iloc[i]),anchor_stamp=str(t),catalog_a=l,catalog_b=r,events_a=len(x["rows"]),events_b=len(y["rows"]),policy_a=x["policy"],policy_b=y["policy"],stamp_a=str(x["stamp"]) if x["stamp"] is not None else None,stamp_b=str(y["stamp"]) if y["stamp"] is not None else None,metric_family="cactus_liftoff_proxy" if cactus else "observed_frame_proxy")
            if "UNKNOWN" in (x["policy"],y["policy"]):rec["status"]="UNKNOWN_OBSERVATION"
            elif not len(x["rows"]) and not len(y["rows"]):rec["status"]="BOTH_EMPTY"
            else:
                try:
                    z=global_score(x["rows"],y["rows"],a["rmin"],a["rmax"])
                    rec.update(status="SCORED",angular_iou=z["angular_iou"])
                    if not cactus:rec["region_iou"]=z["region_iou"]
                except ValueError as exc:rec.update(status="INVALID_ANGLE",reason=str(exc))
            pair.append(rec)
        rows.extend(pair);df=pd.DataFrame(pair)
        rec=dict(catalog_a=l,catalog_b=r,anchors=len(anchors),status_counts=df.status.value_counts().to_dict() if len(df) else {})
        for k in (["angular_iou"] if cactus else ["angular_iou","region_iou"]):
            v=df[k].dropna() if k in df else pd.Series(dtype=float)
            rec["mean_"+k]=float(v.mean()) if len(v) else None
            rec["n_"+k]=len(v)
        summaries.append(rec)
    columns = ["pair_index", "anchor_stamp", "catalog_a", "catalog_b", "events_a",
               "events_b", "policy_a", "policy_b", "stamp_a", "stamp_b",
               "metric_family", "status", "angular_iou", "region_iou", "reason"]
    return pd.DataFrame(rows, columns=None if rows else columns),dict(settings=a,anchors=len(anchors),results=summaries,limitations="Daily supplied reference scope only; cross-day coverage not guaranteed. CACTus liftoff proxy, not visibility. Report-union assumes missing report is empty. No mask ground truth. Existing event metrics unchanged.")
