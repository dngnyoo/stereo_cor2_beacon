"""Frame-global angular and sector envelope agreement without event matching."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import align,seeds_frames,convert_height_origin
from cme_pipeline.stages.validation.inter_catalog_agreement import recover_mvcc
from cme_pipeline.stages.validation.inter_catalog_ours import read_legacy
from cme_pipeline.stages.validation.validate_cactus import sector

def global_score(a,b,rmin,rmax):
    """Exact integration over all sector endpoints; overlapping events counted once."""
    def parts(rows):
        out=[]
        for c,w,h in rows:
            if not np.isfinite([c,w]).all() or not 0<=c<=360 or not 0<w<=360:
                raise ValueError("Invalid angular geometry")
            out.extend((lo,hi,h) for lo,hi in sector(c,w))
        return out
    a,b=parts(a),parts(b)
    edges=sorted({0.,360.,*(v for lo,hi,h in a+b for v in (lo,hi))})
    ai=au=ri=ru=area_a=area_b=0.
    heights_valid=all(np.isfinite(h) and h>0 for lo,hi,h in a+b)
    for lo,hi in zip(edges,edges[1:]):
        mid=(lo+hi)/2; d=hi-lo
        x=[h for l,u,h in a if l<=mid<u];y=[h for l,u,h in b if l<=mid<u]
        ai+=d*bool(x and y);au+=d*bool(x or y)
        if heights_valid:
            def area(z):
                return (np.clip(max(z),rmin,rmax)**2-rmin**2)*np.deg2rad(d)/2 if z else 0.
            aa,bb=area(x),area(y)
            area_a+=aa;area_b+=bb;ri+=min(aa,bb);ru+=max(aa,bb)
    return dict(angular_iou=ai/au if au else np.nan,angular_intersection_deg=ai,angular_union_deg=au,
        region_iou=ri/ru if heights_valid and ru else np.nan,
        region_intersection=ri if heights_valid else np.nan,region_union=ru if heights_valid else np.nan,
        area_a=area_a if heights_valid else np.nan,area_b=area_b if heights_valid else np.nan,
        region_status="SCORED" if heights_valid and ru else ("EMPTY_FOV" if heights_valid else "INVALID_HEIGHT"))

def groups(x):
    return {t:g[["cpa","width","height"]].to_numpy(float) for t,g in x.groupby("stamp")}

def evaluate(left,right,obs,tol,rmin,rmax,days,*,assume_catalog_absence=False,right_obs=None):
    """Union of detections on aligned observations; optional report-absence proxy."""
    from bisect import bisect_left
    l,r=groups(left),groups(right)
    def timeline(values):
        return pd.DataFrame({"stamp":[t for t in sorted(values) if t.strftime("%Y%m%d") in days]})
    lt=timeline(obs if obs is not None else l)
    rt=timeline(right_obs if right_obs is not None else r)
    matched=align(lt,rt,tol)
    la,ra=list(lt.stamp),list(rt.stamp)
    def nearby(t,values):
        i=bisect_left(values,t)
        return any(abs((t-values[j]).total_seconds())<=tol for j in (i-1,i) if 0<=j<len(values))
    out=[]
    def score(t,u,x,y,policy,dt=None):
        rec=dict(stamp_a=str(t) if t is not None else None,stamp_b=str(u) if u is not None else None,
                 delta_sec=dt,events_a=len(x),events_b=len(y),observation_policy=policy)
        if not len(x) and not len(y):
            out.append(dict(rec,status="BOTH_EMPTY"));return
        try:
            z=global_score(x,y,rmin,rmax)
            out.append(dict(rec,status="SCORED",**z))
        except ValueError as exc:out.append(dict(rec,status="INVALID_ANGLE",reason=str(exc)))
    for i,j,dt in matched:
        t,u=lt.stamp.iloc[i],rt.stamp.iloc[j]
        score(t,u,l.get(t,[]),r.get(u,[]),"ALIGNED_TIMESTAMPS",dt)
    used={j for i,j,dt in matched}
    for j,t in enumerate(rt.stamp):
        if j in used:continue
        if assume_catalog_absence and obs is None and len(r.get(t,[])) and not nearby(t,la):
            score(None,t,[],r[t],"ASSUMED_A_REPORT_ABSENT")
        else:out.append(dict(stamp_b=str(t),events_b=len(r.get(t,[])),status="NO_ALIGNED_OBSERVATION"))
    used_left={i for i,j,dt in matched}
    for i,t in enumerate(lt.stamp):
        if i in used_left:continue
        if assume_catalog_absence and right_obs is None and len(l.get(t,[])) and not nearby(t,ra):
            score(t,None,l[t],[],"ASSUMED_B_REPORT_ABSENT")
        else:out.append(dict(stamp_a=str(t),events_a=len(l.get(t,[])),status="REFERENCE_OBSERVATION_UNKNOWN"))
    return out

def anchor_reports(anchors,table,tol,*,observations=None,assume_absence=True):
    """Map catalog timestamps once to the common RD timeline, never reuse a report."""
    from bisect import bisect_left
    reports=groups(table)
    stamps=sorted(observations if observations is not None else reports)
    left=pd.DataFrame({"stamp":anchors});right=pd.DataFrame({"stamp":stamps})
    matches={i:(j,dt) for i,j,dt in align(left,right,tol)}
    out=[]
    for i,t in enumerate(anchors):
        if i in matches:
            j,dt=matches[i];u=stamps[j]
            out.append(dict(stamp=u,delta_sec=dt,rows=reports.get(u,[]),policy="ALIGNED"))
        else:
            k=bisect_left(stamps,t)
            nearby=any(abs((t-stamps[j]).total_seconds())<=tol for j in (k-1,k) if 0<=j<len(stamps))
            policy="ASSUMED_REPORT_ABSENT" if observations is None and assume_absence and not nearby else "UNKNOWN"
            out.append(dict(stamp=None,delta_sec=None,rows=[],policy=policy))
    return out

def common_anchor_scores(tables,anchors,tol,rmin,rmax,*,timelines=None,assume_absence=True):
    """All three comparisons share one fixed eligible RD sampling grid."""
    timelines=timelines or {}
    anchors=sorted(anchors)
    own=groups(tables["Ours"])
    aligned={"Ours":[dict(stamp=t,delta_sec=0.,rows=own.get(t,[]),policy="ELIGIBLE_RD") for t in anchors]}
    for name in ("SEEDS","MVCC"):
        aligned[name]=anchor_reports(anchors,tables[name],tol,observations=timelines.get(name),assume_absence=assume_absence)
    rows=[]
    for i,t in enumerate(anchors):
        for a,b in (("SEEDS","MVCC"),("Ours","SEEDS"),("Ours","MVCC")):
            x,y=aligned[a][i],aligned[b][i]
            row=dict(anchor_stamp=str(t),catalog_a=a,catalog_b=b,
                stamp_a=str(x["stamp"]) if x["stamp"] is not None else None,
                stamp_b=str(y["stamp"]) if y["stamp"] is not None else None,
                delta_a_sec=x["delta_sec"],delta_b_sec=y["delta_sec"],
                policy_a=x["policy"],policy_b=y["policy"],events_a=len(x["rows"]),events_b=len(y["rows"]))
            if "UNKNOWN" in (x["policy"],y["policy"]):row["status"]="UNKNOWN_OBSERVATION"
            elif not len(x["rows"]) and not len(y["rows"]):row["status"]="BOTH_EMPTY"
            else:
                try:row.update(status="SCORED",**global_score(x["rows"],y["rows"],rmin,rmax))
                except ValueError as exc:row.update(status="INVALID_ANGLE",reason=str(exc))
            rows.append(row)
    return rows

def cactus_anchor_rows(events,anchors,tol=0):
    """Closed reported liftoff interval, NOT a visibility interval."""
    x=events[events.event_type.eq("CME")].copy()
    x["start"]=pd.to_datetime(x.onset_utc,utc=True,format="ISO8601")
    d=pd.to_numeric(x.liftoff_duration_hours)
    if x.start.isna().any() or not np.isfinite(d).all() or (d<0).any():raise ValueError("Invalid CACTus liftoff interval")
    x["end"]=x.start+pd.to_timedelta(d,unit="h")
    pad=pd.Timedelta(seconds=tol)
    return {t:x.loc[(x.start<=t+pad)&(x.end>=t-pad),["cpa_deg","angular_width_deg"]].assign(height=np.nan).to_numpy(float) for t in anchors}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agreement-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--include-cactus",action="store_true",help="Separate liftoff-window angular proxy on common RD anchors")
    p.add_argument("--common-rd",action="store_true",help="Also score all three pairs on the same eligible RD timeline")
    p.add_argument("--legacy-run",type=Path)
    p.add_argument("--date",help="Restrict evaluation to YYYYMMDD")
    p.add_argument("--eligible-pairs-csv",type=Path,help="Explicit verified eligible RD pair_index list, required with legacy run")
    p.add_argument("--absence-policy",choices=["report-union","verified-only"],default="report-union",help="Report-union treats unreported events on available dates as empty, not verified negatives")
    p.add_argument("--seeds-observations-csv",type=Path,help="Independent eligible UTC timestamp list (stamp column)")
    p.add_argument("--mvcc-observations-csv",type=Path,help="Independent eligible UTC timestamp list (stamp column)")
    p.add_argument("--frame-tolerance-sec",type=float,default=60)
    p.add_argument("--rmin",type=float,default=2.7)
    p.add_argument("--rmax",type=float,default=15)
    p.add_argument("--seeds-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--mvcc-height-origin",choices=["center","surface"],required=True)
    a=p.parse_args(argv)
    if not np.isfinite([a.rmin,a.rmax,a.frame_tolerance_sec]).all() or not 0<=a.rmin<a.rmax or a.frame_tolerance_sec<0:p.error("Invalid settings")
    if a.legacy_run and not(a.date and a.eligible_pairs_csv):p.error("Legacy requires target date and verified eligible pair list")
    if a.include_cactus and not a.common_rd:p.error("--include-cactus requires --common-rd")
    if a.common_rd and not a.legacy_run:p.error("--common-rd requires --legacy-run")
    inv=pd.read_csv(a.agreement_run/"availability.csv",dtype={"date":str})
    method=json.loads((a.agreement_run/"method.json").read_text())
    if method.get("mvcc_angular_only"):p.error("Use strict reference run")
    available={n:set(inv.loc[inv.catalog.eq(n)&inv.status.eq("AVAILABLE"),"date"]) for n in ("SEEDS","MVCC")}
    tables={};sources={}
    def record(path):
        sources[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (a.agreement_run/"availability.csv",a.agreement_run/"method.json"):record(path)
    for n in available:
        rows=[]
        # Read neighboring available days as well, so events spanning midnight survive.
        for day in sorted(available[n]):
            if a.date and abs((pd.Timestamp(day)-pd.Timestamp(a.date)).days)>1:continue
            if n=="SEEDS":
                path=a.cache_root/"seeds"/day/"seeds_frames.csv";record(path);x=seeds_frames(path)
            else:
                if method.get("mvcc_raw_recovery"):
                    raw=a.cache_root/"mvcc"/"raw"/day[:6]
                    x,_=recover_mvcc(raw,day)
                    from cme_pipeline.stages.validation.parse_mvcc import daily_events,safe_name
                    monthly=raw/"monthly.json";record(monthly)
                    for row in daily_events(json.loads(monthly.read_text()),day):
                        if row["measurement_status"]=="CORSET" and row["dataPath"]:
                            path=raw/safe_name(row["txtFile"])
                            if path.is_file():record(path)
                else:
                    path=a.cache_root/"mvcc"/"normalized"/day/"mvcc_frames.csv";record(path);x=pd.read_csv(path)
                x=x.assign(id=x.catalog_event_id.astype(str),stamp=pd.to_datetime(x.timestamp_utc,utc=True,format="ISO8601"),cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun)
            rows.append(x)
        tables[n]=convert_height_origin(pd.concat(rows,ignore_index=True),a.seeds_height_origin if n=="SEEDS" else a.mvcc_height_origin) if rows else pd.DataFrame(columns=["stamp","cpa","width","height"])
    obs=None
    if a.legacy_run:
        x,paths=read_legacy(a.legacy_run,a.date)
        for path in paths:record(path)
        m=pd.read_csv(paths[-1]);m["stamp"]=pd.to_datetime(m.end_time,utc=True,format="ISO8601")
        allowed=pd.read_csv(a.eligible_pairs_csv).pair_index
        if allowed.duplicated().any() or not set(allowed).issubset(set(m.pair_index)):raise ValueError("Invalid eligible pair list")
        m=m[m.pair_index.isin(allowed)];obs=set(m.stamp)
        tables["Ours"]=convert_height_origin(x[x.pair_index.isin(allowed)].assign(cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun),"center")
        record(a.eligible_pairs_csv)
    timelines={}
    for name,path in (("SEEDS",a.seeds_observations_csv),("MVCC",a.mvcc_observations_csv)):
        if path:
            record(path)
            stamps=pd.to_datetime(pd.read_csv(path).stamp,utc=True,format="ISO8601")
            if stamps.isna().any() or stamps.duplicated().any():raise ValueError("Invalid observation timeline")
            timelines[name]=set(stamps)
            if not set(tables[name].stamp).issubset(timelines[name]):raise ValueError(f"{name} timeline missing reported timestamps")
    jobs=[("SEEDS","MVCC",timelines.get("SEEDS"),available["SEEDS"]&available["MVCC"])]
    if obs is not None:jobs.extend(("Ours",n,obs,available[n]) for n in ("SEEDS","MVCC"))
    results=[];summaries=[]
    for l,r,o,days in jobs:
        if a.date:days=days&{a.date}
        rows=evaluate(tables[l],tables[r],o,a.frame_tolerance_sec,a.rmin,a.rmax,days,assume_catalog_absence=a.absence_policy=="report-union",right_obs=timelines.get(r))
        results.extend(dict(catalog_a=l,catalog_b=r,**v) for v in rows)
        df=pd.DataFrame(rows);summary=dict(catalog_a=l,catalog_b=r,common_days=len(days),status_counts=df.status.value_counts().to_dict() if len(df) else {})
        for k in ("angular_iou","region_iou"):
            v=df[k].dropna() if k in df else pd.Series(dtype=float)
            summary["mean_"+k]=float(v.mean()) if len(v) else None
            summary["n_"+k]=len(v)
        summary["observation_policy_counts"]=df.observation_policy.value_counts().to_dict() if "observation_policy" in df else {}
        for k in ("angular_iou","region_iou"):
            v=df.loc[df.observation_policy.eq("ALIGNED_TIMESTAMPS"),k].dropna() if k in df and "observation_policy" in df else pd.Series(dtype=float)
            summary["aligned_only_mean_"+k]=float(v.mean()) if len(v) else None
        summaries.append(summary)
    a.output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(results).to_csv(a.output/"global_frame_scores.csv",index=False)
    (a.output/"summary.json").write_text(json.dumps(dict(results=summaries,sources=sources,parameters={k:str(v) for k,v in vars(a).items()},limitations="Report-union is a catalog reporting agreement proxy: absent report on available date is assumed empty, not verified observation. Explicit observation timelines override this assumption; unaligned known observations excluded. Both empty excluded. Sector envelope proxy; no mask ground truth."),indent=2,allow_nan=False)+"\n")
    print(json.dumps(summaries,indent=2))
    if a.common_rd:
        common=available["SEEDS"]&available["MVCC"]
        anchors=sorted(t for t in obs if t.strftime("%Y%m%d") in common and t.strftime("%Y%m%d")==a.date)
        if not anchors:raise ValueError("No common eligible RD anchors")
        rows=common_anchor_scores(tables,anchors,a.frame_tolerance_sec,a.rmin,a.rmax,timelines=timelines,assume_absence=a.absence_policy=="report-union")
        df=pd.DataFrame(rows)
        df.to_csv(a.output/"common_rd_frame_scores.csv",index=False)
        for name in ("SEEDS","MVCC"):
            table=tables[name]
            stamps=set(pd.to_datetime(pd.concat([df.loc[df.catalog_a.eq(name),"stamp_a"],df.loc[df.catalog_b.eq(name),"stamp_b"]]).dropna(),utc=True))
            table.loc[table.stamp.isin(stamps),["id","stamp","cpa","width","height"]].to_csv(a.output/(name.lower()+"_anchor_geometry.csv"),index=False)
        report=[]
        for (l,r),g in df.groupby(["catalog_a","catalog_b"]):
            rec=dict(catalog_a=l,catalog_b=r,anchors=len(g),status_counts=g.status.value_counts().to_dict())
            for k in ("angular_iou","region_iou"):
                v=g[k].dropna() if k in g else pd.Series(dtype=float)
                rec["mean_"+k]=float(v.mean()) if len(v) else None
                rec["n_"+k]=len(v)
                both=g.loc[g.events_a.gt(0)&g.events_b.gt(0),k].dropna() if k in g else pd.Series(dtype=float)
                rec["both_detected_mean_"+k]=float(both.mean()) if len(both) else None
            report.append(rec)
        (a.output/"common_rd_summary.json").write_text(json.dumps(dict(results=report,anchor_count=len(anchors),limitations="Common sampling grid, not necessarily identical nonempty denominators. Report absence assumption remains; sector proxies."),indent=2,allow_nan=False)+"\n")
        print("COMMON RD:",json.dumps(report,indent=2))
        if a.include_cactus:
            days=set(inv.loc[inv.catalog.eq("CACTus")&inv.status.eq("AVAILABLE"),"date"])
            if a.date not in days:raise ValueError("CACTus target date unavailable")
            cs=[]
            # Include all available onset dates to preserve liftoff intervals crossing midnight.
            for day in sorted(days):
                path=a.cache_root/"cactus"/"normalized"/day/"cactus_events.csv"
                record(path);cs.append(pd.read_csv(path))
            ce=pd.concat(cs,ignore_index=True)
            if ce.catalog_event_id.duplicated().any():raise ValueError("Duplicate CACTus event ID")
            ca=cactus_anchor_rows(ce,anchors,a.frame_tolerance_sec)
            data=[]
            for name in ("Ours","SEEDS","MVCC"):
                if name=="Ours":
                    own=groups(tables[name])
                    aligned=[dict(rows=own.get(t,[]),policy="ELIGIBLE_RD") for t in anchors]
                else:aligned=anchor_reports(anchors,tables[name],a.frame_tolerance_sec,observations=timelines.get(name),assume_absence=a.absence_policy=="report-union")
                for t,x in zip(anchors,aligned):
                    y=ca[t];row=dict(anchor_stamp=str(t),catalog_a=name,catalog_b="CACTus",events_a=len(x["rows"]),events_b=len(y),policy_a=x["policy"],policy_b="LIFTOFF_WINDOW_PROXY")
                    if x["policy"]=="UNKNOWN":row["status"]="UNKNOWN_OBSERVATION"
                    elif not len(x["rows"]) and not len(y):row["status"]="BOTH_EMPTY"
                    else:
                        try:row.update(status="SCORED",angular_iou=global_score(x["rows"],y,a.rmin,a.rmax)["angular_iou"])
                        except ValueError as exc:row.update(status="INVALID_ANGLE",reason=str(exc))
                    data.append(row)
            cd=pd.DataFrame(data);cd.to_csv(a.output/"cactus_liftoff_angular_scores.csv",index=False)
            cr=[]
            for name,g in cd.groupby("catalog_a"):
                v=g.angular_iou.dropna() if "angular_iou" in g else pd.Series(dtype=float)
                cr.append(dict(catalog_a=name,catalog_b="CACTus",anchors=len(g),mean_angular_iou=float(v.mean()) if len(v) else None,n=len(v),status_counts=g.status.value_counts().to_dict()))
            (a.output/"cactus_liftoff_summary.json").write_text(json.dumps(dict(results=cr,sources=sources,time_padding_sec=a.frame_tolerance_sec,limitations="Closed liftoff interval padded by timestamp tolerance; not actual visibility or frame detection accuracy. Missing report assumption."),indent=2,allow_nan=False)+"\n")
            print("CACTUS LIFTOFF:",json.dumps(cr,indent=2))

if __name__=="__main__":main()
