"""Frame-global angular and sector envelope agreement without event matching."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.inter_catalog_spatial_agreement import align,seeds_frames,convert_height_origin
from scripts.inter_catalog_agreement import recover_mvcc
from scripts.inter_catalog_ours import read_legacy
from scripts.validate_cactus import sector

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

def evaluate(left,right,obs,tol,rmin,rmax,days):
    """Reference-positive timeline; no assumption of catalog negative observations."""
    l,r=groups(left),groups(right)
    # For external/external, use observed positive timestamps on both sides only.
    # For Ours/external, left timeline is independently recorded eligible observations.
    lt=pd.DataFrame({"stamp":sorted(obs if obs is not None else l)})
    rt=pd.DataFrame({"stamp":sorted(r)})
    rt=rt.loc[rt.stamp.map(lambda t:t.strftime("%Y%m%d") in days).astype(bool)].reset_index(drop=True)
    lt=lt.loc[lt.stamp.map(lambda t:t.strftime("%Y%m%d") in days).astype(bool)].reset_index(drop=True)
    matched=align(lt,rt,tol)
    out=[]
    for i,j,dt in matched:
        t,u=lt.stamp.iloc[i],rt.stamp.iloc[j]
        x,y=l.get(t,[]),r[u]
        rec=dict(stamp_a=str(t),stamp_b=str(u),delta_sec=dt,events_a=len(x),events_b=len(y))
        try:out.append(dict(rec,status="SCORED",**global_score(x,y,rmin,rmax)))
        except ValueError as exc:out.append(dict(rec,status="INVALID_ANGLE",reason=str(exc)))
    used={j for i,j,dt in matched}
    for j,t in enumerate(rt.stamp):
        if j not in used:out.append(dict(stamp_b=str(t),events_b=len(r[t]),status="NO_ALIGNED_OBSERVATION"))
    used_left={i for i,j,dt in matched}
    for i,t in enumerate(lt.stamp):
        if i not in used_left:out.append(dict(stamp_a=str(t),events_a=len(l.get(t,[])),status="REFERENCE_OBSERVATION_UNKNOWN"))
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agreement-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--legacy-run",type=Path)
    p.add_argument("--date",help="Restrict evaluation to YYYYMMDD")
    p.add_argument("--eligible-pairs-csv",type=Path,help="Explicit verified eligible RD pair_index list, required with legacy run")
    p.add_argument("--frame-tolerance-sec",type=float,default=60)
    p.add_argument("--rmin",type=float,default=2.7)
    p.add_argument("--rmax",type=float,default=15)
    p.add_argument("--seeds-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--mvcc-height-origin",choices=["center","surface"],required=True)
    a=p.parse_args(argv)
    if not np.isfinite([a.rmin,a.rmax,a.frame_tolerance_sec]).all() or not 0<=a.rmin<a.rmax or a.frame_tolerance_sec<0:p.error("Invalid settings")
    if a.legacy_run and not(a.date and a.eligible_pairs_csv):p.error("Legacy requires target date and verified eligible pair list")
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
                    from scripts.parse_mvcc import daily_events,safe_name
                    monthly=raw/"monthly.json";record(monthly)
                    for row in daily_events(json.loads(monthly.read_text()),day):
                        if row["measurement_status"]=="CORSET" and row["dataPath"]:
                            path=raw/safe_name(row["txtFile"])
                            if path.is_file():record(path)
                else:
                    path=a.cache_root/"mvcc"/"normalized"/day/"mvcc_frames.csv";record(path);x=pd.read_csv(path)
                x=x.assign(id=x.catalog_event_id.astype(str),stamp=pd.to_datetime(x.timestamp_utc,utc=True),cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun)
            rows.append(x)
        tables[n]=convert_height_origin(pd.concat(rows,ignore_index=True),a.seeds_height_origin if n=="SEEDS" else a.mvcc_height_origin) if rows else pd.DataFrame(columns=["stamp","cpa","width","height"])
    obs=None
    if a.legacy_run:
        x,paths=read_legacy(a.legacy_run,a.date)
        for path in paths:record(path)
        m=pd.read_csv(paths[-1]);m["stamp"]=pd.to_datetime(m.end_time,utc=True)
        allowed=pd.read_csv(a.eligible_pairs_csv).pair_index
        if allowed.duplicated().any() or not set(allowed).issubset(set(m.pair_index)):raise ValueError("Invalid eligible pair list")
        m=m[m.pair_index.isin(allowed)];obs=set(m.stamp)
        tables["Ours"]=convert_height_origin(x[x.pair_index.isin(allowed)].assign(cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun),"center")
        record(a.eligible_pairs_csv)
    jobs=[("SEEDS","MVCC",None,available["SEEDS"]&available["MVCC"])]
    if obs is not None:jobs.extend(("Ours",n,obs,available[n]) for n in ("SEEDS","MVCC"))
    results=[];summaries=[]
    for l,r,o,days in jobs:
        if a.date:days=days&{a.date}
        rows=evaluate(tables[l],tables[r],o,a.frame_tolerance_sec,a.rmin,a.rmax,days)
        results.extend(dict(catalog_a=l,catalog_b=r,**v) for v in rows)
        df=pd.DataFrame(rows);summary=dict(catalog_a=l,catalog_b=r,common_days=len(days),status_counts=df.status.value_counts().to_dict() if len(df) else {})
        for k in ("angular_iou","region_iou"):
            v=df[k].dropna() if k in df else pd.Series(dtype=float)
            summary["mean_"+k]=float(v.mean()) if len(v) else None
            summary["n_"+k]=len(v)
        summaries.append(summary)
    a.output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(results).to_csv(a.output/"global_frame_scores.csv",index=False)
    (a.output/"summary.json").write_text(json.dumps(dict(results=summaries,sources=sources,parameters={k:str(v) for k,v in vars(a).items()},limitations="Reference-positive aligned frames only. External/external requires both positive timestamps; catalog absence is not verified negative. Ours empty eligible frame is zero when reference positive. Sector envelope proxy; no mask ground truth."),indent=2,allow_nan=False)+"\n")
    print(json.dumps(summaries,indent=2))

if __name__=="__main__":main()
