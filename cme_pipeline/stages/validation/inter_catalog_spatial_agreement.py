"""Post-hoc SEEDS–MVCC annular-sector envelope agreement (not mask ground truth)."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from cme_pipeline.stages.validation.validate_cactus import sector, merge_intervals
from cme_pipeline.stages.validation.inter_catalog_agreement import recover_mvcc

def spatial_score(a,b,rmin,rmax):
    """Exact projected area in solar-radius squared, on a shared annulus.
    a,b = (CPA degrees, width degrees, heliocentric front radius).
    """
    if not np.isfinite([*a,*b,rmin,rmax]).all() or not 0<=rmin<rmax:
        raise ValueError("Invalid geometry")
    for c,w,h in (a,b):
        if not 0<w<=360 or h<=0:raise ValueError("Invalid width or height")
    ia,ib=[merge_intervals(sector(c,w)) for c,w,h in (a,b)]
    overlap=sum(max(0,min(y,v)-max(x,u)) for x,y in ia for u,v in ib)
    ra,rb=[max(rmin,min(rmax,h)) for c,w,h in (a,b)]
    aa=np.deg2rad(sum(y-x for x,y in ia))*(ra**2-rmin**2)/2
    ab=np.deg2rad(sum(y-x for x,y in ib))*(rb**2-rmin**2)/2
    inter=np.deg2rad(overlap)*(min(ra,rb)**2-rmin**2)/2
    union=aa+ab-inter
    return dict(region_iou=inter/union if union>0 else np.nan,
                area_a=aa,area_b=ab,intersection=inter,union=union,
                coverage_a=inter/aa if aa>0 else np.nan,
                coverage_b=inter/ab if ab>0 else np.nan,
                radial_signed_b_minus_a=b[2]-a[2],radial_abs_error=abs(b[2]-a[2]),
                clipped_a=a[2]>rmax,clipped_b=b[2]>rmax)

def align(a,b,tolerance):
    """Maximum cardinality then minimum total absolute time offset; no reuse."""
    if a.empty or b.empty:return []
    # Explicit common unit: pandas can store timestamps in us, ms or ns.
    ta=a.stamp.to_numpy(dtype="datetime64[ns]")
    tb=b.stamp.to_numpy(dtype="datetime64[ns]")
    if np.isnat(ta).any() or np.isnat(tb).any():raise ValueError("Missing frame timestamp")
    delta=np.abs((ta[:,None]-tb[None,:])/np.timedelta64(1,"s"))
    ok=delta<=tolerance
    weight=np.where(ok,min(len(a),len(b))+1-delta/max(tolerance,1),0)
    rr,cc=linear_sum_assignment(-weight)
    return [(int(i),int(j),float(delta[i,j])) for i,j in zip(rr,cc) if ok[i,j]]

def seeds_frames(path):
    x=pd.read_csv(path)
    x=x.assign(id=x.parent_event_id.astype(str),
        stamp=pd.to_datetime(x.DATE.astype(str)+" "+x.TIME.astype(str),utc=True,format="ISO8601"),
        width=(pd.to_numeric(x.PAEND)-pd.to_numeric(x.PASTART))%360,
        height=pd.to_numeric(x.HMLEAD,errors="coerce"))
    return x.assign(cpa=(pd.to_numeric(x.PASTART)+x.width/2)%360)

def numeric_geometry(x):
    """Normalize numeric columns even when concatenated empty inputs use object dtype."""
    x=x.copy()
    for col in ("cpa","width","height"):
        x[col]=pd.to_numeric(x[col],errors="coerce").astype(float)
    return x

def valid_rows(x):
    g=numeric_geometry(x)
    return np.isfinite(g[["cpa","width","height"]]).all(axis=1)&g.cpa.ge(0)&g.cpa.le(360)&g.width.gt(0)&g.width.le(360)&g.height.gt(0)

def convert_height_origin(x,origin):
    x=numeric_geometry(x)
    # Zero and negative source heights are missing/invalid, not surface heights.
    x.loc[x.height.le(0),"height"]=np.nan
    if origin=="surface":x["height"]+=1.
    return x

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agreement-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--event-tolerance-min",type=float,default=120)
    p.add_argument("--min-angular-iou",type=float,default=.3)
    p.add_argument("--frame-tolerance-sec",type=float,default=60)
    p.add_argument("--rmin",type=float,required=True)
    p.add_argument("--rmax",type=float,required=True)
    p.add_argument("--seeds-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--mvcc-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--visualize",type=int,default=0,help="Maximum frame overlays")
    a=p.parse_args(argv)
    if not np.isfinite([a.rmin,a.rmax,a.frame_tolerance_sec]).all() or not 0<=a.rmin<a.rmax or a.frame_tolerance_sec<0 or a.visualize<0:p.error("Invalid spatial parameters")
    method=json.loads((a.agreement_run/"method.json").read_text())
    if method.get("mvcc_angular_only"):p.error("Use strict height-valid agreement run")
    pairs=pd.read_csv(a.agreement_run/"event_pair_scores.csv")
    pairs=pairs[(pairs.catalog_a=="SEEDS")&(pairs.catalog_b=="MVCC")&
                np.isclose(pairs.tolerance_min,a.event_tolerance_min)&np.isclose(pairs.min_iou,a.min_angular_iou)]
    if pairs.empty:raise ValueError("No candidate rows for selected agreement condition")
    pairs=pairs[pairs.matched.astype(str).str.lower().eq("true")]
    inv=pd.read_csv(a.agreement_run/"availability.csv",dtype={"date":str})
    days=sorted(set(inv.loc[(inv.catalog=="SEEDS")&inv.status.eq("AVAILABLE"),"date"])&
                set(inv.loc[(inv.catalog=="MVCC")&inv.status.eq("AVAILABLE"),"date"]))
    # Read all available daily sources to retain frames crossing midnight.
    ss=[];mm=[];sources={};audit=[]
    for day in days:
        sp=a.cache_root/"seeds"/day/"seeds_frames.csv"
        ss.append(seeds_frames(sp))
        sources[str(sp)]=hashlib.sha256(sp.read_bytes()).hexdigest()
        if method.get("mvcc_raw_recovery"):
            raw=a.cache_root/"mvcc"/"raw"/day[:6]
            x,issues=recover_mvcc(raw,day)
            audit.extend(issues)
            from cme_pipeline.stages.validation.parse_mvcc import daily_events,safe_name
            monthly=raw/"monthly.json"
            files=[monthly]+[raw/safe_name(r["txtFile"]) for r in daily_events(json.loads(monthly.read_text()),day) if r["measurement_status"]=="CORSET" and r["dataPath"]]
            for f in files:
                if f.is_file() and str(f) not in sources:sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        else:
            mp=a.cache_root/"mvcc"/"normalized"/day/"mvcc_frames.csv"
            x=pd.read_csv(mp)
            sources[str(mp)]=hashlib.sha256(mp.read_bytes()).hexdigest()
        mm.append(x.assign(id=x.catalog_event_id.astype(str),stamp=pd.to_datetime(x.timestamp_utc,utc=True,format="ISO8601"),
                           cpa=x.cpa_deg,width=x.angular_width_deg,height=x.front_rsun))
    if not ss:raise ValueError("No common available dates")
    s=pd.concat(ss,ignore_index=True);m=pd.concat(mm,ignore_index=True)
    s=convert_height_origin(s,a.seeds_height_origin)
    m=convert_height_origin(m,a.mvcc_height_origin)
    a.output.mkdir(parents=True,exist_ok=False)
    frames=[];events=[]
    for row in pairs.itertuples():
        x=s[s.id.eq(row.event_a)].sort_values("stamp").reset_index(drop=True)
        y=m[m.id.eq(row.event_b)].sort_values("stamp").reset_index(drop=True)
        if x.stamp.duplicated().any() or y.stamp.duplicated().any():raise ValueError("Duplicate event timestamps")
        aligned=align(x,y,a.frame_tolerance_sec)
        vx=valid_rows(x);vy=valid_rows(y)
        scores=[]
        for i,j,dt in aligned:
            u,v=x.iloc[i],y.iloc[j]
            record=dict(event_a=row.event_a,event_b=row.event_b,stamp_a=str(u.stamp),stamp_b=str(v.stamp),
                delta_sec=dt,cpa_a=u.cpa,width_a=u.width,height_a=u.height,cpa_b=v.cpa,width_b=v.width,height_b=v.height)
            if not vx.iloc[i] or not vy.iloc[j]:
                frames.append(dict(record,status="INVALID_GEOMETRY"));continue
            result=spatial_score((u.cpa,u.width,u.height),(v.cpa,v.width,v.height),a.rmin,a.rmax)
            status="SCORED" if np.isfinite(result["region_iou"]) else "EMPTY_COMMON_FOV"
            frames.append(dict(record,status=status,**result))
            if status=="SCORED":scores.append(result["region_iou"])
        events.append(dict(event_a=row.event_a,event_b=row.event_b,event_angular_iou=row.angular_iou,
            frames_a=len(x),frames_b=len(y),aligned=len(aligned),scored=len(scores),
            unaligned_a=len(x)-len(aligned),unaligned_b=len(y)-len(aligned),
            mean_region_iou=float(np.mean(scores)) if scores else np.nan))
    f=pd.DataFrame(frames);e=pd.DataFrame(events)
    f.to_csv(a.output/"spatial_frame_scores.csv",index=False)
    e.to_csv(a.output/"spatial_event_scores.csv",index=False)
    pd.DataFrame(audit).to_csv(a.output/"mvcc_audit.csv",index=False)
    scored=f[f.status.eq("SCORED")] if not f.empty else f
    summary=dict(metric="annular_sector_envelope_iou",event_matching="fixed angular assignment",frame_matching="one-to-one max cardinality then min time difference",
        event_tolerance_min=a.event_tolerance_min,min_angular_iou=a.min_angular_iou,frame_tolerance_sec=a.frame_tolerance_sec,
        rmin=a.rmin,rmax=a.rmax,seeds_height_origin=a.seeds_height_origin,mvcc_height_origin=a.mvcc_height_origin,
        common_available_days=len(days),matched_events=len(e),events_with_spatial_scores=int(e.mean_region_iou.notna().sum()) if not e.empty else 0,
        scored_frames=len(scored),mean_event_region_iou=float(e.mean_region_iou.mean()) if not e.empty and e.mean_region_iou.notna().any() else None,
        mean_frame_region_iou=float(scored.region_iou.mean()) if len(scored) else None,
        limitation="Filled constant-radius sector proxy; not actual CME mask. Annulus and height origins are explicit assumptions. Unaligned frames not scored.",
        agreement_input_sha256=hashlib.sha256((a.agreement_run/"event_pair_scores.csv").read_bytes()).hexdigest(),sources=sources)
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    if a.visualize and len(scored):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Wedge
        folder=a.output/"frames";folder.mkdir()
        for k,r in enumerate(scored.head(a.visualize).itertuples()):
            fig,ax=plt.subplots(figsize=(6,6))
            for c,w,h,color,label in [(r.cpa_a,r.width_a,r.height_a,"tab:orange","SEEDS"),(r.cpa_b,r.width_b,r.height_b,"tab:blue","MVCC")]:
                radius=max(a.rmin,min(a.rmax,h))
                ax.add_patch(Wedge((0,0),radius,90+c-w/2,90+c+w/2,width=radius-a.rmin,alpha=.35,color=color,label=label))
            for radius in (a.rmin,a.rmax):ax.add_patch(plt.Circle((0,0),radius,fill=False,color="gray"))
            ax.set(xlim=(-a.rmax,a.rmax),ylim=(-a.rmax,a.rmax),aspect="equal",xlabel="Solar radii",ylabel="Solar radii",title=f"{r.stamp_a} | IoU={r.region_iou:.3f}")
            ax.legend();fig.savefig(folder/f"{k:04d}.png",dpi=140);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!="sources"},indent=2))

if __name__=="__main__":main()
