"""S2–S5: compare SEEDS constant front with CORSET sampled front, on frozen S1 frame pairs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.parse_mvcc import daily_events,detail_id,parse_edges

def profile(pa,height,grid,max_gap):
    """Circular interpolation only between nearby measured rays; no extrapolation."""
    pa=np.asarray(pa,float)%360; height=np.asarray(height,float)
    if not np.isfinite(pa).all() or not np.isfinite(height).all() or (height<=0).any():
        raise ValueError("Invalid edge points")
    unique=np.unique(pa)
    if len(unique)<2:return np.full(len(grid),np.nan)
    h=np.array([height[pa==p].max() for p in unique])
    p=np.r_[unique[-1]-360,unique,unique[0]+360]; h=np.r_[h[-1],h,h[0]]
    j=np.searchsorted(p,grid,side="right")-1
    gap=p[j+1]-p[j]
    out=h[j]+(h[j+1]-h[j])*(grid-p[j])/gap
    return np.where((gap<=max_gap)|np.isclose(grid,p[j]),out,np.nan)

def metrics(cpa,width,height,edge_pa,edge_height,*,rmin,rmax,step,max_gap,band):
    n=round(360/step)
    grid=(np.arange(n)+.5)*360/n
    a=np.abs((grid-cpa+180)%360-180)<=width/2
    r=profile(edge_pa,edge_height,grid,max_gap)
    b=np.isfinite(r)
    common=a&b
    # Missing profile rays are not extrapolated. Full-envelope score is a
    # sampled-support proxy, not a score against known empty regions.
    ra=np.where(a,np.clip(height,rmin,rmax),rmin)
    rb=np.where(b,np.clip(r,rmin,rmax),rmin)
    aa=ra**2-rmin**2;bb=rb**2-rmin**2
    def ratio(x,y):
        return float(x/y) if y>0 else np.nan
    def iou(mask):
        return ratio(np.minimum(aa,bb)[mask].sum(),np.maximum(aa,bb)[mask].sum())
    lo_a=np.clip(height-band/2,rmin,rmax);hi_a=np.clip(height+band/2,rmin,rmax)
    lo_b=np.where(b,np.clip(r-band/2,rmin,rmax),rmin)
    hi_b=np.where(b,np.clip(r+band/2,rmin,rmax),rmin)
    ba=np.where(a,hi_a**2-lo_a**2,0);bc=hi_b**2-lo_b**2
    inter=np.where(common,np.maximum(0,np.minimum(hi_a,hi_b)**2-np.maximum(lo_a,lo_b)**2),0)
    err=r[common]-height
    return dict(profile_region_iou=iou(np.ones(n,bool)),common_pa_region_iou=iou(common),
        front_band_iou=ratio(inter.sum(),(ba+bc-inter).sum()),
        radial_mae=float(np.abs(err).mean()) if len(err) else np.nan,
        radial_rmse=float(np.sqrt(np.mean(err**2))) if len(err) else np.nan,
        radial_bias=float(err.mean()) if len(err) else np.nan,
        profile_support_deg=float(b.sum()*360/n),common_support_deg=float(common.sum()*360/n),
        seeds_support_deg=float(a.sum()*360/n),frame_angular_iou=ratio(common.sum(),(a|b).sum())),grid,r

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spatial-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--edge-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--edge-height-unit",choices=["rsun"],required=True)
    p.add_argument("--edge-pa-unit",choices=["deg"],required=True)
    p.add_argument("--step-deg",type=float,default=.25)
    p.add_argument("--max-gap-deg",type=float,default=10)
    p.add_argument("--band-rsun",type=float,default=.5)
    p.add_argument("--visualize",type=int,default=0)
    a=p.parse_args(argv)
    if not np.isfinite([a.step_deg,a.max_gap_deg,a.band_rsun]).all() or not .01<=a.step_deg<=1 or not 0<a.max_gap_deg<=180 or a.band_rsun<=0 or a.visualize<0:p.error("Invalid profile settings")
    source=a.spatial_run/"spatial_frame_scores.csv"
    meta=json.loads((a.spatial_run/"summary.json").read_text())
    frames=pd.read_csv(source)
    frames=frames[frames.status.eq("SCORED")]
    root=a.cache_root/"mvcc"/"raw"
    wanted=set(frames.event_b.astype(str));lookup={};hashes={}
    # Resolve identity from the monthly catalog, not from observation date:
    # CORSET events can cross midnight or month boundaries.
    for monthly in sorted(root.glob("*/monthly.json")):
        payload=json.loads(monthly.read_text())
        dates={str(r[3]).replace("-","") for r in payload["data"] if len(r)>3 and str(r[2]) in wanted}
        for day in sorted(dates):
            for row in daily_events(payload,day):
                if row["event_id"] in wanted:
                    if row["event_id"] in lookup:raise ValueError("Duplicate CORSET event metadata")
                    lookup[row["event_id"]]=(monthly.parent,row)
        if dates:hashes[str(monthly)]=hashlib.sha256(monthly.read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False)
    cache={};out=[];profiles=[]
    for f in frames.itertuples():
        record=dict(event_a=f.event_a,event_b=f.event_b,stamp_a=f.stamp_a,stamp_b=f.stamp_b,
                    s1_region_iou=f.region_iou)
        if f.event_b not in cache:
            try:
                folder,row=lookup[f.event_b]
                path=folder/(detail_id(row)+".corset.ht")
                edges=pd.DataFrame(parse_edges(path,row))
                hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                edges["stamp"]=pd.to_datetime(edges.timestamp_utc,utc=True)
                cache[f.event_b]=(edges,None)
            except (KeyError,OSError,ValueError) as exc:cache[f.event_b]=(None,str(exc))
        edges,error=cache[f.event_b]
        if edges is None:
            out.append(dict(record,status="EDGE_SOURCE_UNAVAILABLE",reason=error));continue
        pts=edges[edges.stamp.eq(pd.Timestamp(f.stamp_b))]
        if pts.empty:
            out.append(dict(record,status="NO_EXACT_EDGE_FRAME"));continue
        h=pts.leading_edge_height.to_numpy(float)+int(a.edge_height_origin=="surface")
        result,grid,r=metrics(f.cpa_a,f.width_a,f.height_a,pts.position_angle,h,
            rmin=meta["rmin"],rmax=meta["rmax"],step=a.step_deg,max_gap=a.max_gap_deg,band=a.band_rsun)
        status="SCORED" if result["profile_support_deg"]>0 and np.isfinite(result["profile_region_iou"]) else "INSUFFICIENT_PROFILE"
        out.append(dict(record,status=status,edge_points=len(pts),edge_max_rsun=float(h.max()),
            morphology_height_rsun=f.height_b,edge_max_minus_morphology=float(h.max()-f.height_b),**result))
        if status=="SCORED" and len(profiles)<a.visualize:profiles.append((f,grid,r,result))
    df=pd.DataFrame(out)
    df.to_csv(a.output/"profile_frame_scores.csv",index=False)
    scored=df[df.status.eq("SCORED")] if len(df) else df
    cols=["s1_region_iou","profile_region_iou","common_pa_region_iou","front_band_iou","radial_mae","radial_rmse","radial_bias","frame_angular_iou"]
    ev=scored.groupby(["event_a","event_b"])[cols].mean().reset_index() if len(scored) else pd.DataFrame(columns=["event_a","event_b",*cols])
    ev.to_csv(a.output/"profile_event_scores.csv",index=False)
    def means(x):return {c:float(x[c].mean()) if c in x and x[c].notna().any() else None for c in cols}
    summary=dict(s1_frames=len(frames),scored_frames=len(scored),scored_events=len(ev),
        status_counts=df.status.value_counts().to_dict() if len(df) else {},
        frame_means=means(scored),event_means=means(ev),edge_height_origin=a.edge_height_origin,
        edge_height_unit=a.edge_height_unit,edge_pa_unit=a.edge_pa_unit,max_gap_deg=a.max_gap_deg,
        band_rsun=a.band_rsun,step_deg=a.step_deg,rmin=meta["rmin"],rmax=meta["rmax"],
        limitations="HT units not explicit in source; user-selected assumptions. Missing PA support is not verified absence; full profile IoU uses sampled support only. Common-PA score conditional on overlap. Not actual mask ground truth.",
        s1_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sources=hashes)
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    if profiles:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        folder=a.output/"frames";folder.mkdir()
        for i,(f,g,r,m) in enumerate(profiles):
            fig,ax=plt.subplots(subplot_kw={"projection":"polar"},figsize=(7,7))
            ax.set_theta_zero_location("N");ax.set_theta_direction(1)
            theta=np.deg2rad(g)
            mask=np.abs((g-f.cpa_a+180)%360-180)<=f.width_a/2
            ax.fill_between(theta,meta["rmin"],np.clip(f.height_a,meta["rmin"],meta["rmax"]),where=mask,alpha=.35,label="SEEDS")
            ax.fill_between(theta,meta["rmin"],np.clip(r,meta["rmin"],meta["rmax"]),where=np.isfinite(r),alpha=.35,label="CORSET profile")
            ax.plot(theta,np.clip(r,meta["rmin"],meta["rmax"]),lw=1)
            ax.set_ylim(0,meta["rmax"]);ax.set_title(f"{f.stamp_b} | S1 {f.region_iou:.3f} / S2 {m['profile_region_iou']:.3f}");ax.legend(loc="lower right")
            fig.savefig(folder/f"{i:04d}.png",dpi=140);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!="sources"},indent=2,allow_nan=False))

if __name__=="__main__":main()
