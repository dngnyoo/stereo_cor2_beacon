"""Compare saved legacy global segmentation masks on frozen common RD anchors."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_front_profile import profile
from cme_pipeline.stages.validation.parse_mvcc import daily_events,detail_id,parse_edges
from cme_pipeline.diagnostics.external_validation_visualization import gif

def pixel_iou(a,b,valid):
    a=a&valid;b=b&valid
    i=int((a&b).sum());u=int((a|b).sum())
    return dict(iou=i/u if u else np.nan,intersection=i,union=u,pixels_a=int(a.sum()),pixels_b=int(b.sum()))

def sector_mask(rows,pa,rad,rmin):
    mask=np.zeros(pa.shape,bool)
    for c,w,h in rows:
        if not np.isfinite([c,w,h]).all() or not 0<=c<=360 or not 0<w<=360 or h<=0:
            raise ValueError("Invalid sector geometry")
        mask|=(np.abs((pa-c+180)%360-180)<=w/2)&(rad>=rmin)&(rad<=h)
    return mask

def profile_mask(pts,pa,rad,rmin,gap,offset):
    # Interpolate directly on pixel PA values, without extrapolation.
    flat=pa.ravel()
    r=profile(pts.position_angle.to_numpy(float),pts.leading_edge_height.to_numpy(float)+offset,flat,gap).reshape(pa.shape)
    if not np.isfinite(r).any():raise ValueError("Insufficient profile support")
    return np.isfinite(r)&(rad>=rmin)&(rad<=r)

def binned_front(pa,rad,mask,n=360):
    """Maximum radius per occupied PA bin; no filling missing bins."""
    out=np.full(n,-np.inf)
    idx=np.floor((pa[mask]%360)*n/360).astype(int)
    np.maximum.at(out,idx,rad[mask])
    return np.where(np.isfinite(out),out,np.nan)

def front_region(front,pa,rad,rmin):
    h=front[np.floor((pa%360)*len(front)/360).astype(int)]
    return np.isfinite(h)&(rad>=rmin)&(rad<=h)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-run",type=Path,required=True)
    p.add_argument("--common-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rsun-px",type=float,required=True)
    p.add_argument("--edge-height-origin",choices=["center","surface"],required=True)
    p.add_argument("--max-gap-deg",type=float,default=10)
    p.add_argument("--matched-representation",action="store_true",help="Sector/sector and profile/profile only; actual mask is visual context")
    p.add_argument("--visualize",action="store_true")
    a=p.parse_args(argv)
    if not np.isfinite([a.rsun_px,a.max_gap_deg]).all() or a.rsun_px<=0 or not 0<a.max_gap_deg<=180:p.error("Invalid geometry")
    from astropy.io import fits
    from astropy.wcs import WCS
    root=a.legacy_run;pre=root/"acquisition/preprocessed"
    hashes={}
    def source(path):
        hashes[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    meta=json.loads(source(a.common_run/"summary.json").read_text())
    rmin=float(meta["parameters"]["rmin"]);rmax=float(meta["parameters"]["rmax"])
    frozen=pd.read_csv(source(a.common_run/"common_rd_frame_scores.csv"))
    frozen["anchor"]=pd.to_datetime(frozen.anchor_stamp,utc=True)
    refs={}
    for name in ("SEEDS","MVCC"):
        x=pd.read_csv(source(a.common_run/(name.lower()+"_anchor_geometry.csv")))
        x["stamp"]=pd.to_datetime(x.stamp,utc=True)
        refs[name]=x
    m=pd.read_csv(source(pre/"01_rd_manifest.csv"))
    f=pd.read_csv(source(root/"stages/segmentation/framewise_pixel_summary.csv"))
    rd=np.load(source(pre/"north_up_RD_DNs_per_second.npy"),mmap_mode="r")
    valid=np.load(source(pre/"north_up_pair_valid_masks.npy"),mmap_mode="r")
    masks=np.load(source(root/"arrays/final_pixel_segmentation_union.npy"),mmap_mode="r")
    if rd.shape!=valid.shape or rd.shape!=(len(m),256,256) or masks.shape!=(len(f),256,256) or masks.dtype!=bool or valid.dtype!=bool:
        raise ValueError("Array schema mismatch")
    if m.pair_index.duplicated().any() or f.pair_index.duplicated().any() or set(f.f_idx)!=set(range(len(f))):raise ValueError("Invalid frame mapping")
    m["stamp"]=pd.to_datetime(m.end_time,utc=True)
    m["rd_idx"]=np.arange(len(m))
    f["stamp"]=pd.to_datetime(f.timestamp,utc=True)
    j=f.merge(m[["pair_index","stamp","rd_idx"]],on=["pair_index","stamp"],validate="one_to_one")
    if len(j)!=len(f):raise ValueError("Frame mapping mismatch")
    if any(int(masks[int(r.f_idx)].sum())!=r.segmented_pixels for r in j.itertuples()):raise ValueError("Saved mask counts disagree")
    if set(frozen.anchor)!=set(j.stamp):raise ValueError("Frozen anchor set differs from segmentation frame set")
    wcs=WCS(fits.Header.fromstring(source(pre/"target_wcs_header.txt").read_text(),sep="\n"))
    yy,xx=np.indices((256,256));lon,lat=wcs.pixel_to_world_values(xx,yy)
    lon=(lon+180)%360-180
    pa=np.degrees(np.arctan2(-lon,lat))%360
    sx,sy=wcs.world_to_pixel_values(0.,0.)
    rad=np.hypot(xx-sx,yy-sy)/a.rsun_px
    annulus=(rad>=rmin)&(rad<=rmax)
    # Check the geometry against the saved catalog front radii, not just WCS shape.
    own=pd.read_csv(source(root/"tables/cme_frame_measurements.csv"))
    with np.load(source(root/"arrays/family_pixel_masks.npz")) as z:
        family={k.removeprefix("mask_"):z[k] for k in z.files}
    if any(v.shape!=masks.shape or v.dtype!=bool for v in family.values()):raise ValueError("Family mask schema mismatch")
    combined=np.zeros_like(masks)
    for v in family.values():combined|=v
    if not np.array_equal(combined,masks):raise ValueError("Family union differs from saved global mask")
    fi=dict(zip(j.pair_index,j.f_idx))
    for row in own.itertuples():
        mask=family[row.family_id][int(fi[row.pair_index])]
        if mask.sum()!=row.segmented_pixels or not np.isclose(rad[mask].max(),row.front_rsun,rtol=2e-4,atol=2e-4):
            raise ValueError("Radius calibration or family mask mismatch; supply exact catalog rsun_px")
    lookup={}
    wanted=set(refs["MVCC"].id.astype(str))
    for monthly in sorted((a.cache_root/"mvcc/raw").glob("*/monthly.json")):
        payload=json.loads(monthly.read_text())
        dates={str(r[3]).replace("-","") for r in payload["data"] if len(r)>3 and str(r[2]) in wanted}
        if dates:source(monthly)
        for day in dates:
            for row in daily_events(payload,day):
                if row["event_id"] in wanted:
                    if row["event_id"] in lookup:raise ValueError("Duplicate MVCC event")
                    lookup[row["event_id"]]=(monthly.parent,row)
    cache={}
    def edges(ident,stamp):
        if ident not in cache:
            folder,row=lookup[ident]
            x=pd.DataFrame(parse_edges(source(folder/(detail_id(row)+".corset.ht")),row))
            x["stamp"]=pd.to_datetime(x.timestamp_utc,utc=True);cache[ident]=x
        x=cache[ident];return x[x.stamp.eq(stamp)]
    a.output.mkdir(parents=True,exist_ok=False)
    results=[];images=[]
    for item in j.sort_values("stamp").itertuples():
        k=int(item.f_idx);i=int(item.rd_idx);t=item.stamp
        domain=valid[i]&annulus&np.isfinite(rd[i])
        if not domain.any():raise ValueError("Empty valid domain")
        actual=masks[k]
        regions={"Ours":actual};issues={}
        if a.matched_representation:
            x=own[own.pair_index.eq(item.pair_index)]
            regions["Ours_SECTOR"]=sector_mask(x[["cpa_deg","angular_width_deg","front_rsun"]].to_numpy(float),pa,rad,rmin)
            regions["Ours_PROFILE"]=front_region(binned_front(pa,rad,actual&valid[i]),pa,rad,rmin)
        for name in ("SEEDS","MVCC"):
            row=frozen[(frozen.anchor.eq(t))&frozen.catalog_a.eq("Ours")&frozen.catalog_b.eq(name)]
            if len(row)!=1:raise ValueError("Duplicate/missing frozen pair")
            row=row.iloc[0]
            if row.policy_b=="UNKNOWN":
                issues[name]="UNKNOWN_OBSERVATION";continue
            x=refs[name]
            x=x[x.stamp.eq(pd.Timestamp(row.stamp_b))] if pd.notna(row.stamp_b) else x.iloc[:0]
            if len(x)!=row.events_b:raise ValueError("Reference geometry count mismatch")
            try:regions[name]=sector_mask(x[["cpa","width","height"]].to_numpy(float),pa,rad,rmin)
            except ValueError:issues[name]="INVALID_GEOMETRY"
            if name=="MVCC":
                try:
                    z=np.zeros_like(actual)
                    for r in x.itertuples():
                        pts=edges(str(r.id),r.stamp)
                        if pts.empty:raise ValueError("NO_EXACT_EDGE_FRAME")
                        if a.matched_representation:
                            grid=np.arange(360)+.5
                            h=profile(pts.position_angle.to_numpy(float),pts.leading_edge_height.to_numpy(float)+int(a.edge_height_origin=="surface"),grid,a.max_gap_deg)
                            if not np.isfinite(h).any():raise ValueError("Insufficient profile support")
                            z|=front_region(h,pa,rad,rmin)
                        else:z|=profile_mask(pts,pa,rad,rmin,a.max_gap_deg,int(a.edge_height_origin=="surface"))
                    regions["MVCC_PROFILE"]=z
                except (KeyError,OSError,ValueError) as exc:issues["MVCC_PROFILE"]=str(exc)
        pairs=(("Ours_SECTOR","SEEDS"),("Ours_SECTOR","MVCC"),("SEEDS","MVCC"),("Ours_PROFILE","MVCC_PROFILE")) if a.matched_representation else (("Ours","SEEDS"),("Ours","MVCC"),("SEEDS","MVCC"),("Ours","MVCC_PROFILE"),("SEEDS","MVCC_PROFILE"))
        for l,r in pairs:
            rec=dict(pair_index=int(item.pair_index),stamp=str(t),catalog_a=l,catalog_b=r,valid_pixels=int(domain.sum()))
            if l not in regions or r not in regions:results.append(dict(rec,status="UNAVAILABLE",reason=issues.get(l,issues.get(r,"UNKNOWN"))));continue
            z=pixel_iou(regions[l],regions[r],domain)
            results.append(dict(rec,status="SCORED" if z["union"] else "BOTH_EMPTY",**z))
        if a.visualize:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(1,4,figsize=(16,4.5))
            image=np.ma.masked_where(~domain,rd[i])
            names=("Ours","SEEDS","MVCC","MVCC_PROFILE")
            for ax,name in zip(axes,names):
                ax.imshow(image,origin="lower",cmap="gray",vmin=-600,vmax=600)
                if name in regions:
                    b=regions[name]&domain;g=(regions["Ours_PROFILE"] if name=="MVCC_PROFILE" else regions["Ours_SECTOR"] if name!="Ours" else actual)&domain if a.matched_representation else actual&domain
                    overlay=np.zeros((*b.shape,4))
                    overlay[g&~b]=[0,1,.4,.55];overlay[b&~g]=[1,.2,.6,.55];overlay[b&g]=[1,1,0,.65]
                    if name=="Ours":overlay[g]=[0,1,.4,.55]
                    ax.imshow(overlay,origin="lower")
                    score=pixel_iou(g,b,domain)["iou"]
                    ax.set_title(name if name=="Ours" else f"{name} | IoU {score:.3f}")
                else:ax.set_title(name+" unavailable")
                ax.axis("off")
            fig.suptitle(f"Pair {item.pair_index} | {t} | green Ours (matched representation if enabled), magenta reference, yellow overlap")
            fig.tight_layout();path=a.output/f"pair_{item.pair_index:03d}.png";fig.savefig(path,dpi=110);plt.close(fig);images.append(path)
    df=pd.DataFrame(results);df.to_csv(a.output/"mask_frame_scores.csv",index=False)
    report=[]
    for (l,r),g in df.groupby(["catalog_a","catalog_b"]):
        v=g.iou.dropna() if "iou" in g else pd.Series(dtype=float)
        report.append(dict(catalog_a=l,catalog_b=r,mean_iou=float(v.mean()) if len(v) else None,n=len(v),status_counts=g.status.value_counts().to_dict()))
    if images:gif(images,a.output/"global_mask_overlay.gif")
    (a.output/"summary.json").write_text(json.dumps(dict(results=report,matched_representation=a.matched_representation,profile_bin_deg=1 if a.matched_representation else None,rsun_px=a.rsun_px,rmin=rmin,rmax=rmax,sources=hashes,limitations="Catalog proxy regions, not true segmentation ground truth. HT units assumed Rsun/deg. Missing angular profile support not verified absence. Frozen report-absence policy inherited."),indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
