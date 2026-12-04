"""P6-D3: annual saved masks and MVCC edges, legacy profile diagnostics without upstream recomputation."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.run_layout import verify_stage,_hash_file
from cme_pipeline.utils.geometry import compute_wcs_rasters
from cme_pipeline.standard_profile_validation import diagnostics,METRICS
from scripts.inter_catalog_global_masks import binned_front
from scripts.inter_catalog_front_profile import profile

BINS=(1,2,4,8)
def times(s): return pd.to_datetime(s,utc=True,format="mixed")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","anchors","alignment","details","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--years",type=int,nargs="+",default=list(range(2007,2015)))
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    if len(set(a.years))!=len(a.years) or not set(a.years).issubset(range(2007,2015)): raise ValueError("Invalid years")
    sources={}
    def read(path):
        sources[str(path)]=_hash_file(path)
        return pd.read_csv(path,low_memory=False)
    for folder in (a.anchors,a.alignment,a.details):
        prov=folder/"provenance.json"
        sources[str(prov)]=_hash_file(prov)
        for name,digest in json.loads(prov.read_text()).get("outputs",json.loads(prov.read_text()).get("output_sha256",{})).items():
            if _hash_file(folder/name)!=digest: raise ValueError("Changed input "+name)
    m=read(a.anchors/"eligible_rd_manifest.csv")
    m["stamp"]=times(m.stamp)
    z=read(a.alignment/"reference_anchor_alignment.csv")
    z=z[z.catalog.eq("MVCC")].copy()
    g=read(a.alignment/"reference_anchor_geometry.csv")
    g=g[g.catalog.eq("MVCC")]
    if z.pair_index.duplicated().any() or set(z.pair_index)!=set(m.pair_index): raise ValueError("Alignment identity")
    m=m.merge(z[["pair_index","anchor_stamp","policy","reference_stamp","events"]],on="pair_index",validate="one_to_one")
    if not m.stamp.eq(times(m.anchor_stamp)).all(): raise ValueError("Alignment timestamps")
    edge=read(a.details/"mvcc_leading_edges.csv")
    edge["stamp"]=times(edge.timestamp_utc)
    edge_groups={k:v for k,v in edge.groupby(["catalog_event_id","stamp"],sort=False)}
    ref_groups={k:list(v.id) for k,v in g.groupby("pair_index")}
    a.out.mkdir(parents=True)
    rows=[]
    for year in sorted(a.years):
        base=a.runs/f"e12_{year}_identity_002"
        report=json.loads((base/"full_run_summary.json").read_text())
        if report["status"]!="COMPLETED": raise ValueError("Incomplete identity")
        roots={x["stage"]:Path(x["run"]) for x in report["steps"]}
        track=read(base/"stage_runs/03_05_tracking_association_gates/03_tracking/data/tables/live_observation_manifest.csv")
        det=base/"stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
        dm=det/"detection_metadata.json"
        sources[str(dm)]=_hash_file(dm)
        science=Path(json.loads(dm.read_text())["input_dir"])
        raw=read(science/"01_rd_manifest.csv")
        if not np.array_equal(raw.pair_index,track.pair_index) or not times(raw.end_time).eq(times(track.end_time)).all() or not np.array_equal(track.f_idx,np.arange(len(track))): raise ValueError("RD manifest mismatch")
        paths=[science/"north_up_RD_DNs_per_second.npy",science/"north_up_pair_valid_masks.npy",science/"target_wcs_header.txt"]
        for path in paths: sources[str(path)]=_hash_file(path)
        rd,val=[np.load(path,mmap_mode="r",allow_pickle=False) for path in paths[:2]]
        wcs=WCS(fits.Header.fromstring(paths[2].read_text(),sep="\n"))
        sx,sy=wcs.world_to_pixel_values(0.,0.)
        ras=compute_wcs_rasters(wcs=wcs,center_xy=(sx,sy),patch_size=4)
        pa=np.asarray(ras["pa_raster"],float); rp=np.asarray(ras["radius_raster"],float)
        if rd.shape!=val.shape or rd.shape!=(len(track),*pa.shape) or pa.shape!=rp.shape: raise ValueError("RD geometry shape")
        masks={}
        geo=None
        for method in ("identity","r1"):
            run=a.runs/f"e12_{year}_{method}_002"
            seg=run/"stage_runs/07_segmentation"
            meta=verify_stage(seg,"segmentation")
            path=seg/meta["outputs"]["pixel_masks"]["path"]
            sources[str(path)]=meta["outputs"]["pixel_masks"]["sha256"]
            masks[method]=np.load(path,mmap_mode="r",allow_pickle=False)
            if masks[method].shape!=rd.shape or masks[method].dtype!=np.bool_: raise ValueError("Mask shape")
            q=read(run/"stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
            if not np.array_equal(q.pair_index,track.pair_index) or not times(q.end_time).eq(times(track.end_time)).all(): raise ValueError("Catalog geometry identity")
            if geo is not None and not np.array_equal(q.rsun_px,geo.rsun_px): raise ValueError("Different method geometry")
            geo=q
        positions=dict(zip(track.pair_index,track.f_idx))
        subset=m[m.run_year.eq(year)]
        annual=[]
        for row in subset.itertuples():
            i=positions[row.source_pair_index]
            if times(pd.Series([track.end_time.iloc[i]])).iloc[0]!=row.stamp: raise ValueError("Source anchor mismatch")
            if str(track.usable_detection.iloc[i]).lower()!="true": raise ValueError("QC mismatch")
            if row.policy=="UNKNOWN":
                for step in BINS:
                    for method in masks: annual.append(dict(pair_index=row.pair_index,anchor_stamp=row.stamp,year=year,method=method,bin_deg=step,policy_mvcc=row.policy,status="UNKNOWN_OBSERVATION"))
                continue
            rad=rp/float(geo.rsun_px.iloc[i])
            domain=np.asarray(val[i],bool)&np.isfinite(np.asarray(rd[i],dtype=np.float32))&(rad>=2.7)&(rad<=15)
            ids=ref_groups.get(row.pair_index,[])
            if len(ids)!=row.events: raise ValueError("MVCC geometry count")
            for step in BINS:
                n=360//step; grid=(np.arange(n)+.5)*step
                b=np.full(n,np.nan); reason=None
                if not domain.any(): reason="EMPTY_VALID_DOMAIN"
                elif ids:
                    stamp=pd.Timestamp(row.reference_stamp)
                    try:
                        for ident in ids:
                            pts=edge_groups.get((ident,stamp))
                            if pts is None or pts.empty: raise ValueError("NO_EXACT_EDGE_FRAME")
                            h=profile(pts.position_angle,pts.leading_edge_height.to_numpy(float),grid,10.)
                            if not np.isfinite(h).any(): raise ValueError("INSUFFICIENT_PROFILE")
                            b=np.fmax(b,h)
                    except ValueError as exc: reason=str(exc)
                for method,mask in masks.items():
                    rec=dict(pair_index=row.pair_index,anchor_stamp=row.stamp,year=year,method=method,bin_deg=step,policy_mvcc=row.policy,stamp_mvcc=row.reference_stamp)
                    if reason: rec.update(status="EMPTY_VALID_DOMAIN" if reason=="EMPTY_VALID_DOMAIN" else "EDGE_PROFILE_UNAVAILABLE",reason=reason)
                    else:
                        own=binned_front(pa,rad,mask[i]&domain,n)
                        rec.update(diagnostics(own,b,pa,rad,domain,2.7,.5))
                        rec["status"]="SCORED" if rec["union"] else "BOTH_EMPTY"
                    annual.append(rec)
        frame=pd.DataFrame(annual)
        frame.to_csv(a.out/f"profile_frames_{year}.csv",index=False)
        rows.append(frame)
        print(year,frame.groupby(["method","status"]).size().to_dict(),flush=True)
    f=pd.concat(rows,ignore_index=True)
    f["date"]=times(f.anchor_stamp).dt.strftime("%Y%m%d")
    summaries=[]
    for scope,series in [("full",pd.Series("all",index=f.index)),("year",f.year),("month",f.date.str[:6])]:
        for (label,method,step),x in f.groupby([series,"method","bin_deg"]):
            for metric in METRICS:
                if metric not in x: continue
                v=x[metric].dropna()
                summaries.append(dict(scope=scope,period=label,method=method,bin_deg=step,metric=metric,anchors=len(x),scored_rows=len(v),frame_weighted_mean=v.mean(),day_weighted_mean=x.groupby("date")[metric].mean().mean()))
    s=pd.DataFrame(summaries); s.to_csv(a.out/"profile_summary.csv",index=False)
    f.groupby(["year","method","bin_deg","status"]).size().rename("anchors").reset_index().to_csv(a.out/"profile_status.csv",index=False)
    (a.out/"provenance.json").write_text(json.dumps(dict(inputs=sources,outputs={p.name:_hash_file(p) for p in a.out.glob("*.csv")},settings=dict(bin_degrees=BINS,max_gap_deg=10,band_rsun=.5,rmin=2.7,rmax=15,mvcc_ht_units_assumed="Rsun/degree",height_origin="center"),policy="Legacy diagnostics on saved union masks, original finite RD and pair valid masks, annual observation-specific solar radii. No upstream recomputation. Unknown excluded; common PA conditional; no pixel ground truth."),indent=2)+"\n")
    print(s[s.scope.eq("full")].to_string(index=False))
    print("P6-D3 COMPLETED",a.out)
if __name__=="__main__": main()
