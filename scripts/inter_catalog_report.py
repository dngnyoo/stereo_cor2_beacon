"""Consolidate common-RD metrics and all-catalog event time/PA diagnostics."""
from __future__ import annotations
import argparse,json,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_ours import read_legacy,own_events,external_events
from cme_pipeline.stages.validation.inter_catalog_agreement import compare_pa
from cme_pipeline.stages.validation.inter_catalog_global_frames import cactus_anchor_rows
from cme_pipeline.stages.validation.validate_cactus import sector,merge_intervals
from cme_pipeline.diagnostics.external_validation_visualization import gif

def long_frames(common,cactus,area):
    pieces=[]
    for table,col,metric in [(common,"angular_iou","angular"),(cactus,"angular_iou","cactus_liftoff_angular"),(area,"iou","area")]:
        x=table.copy()
        x["stamp"]=pd.to_datetime(x["anchor_stamp"] if "anchor_stamp" in x else x["stamp"],utc=True,format="mixed")
        x["metric"]=metric
        if metric=="area":
            x["metric"]=np.where(x.catalog_a.eq("Ours_PROFILE"),"profile_area","sector_area")
            x["catalog_a"]=x.catalog_a.str.replace(r"_(SECTOR|PROFILE)$","",regex=True)
            x["catalog_b"]=x.catalog_b.str.replace(r"_(SECTOR|PROFILE)$","",regex=True)
        x["value"]=x[col] if col in x else np.nan
        pieces.append(x[["stamp","catalog_a","catalog_b","metric","value","status"]])
    y=pd.concat(pieces,ignore_index=True)
    if y.duplicated(["stamp","catalog_a","catalog_b","metric"]).any():raise ValueError("Duplicate frame metric")
    return y

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("legacy-run","common-run","area-run","agreement-run","cache-root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--date",required=True)
    p.add_argument("--event-tolerance-min",type=float,default=120)
    p.add_argument("--max-pa-deg",type=float,default=30)
    p.add_argument("--gottingen-display-tolerance-sec",type=float,default=1800)
    p.add_argument("--visualize",action="store_true")
    a=p.parse_args(argv)
    if not np.isfinite(a.gottingen_display_tolerance_sec) or a.gottingen_display_tolerance_sec<0:p.error("Invalid display tolerance")
    hashes={}
    def read(path):
        hashes[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    def csv(path):return pd.read_csv(read(path))
    common=csv(a.common_run/"common_rd_frame_scores.csv")
    cactus=csv(a.common_run/"cactus_liftoff_angular_scores.csv")
    area=csv(a.area_run/"mask_frame_scores.csv")
    am=json.loads(read(a.area_run/"summary.json").read_text())
    if not am.get("matched_representation"):raise ValueError("Use matched representation area run")
    for path in (a.common_run/"common_rd_frame_scores.csv",a.common_run/"seeds_anchor_geometry.csv",a.common_run/"mvcc_anchor_geometry.csv"):
        expected=am["sources"].get(str(path.resolve()))
        if expected!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError("Area run does not match frozen common geometry")
    f=long_frames(common,cactus,area)
    anchors=sorted(pd.to_datetime(common.anchor_stamp,utc=True,format="mixed").unique())
    for _,g in f.groupby(["catalog_a","catalog_b","metric"]):
        if set(g.stamp)!=set(anchors):raise ValueError("Frame grids differ")
    if any(t.strftime("%Y%m%d")!=a.date for t in anchors):raise ValueError("Date mismatch")
    inv=pd.read_csv(read(a.agreement_run/"availability.csv"),dtype={"date":str})
    names=["Ours","SEEDS","MVCC","CACTus","Gottingen"]
    frames,paths=read_legacy(a.legacy_run,a.date)
    for path in paths:read(path)
    events={"Ours":[e for e in own_events(frames) if e["start"].strftime("%Y%m%d")==a.date]}
    for name in names[1:]:
        if not ((inv.catalog==name)&(inv.date==a.date)&(inv.status=="AVAILABLE")).any():continue
        events[name]=external_events(read(a.agreement_run/(name.lower()+"_normalized_events.csv")),{a.date})
    summaries=[];pairs=[]
    for l,r in itertools.combinations(names,2):
        for mode in (["strict_single_pa","multi_pa_sensitivity"] if r=="Gottingen" else ["single_pa"]):
            rec=dict(catalog_a=l,catalog_b=r,pa_policy=mode,tolerance_min=a.event_tolerance_min,max_pa_deg=a.max_pa_deg)
            if l not in events or r not in events:
                summaries.append(dict(rec,status="UNAVAILABLE"));continue
            x,y=events[l],events[r]
            if mode=="strict_single_pa":y=[e for e in y if len(e["pa_values"])==1]
            rows,sm=compare_pa(x,y,a.event_tolerance_min,a.max_pa_deg)
            if mode=="strict_single_pa" and not y:
                sm.update(agreement_dice=None,matched_fraction_a=None,matched_fraction_b=None)
            summaries.append(dict(rec,status="NO_EVALUABLE_REFERENCE" if mode=="strict_single_pa" and not y else "SCORED" if y and x else "NO_EVENTS",**sm))
            pairs.extend(dict(rec,**row) for row in rows)
    a.output.mkdir(parents=True,exist_ok=False)
    f.to_csv(a.output/"all_frame_metrics_long.csv",index=False)
    for name,metrics in [("angular",["angular","cactus_liftoff_angular"]),("area",["sector_area","profile_area"])]:
        x=f[f.metric.isin(metrics)]
        x.pivot(index="stamp",columns=["metric","catalog_a","catalog_b"],values="value").to_csv(a.output/(name+"_frame_matrix.csv"))
    sm=f.groupby(["catalog_a","catalog_b","metric"]).value.agg(["mean","count","size"]).reset_index()
    sm.to_csv(a.output/"global_metric_summary.csv",index=False)
    pd.DataFrame(summaries).to_csv(a.output/"event_time_pa_summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(a.output/"event_time_pa_pairs.csv",index=False)
    # Include unsupported metrics as explicit missing values, not numerical zeros.
    matrix=sm.pivot(index=["catalog_a","catalog_b"],columns="metric",values="mean").reindex(pd.MultiIndex.from_tuples(list(itertools.combinations(names,2)),names=["catalog_a","catalog_b"]))
    # canonical pair orientation for the SEEDS/CACTus and MVCC/CACTus rows is already consistent.
    matrix.to_csv(a.output/"catalog_metric_matrix.csv")
    if a.visualize:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pre=a.legacy_run/"acquisition/preprocessed"
        manifest=csv(pre/"01_rd_manifest.csv")
        manifest["stamp"]=pd.to_datetime(manifest.end_time,utc=True,format="mixed")
        if manifest.stamp.duplicated().any():raise ValueError("Duplicate RD stamp")
        idx=dict(zip(manifest.stamp,range(len(manifest))))
        rd=np.load(read(pre/"north_up_RD_DNs_per_second.npy"),mmap_mode="r")
        valid=np.load(read(pre/"north_up_pair_valid_masks.npy"),mmap_mode="r")
        if rd.shape!=valid.shape or len(rd)!=len(manifest):raise ValueError("RD shape mismatch")
        from astropy.io import fits
        from astropy.wcs import WCS
        wcs=WCS(fits.Header.fromstring(read(pre/"target_wcs_header.txt").read_text(),sep="\n"))
        yy,xx=np.indices(rd.shape[1:])
        lon,lat=wcs.pixel_to_world_values(xx,yy)
        pa=np.degrees(np.arctan2(-((lon+180)%360-180),lat))%360
        sx,sy=wcs.world_to_pixel_values(0.,0.)
        rad=np.hypot(xx-sx,yy-sy)/am["rsun_px"]
        refs={n:csv(a.common_run/(n.lower()+"_anchor_geometry.csv")) for n in ("SEEDS","MVCC")}
        for n,x in refs.items():x["stamp"]=pd.to_datetime(x.stamp,utc=True,format="mixed")
        common["stamp"]=pd.to_datetime(common.anchor_stamp,utc=True,format="mixed")
        days=inv.loc[(inv.catalog=="CACTus")&(inv.status=="AVAILABLE"),"date"]
        ce=pd.concat([csv(a.cache_root/"cactus/normalized"/day/"cactus_events.csv") for day in days],ignore_index=True)
        cm=json.loads(read(a.common_run/"cactus_liftoff_summary.json").read_text())
        ca=cactus_anchor_rows(ce,anchors,cm["time_padding_sec"])
        paths=[]
        got_display={}
        for e in events.get("Gottingen",[]):
            nearest=min(anchors,key=lambda t:abs((e["start"]-t).total_seconds()))
            if abs((e["start"]-nearest).total_seconds())<=a.gottingen_display_tolerance_sec:
                got_display.setdefault(nearest,[]).append(e)
        def angular_mask(rows):
            z=np.zeros(pa.shape,bool)
            for c,w in rows:z|=np.abs((pa-c+180)%360-180)<=w/2
            return z
        for t in anchors:
            i=idx[t];domain=valid[i]&(rad>=am["rmin"])&(rad<=am["rmax"])&np.isfinite(rd[i])
            own=frames[frames.stamp.eq(t)]
            rows={"Ours":own[["cpa_deg","angular_width_deg"]].to_numpy(),"CACTus":ca[t][:,:2]}
            unknown=set()
            for n,x in refs.items():
                r=common[(common.stamp==t)&(common.catalog_a=="Ours")&(common.catalog_b==n)].iloc[0]
                if r.policy_b=="UNKNOWN":unknown.add(n)
                rows[n]=x[x.stamp.eq(pd.Timestamp(r.stamp_b))][["cpa","width"]].to_numpy() if pd.notna(r.stamp_b) else np.empty((0,2))
            fig,axes=plt.subplots(1,5,figsize=(18,4))
            g=angular_mask(rows["Ours"])&domain
            for ax,n in zip(axes,names):
                ax.imshow(np.ma.masked_where(~domain,rd[i]),origin="lower",cmap="gray",vmin=-600,vmax=600)
                if n=="Gottingen":
                    # Draw point PA only near reported onset; never invent angular width or duration.
                    near=got_display.get(t,[])
                    for e in near:
                        for angle in e["pa_values"]:
                            q=np.deg2rad(angle);r=np.array([am["rmin"],am["rmax"]])*am["rsun_px"]
                            ax.plot(sx-r*np.sin(q),sy+r*np.cos(q),color="cyan",ls="--")
                    title="Gottingen | onset PA only" if n in events else "Gottingen unavailable"
                    if near:
                        details = []
                        for e in near:
                            onset = e["start"]
                            delta_min = abs((onset-t).total_seconds()) / 60
                            details.append(f"{onset:%H:%M:%S} (dt={delta_min:.1f} min)")
                        title += "\n" + "; ".join(details)
                    ax.set_title(title)
                elif n in unknown:ax.set_title(n+" unknown")
                else:
                    z=angular_mask(rows[n])&domain
                    rgba=np.zeros((*z.shape,4))
                    rgba[g&~z]=[0,1,.4,.5];rgba[z&~g]=[1,.2,.6,.5];rgba[z&g]=[1,1,0,.6]
                    if n=="Ours":rgba[g]=[0,1,.4,.5]
                    ax.imshow(rgba,origin="lower")
                    score=f[(f.stamp==t)&(f.catalog_a=="Ours")&(f.catalog_b==n)&f.metric.isin(["angular","cactus_liftoff_angular"])]
                    value=score.value.iloc[0] if len(score) else np.nan
                    ax.set_title(n if n=="Ours" else f"{n} | angular {value:.3f}")
                ax.axis("off")
            fig.suptitle(f"{t} UTC | angular display only; CACTus liftoff proxy; Gottingen PA at onset")
            fig.tight_layout();path=a.output/f"angular_{i:03d}.png";fig.savefig(path,dpi=100);plt.close(fig);paths.append(path)
        gif(paths,a.output/"all_catalog_angular.gif")
    (a.output/"provenance.json").write_text(json.dumps(dict(sources=hashes,limitations="Frame IoUs and event time/PA are separate. CACTus liftoff interval is not visibility. Gottingen selected events, no width or height; strict single PA plus multi-PA sensitivity. Absence is report absence, not verified negative. Pairwise nonempty denominators differ."),indent=2)+"\n")
    print(matrix.to_string());print(pd.DataFrame(summaries).to_string(index=False))

if __name__=="__main__":main()
