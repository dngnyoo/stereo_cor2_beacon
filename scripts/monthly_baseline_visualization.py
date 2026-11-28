"""Read-only daily and monthly visualization of completed baseline audit runs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from PIL import Image
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.standard_stages import STAGE_BY_NAME
from cme_pipeline.family_colors import family_color
from cme_pipeline.family_stage_diagnostics import _base, _contour, _load, _annotate
from cme_pipeline.tracking_comparison import _frame_tracks

def stage_root(run, stage):
    folder = STAGE_BY_NAME[stage].folder
    return run/"stage_runs"/("01_02_preprocessing_detection" if stage in ("preprocessing","detection") else folder)

def saved(run, stage):
    root = stage_root(run,stage)
    meta = verify_stage(root,stage)
    return {k:root/v["path"] for k,v in meta["outputs"].items()}

def completed(run):
    p = run/"full_run_summary.json"
    if not p.is_file():
        return False
    try:
        report = json.loads(p.read_text())
    except json.JSONDecodeError:
        return False
    return report.get("status")=="COMPLETED" and report.get("target_stage")=="validation"

def fill(ax, mask, color, alpha=.30):
    if not mask.any():
        return
    rgba = np.zeros((*mask.shape,4),dtype=np.float32)
    rgba[mask] = to_rgba(color,alpha)
    ax.imshow(rgba,origin="lower",extent=(-.5,255.5,-.5,255.5),
              interpolation="nearest",zorder=4)

def family_panel(ax, stacks, i, *, pixel=False, observed=None):
    shape = (256,256) if pixel else (64,64)
    overlaps = np.zeros(shape,np.uint16)
    for fid, stack in sorted(stacks.items()):
        mask = stack[i]
        if not mask.any():
            continue
        color = family_color(fid)
        overlaps += mask
        if observed is None:
            fill(ax,mask,color)
            _contour(ax,mask,color,pixel=pixel)
        else:
            old = observed==int(fid[5:])
            extra = mask & ~old
            fill(ax,extra,color)
            _contour(ax,old,color)
            _contour(ax,extra,color,ls="dashed")
        y,x = np.nonzero(mask)
        scale = 1 if pixel else 4
        shift = 0 if pixel else 1.5
        ax.text(x.mean()*scale+shift,y.mean()*scale+shift,fid,color=color,
                fontsize=6,bbox=dict(facecolor="black",alpha=.65,edgecolor="none"),zorder=12)
    _contour(ax,overlaps>1,"magenta",pixel=pixel,ls="dashed")

def save_gif(paths, destination, duration):
    images = []
    try:
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        if images:
            images[0].save(destination,save_all=True,append_images=images[1:],
                           duration=duration,loop=0)
    finally:
        for im in images:
            im.close()

def daily(run, destination, duration=500, stride=1, external=False):
    if not completed(run):
        raise ValueError("Run must be completed through validation")
    date = json.loads((run/"full_run_summary.json").read_text())["date"]
    seg = stage_root(run,"segmentation")
    rec = stage_root(run,"recovery")
    manifest,rd,valid,owners,states,decisions,rasters,center,pixels = _load(seg,"segmentation")
    rec_files = saved(run,"recovery")
    with np.load(rec_files["family_recovered_patch_masks"],allow_pickle=False) as z:
        recovered = {k.removeprefix("rec_"):z[k] for k in z.files if k.startswith("rec_")}
    admitted = set(decisions.loc[decisions.status.eq("ADMITTED"),"family_id"])
    if set(recovered)!=admitted or any(x.shape!=owners.shape or x.dtype!=np.bool_ for x in recovered.values()):
        raise ValueError("Recovery family masks mismatch")
    det = saved(run,"detection")
    raw = np.load(det["detection_scores"].parent/"patch_state_p04.npy",mmap_mode="r")
    qc = np.load(det["patch_activation"],mmap_mode="r")
    qct = pd.read_csv(det["frame_qc"])
    if raw.shape!=owners.shape or qc.shape!=owners.shape or not np.array_equal(qct.pair_index,manifest.pair_index):
        raise ValueError("Detection and ownership alignment mismatch")
    stamps = pd.to_datetime(manifest.end_time,utc=True)
    indices = np.flatnonzero(stamps.dt.strftime("%Y%m%d").eq(str(date)).to_numpy())
    if not len(indices):
        raise ValueError("No evaluation-date RD pairs")
    destination.mkdir(parents=True,exist_ok=False)
    folder = destination/"frames"
    folder.mkdir()
    paths,rows = [],[]
    for i in indices:
        i=int(i)
        pair=int(manifest.iloc[i].pair_index)
        own=owners[i]
        tracks=_frame_tracks(own,rasters["patch_pa"],rasters["patch_rad"])
        observed_states=states[(states.pair_index==pair)&states.state.eq("OBSERVED")]
        lookup={int(r.track_id):r for _,r in observed_states.iterrows()}
        # Preserve family identity, not independently inferred components.
        accepted=np.isin(own,[int(fid[5:]) for fid in admitted])
        added=np.zeros((64,64),bool)
        rec_union=np.zeros((64,64),bool)
        seg_union=np.zeros((256,256),bool)
        for fid,stack in recovered.items():
            rec_union |= stack[i]
            added |= stack[i] & ~(own==int(fid[5:]))
        for stack in pixels.values():
            seg_union |= stack[i]
        rows.append(dict(pair_index=pair,end_time=str(stamps.iloc[i]),qc_status=qct.iloc[i].status,
                         raw_detected_patches=int((raw[i]>0).sum()),qc_detected_patches=int((qc[i]>0).sum()),
                         owned_patches=int((own>0).sum()),admitted_observed_patches=int(accepted.sum()),
                         recovery_union_patches=int(rec_union.sum()),family_added_union_patches=int(added.sum()),
                         segmented_pixels=int(seg_union.sum())))
        if len(rows)>1 and (len(rows)-1)%stride and i!=indices[-1]:
            continue
        fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
        axes=axes.ravel()
        titles=["01 Original RD","02 D4 detection (after QC)","03 A5b ownership",
                "05 Admitted ownership","06 Recovery (dashed: family-added)","07 Final pixel masks"]
        for ax,title in zip(axes,titles):
            _base(ax,rd[i],valid[i],title)
            ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel("");ax.set_ylabel("")
        _contour(axes[1],raw[i]>0,"#999999",ls="dashed",lw=.7)
        fill(axes[1],qc[i]>0,"yellow")
        _contour(axes[1],qc[i]>0,"yellow")
        for t in tracks:
            fid=f"FAM_T{int(t['track_id']):02d}"
            color=family_color(fid)
            for ax in ([axes[2],axes[3]] if fid in admitted else [axes[2]]):
                _contour(ax,t["mask"],color)
                _annotate(ax,fid,t,center,lookup.get(t["track_id"]),color=color)
        family_panel(axes[4],recovered,i,observed=own)
        family_panel(axes[5],pixels,i,pixel=True)
        fig.suptitle(f"{date} | Pair {pair} | {stamps.iloc[i]:%H:%M:%S} UTC | QC: {qct.iloc[i].status} | RD DN/s [-600,600]")
        path=folder/f"pair_{pair:03d}.png"
        fig.savefig(path,dpi=100);plt.close(fig)
        paths.append(path)
    save_gif(paths,destination/"pipeline_6panel.gif",duration)
    pd.DataFrame(rows).to_csv(destination/"frame_metrics.csv",index=False)
    catalog=saved(run,"catalog")
    frames=pd.read_csv(catalog["height_time"])
    fig,ax=plt.subplots(figsize=(10,5))
    frames["timestamp"]=pd.to_datetime(frames.timestamp,utc=True)
    frames=frames[frames.timestamp.dt.strftime("%Y%m%d").eq(str(date))]
    for fid,part in frames.groupby("family_id"):
        part=part.sort_values("timestamp")
        ax.plot(part.timestamp,part.front_rsun,".-",color=family_color(fid),label=fid)
    if len(frames):
        ax.legend(fontsize=7,ncol=3)
    ax.set(title=f"{date}: observed leading front",ylabel="Rsun",xlabel="UTC")
    fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(destination/"height_time.png",dpi=130);plt.close(fig)
    # Track lifetime is observed-pair count, not an inferred physical lifetime.
    obs=states[states.state.eq("OBSERVED")].copy()
    obs=obs.merge(manifest[["pair_index","end_time"]],on="pair_index",validate="many_to_one",suffixes=("","_manifest"))
    times=pd.to_datetime(obs["end_time_manifest"] if "end_time_manifest" in obs else obs["end_time"],utc=True)
    obs=obs[times.dt.strftime("%Y%m%d").eq(str(date))]
    lifetime=obs.groupby("track_id").pair_index.nunique().rename("observed_pairs").reset_index()
    lifetime.to_csv(destination/"track_observed_pairs.csv",index=False)
    decisions.to_csv(destination/"gate_decisions.csv",index=False)
    if external:
        external_saved(run,destination/"external",manifest)
    (destination/"visualization_manifest.json").write_text(json.dumps(dict(
        source_run=str(run),date=date,frames=len(paths),evaluation_pairs=len(indices),
        stride=stride,read_only=True,external=external,
        gate_scope="admitted family ownership, not per-frame qualification",
        recovery_scope="family-added relative to saved ownership; overlaps possible"),indent=2)+"\n")

def external_saved(run,destination,manifest):
    from cme_pipeline.core.standard_config import StandardConfig
    from cme_pipeline.external_validation_visualization import render
    validation=saved(run,"validation")
    reports=json.loads(validation["evaluation_metrics"].read_text())["catalogs"]
    sources={n:r["references"] for n,r in reports.items() if r.get("status")=="COMPLETED"}
    results={}
    for name in sources:
        keys=["matched_events"]
        if name=="MVCC":
            keys+=["observation_alignment","frame_scores"]
        results[name]={k:pd.read_csv(validation[name.lower()+"_"+k]) for k in keys}
    # Config snapshot at Stage 09 includes verified solar radius from orchestration.
    root=stage_root(run,"validation")
    cfg=StandardConfig(root/"config_snapshot.json",json.loads((root/"config_snapshot.json").read_text()))
    render(cfg,stage_root(run,"segmentation"),manifest,results,reports,sources,
           saved(run,"catalog")["height_time"],destination,"all")

def monthly(batch,destination):
    # Snapshot only completed days from atomic per-day summaries. Do not read
    # mutable stage artifacts from a running day.
    d=pd.read_csv(batch/"daily_summary.csv",dtype={"date":str})
    t=pd.read_csv(batch/"stage_runtime.csv",dtype={"date":str})
    d=d[d.status.eq("COMPLETED")].copy()
    d=d[d.date.map(lambda x:completed(batch/x/"run"))]
    t=t[t.date.isin(d.date)&t.status.eq("COMPLETED")]
    if d.empty:
        raise ValueError("No completed days")
    destination.mkdir(parents=True,exist_ok=False)
    p=t.pivot(index="date",columns="stage",values="wall_sec")
    p=p.reindex(columns=[s for s in STAGE_BY_NAME if s in p])
    p.to_csv(destination/"runtime_by_date.csv")
    p.describe(percentiles=[.5,.95]).T.to_csv(destination/"runtime_statistics.csv")
    ax=p.plot.bar(stacked=True,figsize=(13,5));ax.set(ylabel="Wall seconds",title="Daily stage runtime (completed dates)")
    ax.figure.tight_layout();ax.figure.savefig(destination/"runtime_breakdown.png",dpi=140);plt.close(ax.figure)
    for name,cols,ylabel in [
        ("tracking_gates",["tracks_total","admitted_families","catalog_events"],"Candidates (per run)"),
        ("rd_coverage",["rd_pairs_total","rd_pairs_day"],"RD pairs"),
        ("catalog_matches",["SEEDS_matched_events","CACTus_matched_events","MVCC_matched_events"],"Matched events"),
        ("catalog_iou",["SEEDS_mean_matched_angular_iou","CACTus_mean_matched_angular_iou","MVCC_mean_matched_angular_iou"],"Mean matched angular IoU (distinct metrics)")]:
        cols=[c for c in cols if c in d and d[c].notna().any()]
        if cols:
            ax=d.set_index("date")[cols].plot(marker=".",figsize=(13,5))
            ax.set(ylabel=ylabel,title=name.replace("_"," ").title())
            ax.tick_params(axis="x",rotation=45)
            ax.figure.tight_layout();ax.figure.savefig(destination/(name+".png"),dpi=140);plt.close(ax.figure)
    d.to_csv(destination/"completed_daily_summary.csv",index=False)
    # Aggregate saved daily diagnostics when available; date is the run key.
    for filename,output in [("track_observed_pairs.csv","track_observed_pairs"),("gate_decisions.csv","gate_decisions"),("frame_metrics.csv","frame_metrics")]:
        tables=[]
        for day in d.date:
            path=destination.parent/"daily"/day/filename
            if path.is_file():
                tables.append(pd.read_csv(path).assign(evaluation_date=day))
        if tables:
            pd.concat(tables,ignore_index=True).to_csv(destination/(output+".csv"),index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--date",action="append",help="YYYYMMDD; repeat for several days")
    p.add_argument("--all-days",action="store_true")
    p.add_argument("--monthly",action="store_true")
    p.add_argument("--external",action="store_true")
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--duration-ms",type=int,default=500)
    a=p.parse_args()
    batch=a.batch.resolve();output=a.output.resolve()
    if output==batch or output.is_relative_to(batch):
        p.error("Output must be outside source batch")
    if a.stride<1 or a.duration_ms<1 or not(a.date or a.all_days or a.monthly):
        p.error("Select dates/all-days/monthly and positive stride/duration")
    dates=a.date or []
    if a.all_days:
        dates=sorted(set(dates+[x.name for x in batch.iterdir() if x.is_dir() and len(x.name)==8 and x.name.isdigit() and completed(x/"run")]))
    failed=[]
    for day in dates:
        if len(day)!=8 or not day.isdigit():
            p.error("Invalid date")
        print("RENDER",day,flush=True)
        try:
            daily(batch/day/"run",output/"daily"/day,a.duration_ms,a.stride,a.external)
        except Exception as exc:
            failed.append(day)
            print(f"FAILED {day}: {exc}",flush=True)
    if a.monthly:
        monthly(batch,output/"monthly")
    return int(bool(failed))

if __name__=="__main__":
    raise SystemExit(main())
