"""Evidence validation products and unchanged D21 C0/A2 retrospective comparison."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import resource

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

from experiments.ret_tracking import run_d22_online_ret as d22
from experiments.ret_tracking import run_d21_count as d21
from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.d21_count_figures import frames_export
from experiments.ret_tracking.pa_time_count import fit_steps, stop_counts
from experiments.ret_tracking.pa_time_model import fields
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d22_online_evidence import project


def read(root,day):
    z,_,_,t,_,_,_,status=raw.load(day)
    saved=pd.read_csv(d19.D18/day/"observations.csv")
    with np.load(root/day/"inputs.npz") as f:
        inputs=dict(f)
    return z,t,saved,inputs


def tracking(root,day,sensitivity_only=False):
    start=perf_counter()
    z,t,saved,source=read(root,day)
    data=d19.d18.Inputs(day)
    dest=root/day/("gaussian_sensitivity" if sensitivity_only else "gaussian")
    dest.mkdir()
    target=np.asarray(saved.subset=="EVALUATION")
    h=(source["timestamp_ns"]-source["timestamp_ns"][0])/3.6e12
    rows=[]
    frame_summaries=[]
    ref=d19.d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    cases=( [(m.name,False) for m in sorted((root/day).glob("E*_sensitivity"))]
            if sensitivity_only else [(m,True) for m in d22.MODES])
    with (dest/"history.jsonl").open("w") as log:
        for mode,primary in cases:
            with np.load(root/day/mode/"evidence.npz") as f:
                p=f["evidence"]
                v=f["publication_valid"]
                obs=f["pa_time_sum"]
            p=np.where(v,p,0)
            sampler=d19.patch_cache(data,v,z["radius_px"])
            for s,g in saved[saved.segment>=0].groupby("segment"):
                ix=g.index.to_numpy()
                t=h[ix]-h[ix[0]]
                yy=obs[ix]
                for alpha in ((.005,.01,.02) if primary else (.01,)):
                    tick=perf_counter()
                    b,trials,reason=stop_counts(fit_steps(yy,np.isfinite(yy),t,z["pa_deg"],"min",0,{},{}) ,
                                               alpha,"A2",8)
                    r=d21.pack(b,trials,reason,alpha,perf_counter()-tick)
                    rows.append(dict(mode=mode,segment=s,alpha=alpha,**r))
                    par=b[0]
                    models=fields(par,t,z["pa_deg"],"M1")[0]
                    case=dest/mode/f"{alpha:g}"/f"segment_{s:02d}"
                    d21.save_case(case,par,p,v,yy,models,s*8+np.arange(1,len(par)+1),
                                    ix,data,sampler,z,target,ref)
                    table=pd.read_csv(case/"frame.csv")
                    frame_summaries.append(table.assign(mode=mode,alpha=alpha,segment=s))
                    for pp,rr in trials:
                        log.write(json.dumps(dict(mode=mode,segment=s,alpha=alpha,params=pp.tolist(),**rr))+"\n")
    pd.DataFrame(rows).to_csv(dest/"selected.csv",index=False)
    pd.concat(frame_summaries,ignore_index=True).to_csv(dest/"frame_summary.csv",index=False)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def summarize(root,day):
    z,t,saved,source=read(root,day)
    data=d19.d18.Inputs(day)
    from experiments.ret_tracking.region_tracking_output import inverse_raster
    rp,rb,grid=inverse_raster(z["radius_px"],data.geometry.sx,data.geometry.sy)
    region=np.repeat(np.repeat(data.states==1,4,axis=1),4,axis=2)
    outer=((z["pa_deg"]>=87)&(z["pa_deg"]<=135))[:,None]&((z["radius_rsun"]>=7)&(z["radius_rsun"]<12))[None,:]
    trailing=((z["pa_deg"]>=87)&(z["pa_deg"]<=135))[:,None]&((z["radius_rsun"]>=4)&(z["radius_rsun"]<7))[None,:]
    low=((z["pa_deg"]>=25)&(z["pa_deg"]<=55))[:,None]
    weak=((z["pa_deg"]>=200)&(z["pa_deg"]<=220))[:,None]
    rows=[]
    loc=root/day
    modes=[loc/x for x in d22.MODES]+sorted(loc.glob("E*_sensitivity"))
    for dest in modes:
        with np.load(dest/"evidence.npz") as f:
            score=f["evidence"]
            valid=f["publication_valid"]
            v=f["velocity"]
        previous=None
        for i,pair in enumerate(z["pair_index"]):
            p=np.where(valid[i],score[i],0.)
            mask=grid&data.valid[i]&valid[i,rp,rb]
            xy=np.where(mask,p[rp,rb],0)
            angular=p.sum(1,dtype=float)
            radial=p.sum(0,dtype=float)
            cos=np.nan
            if previous is not None and source["ts"][i]-source["ts"][i-1]<=4500:
                den=np.linalg.norm(angular)*np.linalg.norm(previous)
                cos=float(np.dot(angular,previous)/den) if den else np.nan
            previous=angular if valid[i].any() else None
            radius=z["radius_px"]
            center_z=np.dot(radial,radius)/radial.sum() if radial.sum() else np.nan
            width=np.sqrt(np.dot(radial,(radius-center_z)**2)/radial.sum()) if radial.sum() else np.nan
            rows.append(dict(mode=dest.name,pair=pair,target=saved.subset.iloc[i]=="EVALUATION",
                adjacent_angular_cosine=cos,radius_width_px=width,
                available=bool(valid[i].any()),polar_mass=p.sum(dtype=float),
                inside_detected_cartesian_mass=xy[region[i]].sum(dtype=float),
                outside_detected_cartesian_mass=xy[~region[i]].sum(dtype=float),
                outer_band=p[outer].sum(dtype=float),trailing_band=p[trailing].sum(dtype=float),
                low_pa=p[low[:,0]].sum(dtype=float),weak_pa=p[weak[:,0]].sum(dtype=float),
                positive_velocity_mean=float(np.mean(v[i][p>0])) if (p>0).any() else np.nan))
    pd.DataFrame(rows).to_csv(loc/"evidence_diagnostics.csv",index=False)


def strict_qc(root,mode="E0"):
    """Isolate legacy finite-window QC contamination for the affected frames."""
    day="20240510"
    z,t,saved,a=read(root,day)
    with np.load(root/day/mode/"evidence.npz") as f:
        old=f["evidence"]
    p=a["polar"][d22.MODES[mode][0]]
    valid=a["polar_valid"].copy()
    valid[~a["accepted"]]=False
    rows=[]
    for i in np.flatnonzero(a["accepted"]):
        win,_=d22.get_trailing_window_indices(a["ts"],i,6.)
        if a["accepted"][win].all():
            continue
        new=compute_d1f_volumes_at_t(p,valid,a["radius_px"],a["ts"],i,win[a["accepted"][win]],d22.VELOCITY,float(a["rsun"]),tau_hours=3.)
        m=project(new,valid[i].T,d22.VELOCITY)["evidence"]
        shared=np.isfinite(m)&np.isfinite(old[i])
        rows.append(dict(pair=a["pair"][i],legacy_mass=np.nansum(old[i]),strict_mass=np.nansum(m),
                         l1=np.abs(m[shared]-old[i][shared]).sum(),qc_support=(~a["accepted"][win]).sum()))
    filename="finite_strict_QC_sensitivity.csv" if mode=="E0" else f"finite_strict_QC_sensitivity_{mode}.csv"
    pd.DataFrame(rows).to_csv(root/day/filename,index=False)


def plots(root,day):
    loc=root/day
    out=loc/"figures"
    out.mkdir()
    z,t,saved,a=read(root,day)
    data=d19.d18.Inputs(day)
    p={}
    for m in d22.MODES:
        with np.load(loc/m/"evidence.npz") as f:
            p[m]={k:f[k] for k in ("evidence","publication_valid","pa_time_sum","radius_time_sum")}
    pair=36 if day=="20101212" else 121 if day=="20240503" else 134
    i=int(np.flatnonzero(z["pair_index"]==pair)[0])
    rd=fig.rd_image(data,i)
    z0=np.where(data.valid[i],a["signed_z"][i],np.nan)
    radius=z["radius_rsun"]
    def norm(key,logarithmic=False):
        return raw.norm(np.concatenate([v[key].ravel() for v in p.values()]),logarithmic)
    for logarithmic in (False,True):
        g,ax=plt.subplots(3,6,figsize=(23,10),layout="constrained")
        for j,(mode,d) in enumerate(p.items()):
            po=np.where(d["publication_valid"][i],d["evidence"][i],np.nan)
            ret=raw.polar(ax[0,j],z["pa_deg"],radius,po,norm("evidence",logarithmic),f"{mode} | Pair {pair}")
            at=raw.time_plot(ax[1,j],t,z["pa_deg"],d["pa_time_sum"],norm("pa_time_sum",logarithmic),"PA–Time sum","PA [deg]")
            rt=raw.time_plot(ax[2,j],t,radius,d["radius_time_sum"],norm("radius_time_sum",logarithmic),"Radius–Time sum","Radius [R☉]")
            for panel in ax[1:,j]:
                panel.axvline(t[i],color="cyan",linewidth=.7)
        for row,mesh in zip(ax,(ret,at,rt)):
            g.colorbar(mesh,ax=list(row),label="Original RET score")
        g.savefig(out/("six_way_log_display.png" if logarithmic else "six_way_evidence.png"),dpi=116)
        plt.close(g)
    g,ax=plt.subplots(2,4,figsize=(15,8),layout="constrained")
    ax[0,0].imshow(rd)
    ax[0,0].set_title("Original canonical RD")
    hi=np.nanmax(abs(z0)) or 1.
    im=ax[1,0].imshow(z0[::-1],cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-hi,vcenter=0,vmax=hi))
    g.colorbar(im,ax=ax[1,0],label="Signed Z")
    ax[1,0].set_title("Original signed global Z")
    for j,m in enumerate(("E0","E1","E2"),1):
        raw.polar(ax[0,j],z["pa_deg"],radius,a["polar"][j-1,i].T,raw.norm(a["polar"][:,i]),m+" polar input")
        raw.polar(ax[1,j],z["pa_deg"],radius,p[m]["evidence"][i],norm("evidence"),m+" RET output")
    g.savefig(out/"polarity_decomposition.png",dpi=123)
    plt.close(g)
    for mode in ("E3","E4","E5"):
        with np.load(loc/mode/"recursive_outward_exact_static.npz") as f, np.load(loc/mode/"evidence.npz") as d:
            rec=f["evidence"][i]
            direct=d["evidence"][i]
            er=rec-direct
            limit=np.nanmax(abs(er)) or 1
            g,ax=plt.subplots(2,3,figsize=(14,8),layout="constrained")
            for panel,x,name,col in zip(ax.flat,(direct,rec,er,abs(er)),("Direct","Recursive outward + exact static","Signed difference","Absolute difference"),range(4)):
                mesh=raw.polar(panel,z["pa_deg"],radius,x,TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if col==2 else norm("evidence"),name)
                if col==2:
                    mesh.set_cmap("RdBu_r")
                g.colorbar(mesh,ax=panel)
            for x,label in ((direct,"Direct"),(rec,"Recursive outward")):
                ax[1,1].plot(radius,np.nansum(x,axis=0),label=label)
            for x,label in ((d["n_eff"][i],"Direct"),(f["n_eff"][i],"Recursive outward")):
                ax[1,2].plot(radius,np.nanmean(x,axis=0),label=label)
            for panel,title in zip(ax[1,1:],("Radial RET sum","Mean N_eff at selected velocity")):
                panel.set(xlabel="Radius [R☉]",title=title)
                panel.legend()
            g.savefig(out/f"{mode}_recursive_comparison.png",dpi=116)
            plt.close(g)


    g,ax=plt.subplots(3,6,figsize=(23,10),layout="constrained")
    for j,mode in enumerate(d22.MODES):
        observed=p[mode]["pa_time_sum"]
        fitted=np.full_like(observed,np.nan,dtype=float)
        for file in (loc/"gaussian"/mode/"0.01").glob("*/ownership.npz"):
            with np.load(file) as f:
                fitted[f["frame"]]=np.where(np.isfinite(observed[f["frame"]]),f["reconstruction"],np.nan)
        residual=observed-fitted
        for row,values,label in ((0,observed,"observed"),(1,fitted,"C0/A2 fit"),(2,np.maximum(residual,0),"positive residual")):
            mesh=raw.time_plot(ax[row,j],t,z["pa_deg"],values,norm("pa_time_sum"),f"{mode} | {label}","PA [deg]")
            ax[row,j].axvline(t[i],color="cyan",linewidth=.7)
    g.colorbar(mesh,ax=list(ax.flat),label="Original PA–Time RET score")
    g.suptitle("D21 retrospective Gaussian fit | alpha .01 | shared absolute scale")
    g.savefig(out/"gaussian_projection_comparison.png",dpi=116)
    plt.close(g)


def animate(root,day):
    start=perf_counter()
    z,t,saved,a=read(root,day)
    data=d19.d18.Inputs(day)
    loc=root/day
    target=d21.target_indices(saved.subset)
    maps={}
    owners={}
    details={}
    selected=pd.read_csv(loc/"gaussian/selected.csv").query("alpha==0.01")
    for mode in d22.MODES:
        with np.load(loc/mode/"evidence.npz") as f:
            maps[mode]=(f["evidence"],f["publication_valid"])
        owners[mode]=np.zeros(data.states.shape,np.int32)
        details[mode]=selected[selected["mode"]==mode].set_index("segment")
        for f in (loc/"gaussian"/mode/"0.01").glob("*/ownership.npz"):
            with np.load(f) as x:
                owners[mode][x["frame"]]=x["patch_owners"]
    scale=max(float(np.nanmax(np.where(v,p,np.nan))) for p,v in maps.values()) or 1
    signed_max=np.max(np.abs(a["signed_z"])) or 1
    target_cases=[]
    for topic in ("evidence","ownership"):
        dest=loc/"animations"/topic
        dest_frames=dest/"frames"
        dest_frames.mkdir(parents=True)
        files=[]
        for i in target:
            rd=fig.rd_image(data,i)
            detection=data.states[i]==1
            tiles=[fig.panel(Image.fromarray(rd),"Original RD")]
            if topic=="evidence":
                v=np.where(data.valid[i],a["signed_z"][i],np.nan)
                cmap=plt.cm.RdBu_r.with_extremes(bad="#8b96a2")
                image=Image.fromarray(cmap((v[::-1]+signed_max)/(2*signed_max),bytes=True)[...,:3])
                tiles.append(fig.panel(image,"Signed global Z | date-shared scale"))
                for mode,(e,va) in maps.items():
                    tiles.append(fig.panel(fig.polar_frame(e[i],va[i],scale),f"{mode} | absolute RET 0–{scale:.2f}"))
            else:
                tiles.append(fig.panel(fig.patch_overlay(rd,detection),"Detected P04"))
                for mode in d22.MODES:
                    s=saved.segment.iloc[i]
                    label=f"{mode} | K {details[mode].loc[s,'selected_k']} | active {details[mode].loc[s,'active']}" if s>=0 else f"{mode} | QC / unavailable"
                    tiles.append(d19.d18.view_patch(rd,detection,owners[mode][i],3,label))
            path=dest_frames/f"Pair{z['pair_index'][i]:03d}.png"
            title=data.header(i)+(" | direct evidence | target-day only" if topic=="evidence" else
                   " | D21 C0/A2 alpha .01 | retrospective | independent model IDs")
            fig.canvas(tiles,title,4).save(path,compress_level=2)
            files.append(path)
            if day=="20101212" and z["pair_index"][i] in (33,34,36,38,40,42,44,49):
                target_cases.append(path)
        frames_export(dest,files,target,data,z,saved)
    g,ax=plt.subplots(4,4,figsize=(16,9),layout="constrained")
    for axis,source in zip(ax.flat,target_cases):
        with Image.open(source) as im:
            axis.imshow(im)
        axis.set_title(str(source.parent.parent.name)+" "+source.stem,fontsize=9)
        axis.axis("off")
    if target_cases:
        g.savefig(loc/"figures"/"representative_frames.png",dpi=120)
    plt.close(g)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def verify(root):
    from zipfile import ZipFile
    entries=[]
    parity_summary=[]
    for day in raw.DAYS:
        loc=root/day
        z,t,saved,a=read(root,day)
        wanted=d21.target_indices(saved.subset)
        for mode in d22.MODES:
            with np.load(loc/mode/"evidence.npz") as f:
                np.testing.assert_array_equal(f["utc_ns"],z["timestamp_ns"])
                valid=f["publication_valid"]
                assert not valid[~a["accepted"]].any()
                score=f["evidence"]
                assert np.all(score[valid]>=0)
                np.testing.assert_array_equal(f["pa_time_sum"],raw.project(score,valid,2)[0])
        for mode in ("E3","E4","E5"):
            tab=pd.read_csv(loc/mode/"recursion_parity.csv")
            target=tab[tab.pair.isin(z["pair_index"][wanted]) & (tab.common>0)]
            parity_summary.append(dict(date=day,mode=mode,frames=len(target),
                max_abs=float(target.max_abs.max()),mae=float(target.mae.mean()),
                relative_l1=float(target.relative_l1.mean()),relative_l2=float(target.relative_l2.mean()),
                correlation=float(target.correlation.mean()),velocity_agreement=float(target.velocity_agreement.mean()),
                support_mae=float(target.support_mae.mean()),effective_support_mae=float(target.effective_support_mae.mean()),
                direct_mass=float(target.direct_mass.sum()),recursive_mass=float(target.recursive_mass.sum())))
        for what in ("evidence","ownership"):
            d=loc/"animations"/what
            metadata=json.loads((d/"export.json").read_text())
            manifest=pd.read_csv(d/"target_manifest.csv")
            np.testing.assert_array_equal(manifest.pair,z["pair_index"][wanted])
            np.testing.assert_array_equal(pd.to_datetime(manifest.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          z["timestamp_ns"][wanted])
            with Image.open(d/"tracking.gif") as im,ZipFile(d/"tracking.zip") as zipf:
                assert im.n_frames==len(wanted) and manifest.filename.tolist()==zipf.namelist() and zipf.testzip() is None
            entries.append(dict(date=day,topic=what,qc_excluded=int((~a["accepted"][wanted]).sum()),**metadata))
    pd.DataFrame(entries).to_csv(root/"verified_exports.csv",index=False)
    pd.DataFrame(parity_summary).to_csv(root/"recursion_target_day_summary.csv",index=False)
    paths=[Path(__file__),Path(__file__).with_name("d22_synthetic.py"),Path(__file__).with_name("pa_time_count.py"),
           Path(__file__).with_name("d21_count_figures.py"),Path(__file__).with_name("run_d21_count.py"),
           Path(__file__).parents[2]/"tests/test_d22_online_evidence.py"]
    (root/"review_source_hashes.json").write_text(json.dumps({str(p):raw.sha(p) for p in paths},indent=2)+"\n")
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("tracking","summarize","plots","animate","synthetic","strict_qc","verify","tracking_sensitivity"))
    a.add_argument("--date",choices=raw.DAYS,default=raw.DAYS[0])
    a.add_argument("--mode",choices=("E0","E1","E2"),default="E0")
    a.add_argument("--run-id",default="v01")
    args=a.parse_args()
    root=d22.OUT/args.run_id
    if args.stage=="synthetic":
        from experiments.ret_tracking.d22_synthetic import calculate
        calculate(root)
    elif args.stage=="strict_qc":
        strict_qc(root,args.mode)
    elif args.stage=="verify":
        verify(root)
    elif args.stage=="tracking_sensitivity":
        tracking(root,args.date,sensitivity_only=True)
    else:
        {"tracking":tracking,"summarize":summarize,"plots":plots,"animate":animate}[args.stage](root,args.date)


if __name__=="__main__":
    main()
