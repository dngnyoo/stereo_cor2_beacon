"""D21 retrospective fit reuse, D24 diagnostics, and target-day media."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking import d22_ret_review as ref
from experiments.ret_tracking import d23_static_review as style
from experiments.ret_tracking.region_tracking_output import inverse_raster
from experiments.ret_tracking.run_d24_polarity_fusion import BASE,D22,D23,MODES,OUT,base,d23,read,verify_bounds

GAUSSIAN = dict(projection="PA-Time Sum",model="M1",loss="normalized SSE",overlap_penalty=0,
                count_penalty=.01,rule="A2",K_budget=8,initialization="cold residual starts",
                ownership="O2",timing="retrospective archived D21 segments")


def cases(root,day,mode):
    return (D23/day/"gaussian"/BASE[mode] if mode in BASE else root/day/"gaussian"/mode)/"0.01"


def track(root,day):
    start=perf_counter()
    z,_,saved,source=ref.read(D22,day)
    data=ref.d19.d18.Inputs(day)
    dest=root/day/"gaussian"
    dest.mkdir()
    target=np.asarray(saved.subset=="EVALUATION")
    h=(source["timestamp_ns"]-source["timestamp_ns"][0])/3.6e12
    original=json.loads((D23/"config.json").read_text())
    assert original["Gaussian"]==GAUSSIAN
    sels=pd.read_csv(D23/day/"gaussian"/"selected.csv")
    sums=pd.read_csv(D23/day/"gaussian"/"frame_summary.csv")
    references=ref.d19.d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    rows,summary,archive=[],[],[]
    with (dest/"history.jsonl").open("x") as log:
        for mode in MODES:
            a=read(root,day,mode,("evidence","publication_valid","pa_time_sum","utc_ns","pair"))
            np.testing.assert_array_equal(a["utc_ns"],z["timestamp_ns"])
            np.testing.assert_array_equal(a["pair"],z["pair_index"])
            p,valid,obs=a["evidence"],a["publication_valid"],a["pa_time_sum"]
            p=np.where(valid,p,0)
            sampler=None if mode in BASE else ref.d19.patch_cache(data,valid,z["radius_px"])
            for segment,g in saved[saved.segment>=0].groupby("segment"):
                ix=g.index.to_numpy()
                yy=obs[ix]
                case=cases(root,day,mode)/f"segment_{segment:02d}"
                if mode in BASE:
                    original_mode=BASE[mode]
                    item=sels[(sels["mode"]==original_mode)&(sels.segment==segment)].iloc[0]
                    assert np.isclose(item.count_penalty,item.selected_k*GAUSSIAN["count_penalty"])
                    with np.load(case/"ownership.npz") as old:
                        np.testing.assert_array_equal(old["frame"],ix)
                        np.testing.assert_array_equal(old["utc_ns"],z["timestamp_ns"][ix])
                        np.testing.assert_allclose(old["reconstruction"]+old["residual"],yy,rtol=1e-7,atol=1e-10)
                        assert len(old["parameters"])==item.selected_k
                        patch_owners=old["patch_owners"]
                        assert not np.any((patch_owners>0)&(data.states[ix]!=1))
                    rows.append(dict(item.to_dict(),mode=mode,reused=True))
                    summary.append(sums[(sums["mode"]==original_mode)&(sums.segment==segment)].assign(mode=mode))
                    archive.extend(dict(mode=mode,segment=segment,path=str(case/name),sha256=base.raw.sha(case/name))
                                   for name in ("ownership.npz","frame.csv","patches.csv.gz"))
                    continue
                t=h[ix]-h[ix[0]]
                tick=perf_counter()
                best,trials,reason=ref.stop_counts(ref.fit_steps(yy,np.isfinite(yy),t,z["pa_deg"],"min",0,{},{}),
                                                  .01,"A2",8)
                rows.append(dict(mode=mode,segment=segment,reused=False,
                                 **ref.d21.pack(best,trials,reason,.01,perf_counter()-tick)))
                par=best[0]
                model=ref.fields(par,t,z["pa_deg"],"M1")[0]
                ref.d21.save_case(case,par,p,valid,yy,model,segment*8+np.arange(1,len(par)+1),
                                  ix,data,sampler,z,target,references)
                summary.append(pd.read_csv(case/"frame.csv").assign(mode=mode,segment=segment))
                for pp,rr in trials:
                    log.write(json.dumps(dict(mode=mode,segment=segment,params=pp.tolist(),**rr))+"\n")
            print(day,mode,"Gaussian verified",flush=True)
    pd.DataFrame(archive).to_csv(dest/"reused_artifacts.csv",index=False)
    pd.DataFrame(rows).to_csv(dest/"selected.csv",index=False)
    pd.concat(summary,ignore_index=True).to_csv(dest/"frame_summary.csv",index=False)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def summarize(root,day):
    z,_,saved,_=ref.read(D22,day)
    data=ref.d19.d18.Inputs(day)
    loc=root/day
    pa=z["pa_deg"][:,None]
    rad=z["radius_rsun"][None,:]
    outer_pa=(pa>=87)&(pa<=135)
    regions=dict(outer=outer_pa&(rad>=7)&(rad<12),trailing=outer_pa&(rad>=4)&(rad<7),
                 lower=np.broadcast_to((pa>=25)&(pa<=55),(pa.size,rad.size)),
                 weak=np.broadcast_to((pa>=200)&(pa<=220),(pa.size,rad.size)),
                 pa110=np.broadcast_to((pa>=105)&(pa<=115),(pa.size,rad.size)))
    rp,rb,grid=inverse_raster(z["radius_px"],data.geometry.sx,data.geometry.sy)
    footprints=np.repeat(np.repeat(data.states==1,4,axis=1),4,axis=2)
    rows=[]
    for mode in MODES:
        keys=["evidence","publication_valid","pa_time_sum"]
        if mode in MODES[3:]:
            keys+=["positive","negative"]
        if mode!="F3":
            keys+=["velocity"]
        if mode=="F4":
            keys+=["winner"]
        a=read(root,day,mode,keys)
        prev=None
        for i,pair in enumerate(z["pair_index"]):
            v=a["publication_valid"][i]
            q=np.where(v,a["evidence"][i],0.)
            xy=np.where(grid&data.valid[i]&v[rp,rb],q[rp,rb],0.)
            p=np.nan_to_num(a["pa_time_sum"][i])
            angular=np.nan
            if prev is not None and saved.segment.iloc[i]==saved.segment.iloc[i-1]:
                den=np.linalg.norm(prev)*np.linalg.norm(p)
                if den:
                    angular=np.dot(prev,p)/den
            prev=p if v.any() else None
            radial=q.sum(0,dtype=float)
            mass=radial.sum()
            center=np.average(rad,weights=radial.reshape(1,-1)) if mass else np.nan
            width=np.sqrt(np.average((rad-center)**2,weights=radial.reshape(1,-1))) if mass else np.nan
            vm=(v & (q>0) & np.isfinite(a["velocity"][i])) if "velocity" in a else np.zeros(v.shape,bool)
            speed=a["velocity"][i][vm] if vm.any() else np.empty(0)
            row=dict(mode=mode,pair=pair,target=saved.subset.iloc[i]=="EVALUATION",available=bool(v.any()),
                     p04_detected=np.count_nonzero(data.states[i]==1),mass=mass,inside=xy[footprints[i]].sum(),
                     outside=xy[~footprints[i]].sum(),pa_cosine=angular,center_rsun=center,width_rsun=width,
                     speed_cells=len(speed),speed_p10=np.percentile(speed,10) if len(speed) else np.nan,
                     speed_p50=np.percentile(speed,50) if len(speed) else np.nan,
                     speed_p90=np.percentile(speed,90) if len(speed) else np.nan,
                     **{key:q[mask].sum() for key,mask in regions.items()})
            if mode in MODES[3:]:
                for pol in ("positive","negative"):
                    polmap=np.where(v,a[pol][i],0.)
                    row[pol]=polmap.sum(dtype=float)
                    for name,mask in regions.items():
                        row[f"{name}_{pol}"]=polmap[mask].sum(dtype=float)
                if mode=="F4":
                    for code in (1,2,3):
                        row[f"winner_{code}_cells"]=np.count_nonzero(v & (a["winner"][i]==code))
            rows.append(row)
    pd.DataFrame(rows).to_csv(loc/"evidence_diagnostics.csv",index=False)


def maps(root,day):
    tick=perf_counter()
    z,_,saved,source=ref.read(D22,day)
    loc=root/day
    dest=loc/"figures"
    dest.mkdir()
    pairs=z["pair_index"]
    frames=np.flatnonzero(np.isin(pairs,d23.FOCUS[day]))
    r=z["radius_rsun"]
    extent=(r[0],r[-1],0,360)
    data={m:read(root,day,m,("evidence","publication_valid","pa_time_sum","pa_time_max")) for m in MODES}
    fields={m:np.where(data[m]["publication_valid"][frames],data[m]["evidence"][frames],np.nan) for m in MODES}
    upper=max(np.nanmax(a) for a in fields.values())
    for is_log in (False,True):
        g,axs=plt.subplots(len(frames),6,figsize=(19,2.1*len(frames)),layout="constrained")
        for row,i in enumerate(frames):
            for col,mode in enumerate(MODES):
                style.heat(axs[row,col],fields[mode][row],f"Pair {pairs[i]:03d} | {mode}",
                           extent,(0,upper),is_log)
        g.suptitle(f"{day} | positive, negative, absolute, projected sum, projected max, channel sum | "+
                   ("log1p display" if is_log else "shared absolute evidence"))
        g.savefig(dest/f"evidence_{'log' if is_log else 'linear'}.png",dpi=100)
        plt.close(g)
    tt=mdates.date2num(pd.to_datetime(z["timestamp_ns"],utc=True).to_pydatetime())
    cuts=np.r_[0,np.flatnonzero(np.diff(tt)*1440>75)+1,len(tt)]
    def pa_render(ax,x,upper):
        for sta,end in zip(cuts[:-1],cuts[1:]):
            ax.pcolormesh(tt[sta:end],z["pa_deg"],x[sta:end].T,shading="nearest",
                          cmap="magma",vmin=0,vmax=upper)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.tick_params(axis="x",labelrotation=18)
        ax.set_ylabel("PA (deg)")
    for name in ("sum","max","gaussian"):
        g,axs=plt.subplots(2,3,figsize=(16,9),layout="constrained")
        key=f"pa_time_{'sum' if name=='gaussian' else name}"
        upper=max(np.nanmax(data[m][key]) for m in MODES)
        for mode,ax in zip(MODES,axs.flat):
            pa_render(ax,data[mode][key],upper)
            ax.set_title(mode)
            if name=="gaussian":
                for path in cases(root,day,mode).glob("*/ownership.npz"):
                    with np.load(path) as f:
                        i=f["frame"]
                        par=f["parameters"]
                    seg=saved.segment.iloc[i[0]]
                    hours=(z["timestamp_ns"][i]-z["timestamp_ns"][i[0]])/3.6e12
                    model=ref.fields(par,hours,z["pa_deg"],"M1")[0]
                    for j,row in enumerate(model):
                        peak=np.argmax(row,axis=-1)
                        ax.plot(tt[i],peak,lw=1)
                        ax.text(tt[i[len(i)//2]],peak[len(i)//2],str(seg*8+j+1),fontsize=6,color="white")
        g.suptitle(f"{day} | {name} | shared scale")
        g.savefig(dest/f"pa_time_{name}.png",dpi=111)
        plt.close(g)
    gap=read(root,day,"F5",("gap_F3_F5","publication_valid"))
    sg=np.where(gap["publication_valid"][frames],gap["gap_F3_F5"][frames],np.nan)
    g,axs=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for j,ax in enumerate(axs.flat):
        if j<len(frames):
            style.heat(ax,sg[j],f"Pair {pairs[frames[j]]:03d}",extent,(0,np.nanmax(sg) or 1.))
        else:
            ax.axis("off")
    g.suptitle("F3 − F5 on common support | shared absolute evidence")
    g.savefig(dest/"velocity_gap.png",dpi=111)
    plt.close(g)
    response=pd.read_csv(loc/"velocity_response.csv")
    pair,pa={"20101212":(36,110),"20240503":(121,110),"20240510":(134,60)}[day]
    sub=response.query("pair==@pair and pa==@pa")
    g,axs=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for ax,(rr,q) in zip(axs,sub.groupby("radius_rsun")):
        for key,label in (("dp","Signed positive"),("dn","Signed negative"),("same","Clipped same-channel sum")):
            curve=q[key]
            ax.plot(q.speed,curve,label=label)
            if curve.notna().any():
                ax.axvline(q.loc[curve.idxmax(),"speed"],lw=.8,ls=":")
        ax.set_title(f"{rr:.2f} R_sun"); ax.set_xlabel("km/s"); ax.legend(fontsize=7)
    g.suptitle(f"{day} | Pair {pair} PA {pa}°")
    g.savefig(dest/"velocity_response.png",dpi=122)
    plt.close(g)
    h=pd.read_csv(loc/"velocity_difference.csv")
    g,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.bar(h.delta_kms,h.cells,width=18)
    ax.set_xlabel("Absolute difference of positive and negative selected velocities (km/s)")
    ax.set_ylabel("Valid target-day cells with both scores positive")
    ax.set_yscale("symlog",linthresh=1)
    g.savefig(dest/"velocity_difference.png",dpi=120)
    plt.close(g)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def animate(root,day):
    tick=perf_counter()
    loc=root/day
    z,_,saved,_=ref.read(D22,day)
    data=ref.d19.d18.Inputs(day)
    target=ref.d21.target_indices(saved.subset)
    details=pd.read_csv(loc/"gaussian"/"selected.csv")
    evidence,owners,labels={},{},{}
    for mode in MODES:
        a=read(root,day,mode,("evidence","publication_valid"))
        evidence[mode]=np.where(a["publication_valid"],a["evidence"],np.nan)
        owners[mode]=np.zeros(data.states.shape,np.int32)
        labels[mode]=details[details["mode"]==mode].set_index("segment")
        for path in cases(root,day,mode).glob("*/ownership.npz"):
            with np.load(path) as f:
                owners[mode][f["frame"]]=f["patch_owners"]
    scale=max(float(np.nanmax(e[target])) for e in evidence.values()) or 1.
    sets={"main":("F0","F3","F4","F5"),"controls":("F1","F2")}
    for group,modes in sets.items():
        for topic in ("evidence","ownership"):
            dest=loc/"animations"/f"{group}_{topic}"
            frames=dest/"frames"
            frames.mkdir(parents=True)
            paths=[]
            for i in target:
                rd=ref.fig.rd_image(data,i)
                det=data.states[i]==1
                panels=[ref.fig.panel(Image.fromarray(rd),"Canonical RD"),
                        ref.fig.panel(ref.fig.patch_overlay(rd,det),"Detected P04")]
                for mode in modes:
                    if topic=="evidence":
                        e=evidence[mode][i]
                        panels.append(ref.fig.panel(ref.fig.polar_frame(e,np.isfinite(e),scale),
                                                    f"{mode} | evidence 0–{scale:.3g}"))
                    else:
                        seg=saved.segment.iloc[i]
                        label=f"{mode} | QC/unavailable"
                        if seg>=0:
                            item=labels[mode].loc[seg]
                            label=f"{mode} | K {item.selected_k} | active {item.active}"
                        panels.append(ref.d19.d18.view_patch(rd,det,owners[mode][i],3,label))
                path=frames/f"Pair{z['pair_index'][i]:03d}.png"
                title=data.header(i)+" | "+("causal RET evidence" if topic=="evidence" else "retrospective M1 / O2")
                ref.fig.canvas(panels,title,3 if group=="main" else 2).save(path,compress_level=2)
                paths.append(path)
            ref.frames_export(dest,paths,target,data,z,saved)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def synthetic(root):
    from experiments.ret_tracking.d24_fusion_synthetic import run
    dest=root/"synthetic"
    run(dest)
    x=pd.read_csv(dest/"precision_recall.csv")
    g,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax in axs:
        for mode,y in x.groupby("mode"):
            ax.step(np.r_[0,y.recall],np.r_[1,y.precision],where="pre",label=mode)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend()
    axs[0].set_title("All valid synthetic cells")
    axs[1].set_ylim(.85,1.005)
    axs[1].set_title("High-precision regime")
    g.savefig(dest/"precision_recall.png",dpi=145)
    plt.close(g)


def verify(root):
    rows=[]
    eq=[]
    for day,count in zip(base.raw.DAYS,(33,43,43)):
        loc=root/day
        z,_,saved,a=ref.read(D22,day)
        target=ref.d21.target_indices(saved.subset)
        assert len(target)==count
        fused=[]
        diag=pd.read_csv(loc/"parity_and_runtime.csv")
        assert len(diag)==len(z["pair_index"]) and diag.support_identical.all()
        assert not diag[["domain_mismatch","joint_projection_mismatch","P_projection_mismatch",
                         "N_projection_mismatch","inequality_excess"]].to_numpy().any()
        for mode in MODES:
            keys=["evidence","publication_valid","utc_ns","pa_time_sum","valid"]
            if mode in MODES[3:]:
                keys+=["positive","negative"]
            x=read(root,day,mode,keys)
            np.testing.assert_array_equal(x["utc_ns"],z["timestamp_ns"])
            v,e=x["publication_valid"],x["evidence"]
            assert not v[~a["accepted"]].any()
            np.testing.assert_array_equal(v,x["valid"]&a["accepted"][:,None,None])
            np.testing.assert_array_equal(x["pa_time_sum"],base.raw.project(e,v,2)[0])
            if mode in MODES[3:]:
                np.testing.assert_allclose(x["positive"]+x["negative"],e,rtol=0,atol=2e-6,equal_nan=True)
            fused.append(x)
        excess=verify_bounds(fused[0],fused[1],*fused[3:])
        eq.append(dict(date=day,frames=len(diag),target_frames=count,inequality_excess=excess,
                       valid_channel_mismatches=diag.domain_mismatch.sum()))
        for row in pd.read_csv(loc/"gaussian"/"reused_artifacts.csv").itertuples():
            assert base.raw.sha(Path(row.path))==row.sha256
        for name in ("main_evidence","main_ownership","controls_evidence","controls_ownership"):
            d=loc/"animations"/name
            info=json.loads((d/"export.json").read_text())
            manifest=pd.read_csv(d/"target_manifest.csv")
            np.testing.assert_array_equal(manifest.pair,z["pair_index"][target])
            np.testing.assert_array_equal(pd.to_datetime(manifest.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          z["timestamp_ns"][target])
            with Image.open(d/"tracking.gif") as im,ZipFile(d/"tracking.zip") as zipf:
                assert im.n_frames==count and zipf.namelist()==manifest.filename.tolist()
                assert zipf.testzip() is None
                assert all(zipf.read(n)==(d/"frames"/n).read_bytes() for n in zipf.namelist())
            rows.append(dict(date=day,topic=name,qc_excluded=int((~a["accepted"][target]).sum()),**info))
    pd.DataFrame(rows).to_csv(root/"verified_exports.csv",index=False)
    pd.DataFrame(eq).to_csv(root/"verified_inequalities.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{base.raw.sha(f)}  {f.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("review","synthetic","verify"))
    p.add_argument("--date",choices=base.raw.DAYS,default=base.raw.DAYS[0])
    p.add_argument("--run-id",default="v01")
    args=p.parse_args()
    root=OUT/args.run_id
    if args.stage=="review":
        summarize(root,args.date)
        track(root,args.date)
        maps(root,args.date)
        animate(root,args.date)
    elif args.stage=="synthetic":
        synthetic(root)
    else:
        verify(root)


if __name__=="__main__":
    main()
