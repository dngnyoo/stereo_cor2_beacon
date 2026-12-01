"""Diagnostics and target-day rendering for causal and revised D25 outputs."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking import d23_static_review as style
from experiments.ret_tracking.d25_causal_gaussian import prediction
from experiments.ret_tracking.run_d25_causal_gaussian import OUT,D24,D22,DAYS,d24,load,ref


def records(path):
    with path.open() as f:
        return [json.loads(x) for x in f]


def retrospect(day,data):
    owners=np.zeros(data.states.shape,np.int32)
    rows=[None]*len(data.times)
    archive=[]
    g0=pd.read_csv(d24.D23/day/"gaussian"/"selected.csv")
    for p in sorted(d24.cases(D24,day,"F0").glob("*/ownership.npz")):
        seg=int(p.parent.name.split("_")[-1])
        info=g0[(g0["mode"]=="S0-P")&(g0.segment==seg)].iloc[0]
        with np.load(p) as a:
            ix=a["frame"]
            np.testing.assert_array_equal(a["utc_ns"],data.times[ix])
            np.testing.assert_allclose(a["residual"]+a["reconstruction"],data.projection[ix],rtol=1e-7,atol=1e-10)
            owners[ix]=a["patch_owners"]
        frame=pd.read_csv(p.parent/"frame.csv").set_index("frame")
        for i in ix:
            rows[i]=dict(k=int(info.selected_k),active=int(info.active),segment=seg,
                         residual=float(frame.loc[i,"residual_mass"]))
        archive.append(dict(path=str(p),sha256=d24.base.raw.sha(p),frames=len(ix)))
    return owners,rows,archive


def iou(a,b):
    aa,bb=a>0,b>0
    u=np.count_nonzero(aa|bb)
    return float(np.count_nonzero(aa&bb)/u) if u else np.nan


def reference_summary(x,original):
    groups=dict(outer=np.isin(original,(7,8)),trailing=original==9,lower=original==10)
    stats={}
    for label,region in groups.items():
        ids,cnt=np.unique(x[region],return_counts=True)
        stats[label]={str(i):int(c) for i,c in zip(ids,cnt)}
    isolated=np.asarray(ref.d21.d20.ISOLATED)
    stats["isolated"]=int(np.count_nonzero(x.ravel()[isolated]))
    scores={i:v for i,v in stats["outer"].items() if i!="0"}
    main=max(scores,key=scores.get) if scores else "0"
    stats["main_id"]=int(main)
    stats["main_outer"]=scores.get(main,0)
    stats["main_trailing"]=stats["trailing"].get(main,0) if main!="0" else 0
    stats["main_lower"]=stats["lower"].get(main,0) if main!="0" else 0
    return stats


def evaluate(loc,day,data,g0,g0_rows,archive,hist,masks,revised):
    rd=ref.d19.d18.Inputs(day)
    z,_,_saved,_=ref.read(D22,day)
    reference=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    pd.DataFrame(archive).to_csv(loc/"G0_archive.csv",index=False)
    np.savez_compressed(loc/"G0_reference.npz",owners=g0,pair=data.pairs,utc=data.times)
    rows=[]
    dilution=[]
    changes=[]
    parameters=[]
    for mode in ("G1","G2"):
        for r in hist[mode]:
            if not r["available"]:
                continue
            i=r["frame"]
            for j,(track,p) in enumerate(zip(r["ids"],r["parameters"])):
                parameters.append(dict(mode=mode,pair=r["pair"],frame=i,utc=r["utc"],segment=r["segment"],
                    slot=j,id=track,pa_center=p[0],pa_width=p[1],amplitude=p[2],time_center=p[3],time_width=p[4],
                    birth=track in r["new_ids"],active=p[2]>0))
            changes.extend(dict(mode=mode,pair=r["pair"],utc=r["utc"],**row) for row in r["delta"])
            for trial in r["trials"][1:]:
                dilution.append(dict(mode=mode,pair=r["pair"],frame=i,segment=r["segment"],
                    accepted_K=r["k"],h0_K=r["trials"][0]["k"],**{k:v for k,v in trial.items()
                        if k not in ("optimizer","parameters","method")}))
    def write(name,items):
        pd.DataFrame(items).to_csv(loc/name,index=False)
    write("parameters.csv",parameters)
    write("parameter_changes.csv",changes)
    write("prefix_dilution.csv",dilution)
    for i,pair in enumerate(data.pairs):
        cold,warm=(hist[k][i] for k in ("G1","G2"))
        pp=dict(pair=pair,frame=i,target=bool(data.target[i]),utc=data.times[i],
                causal_available=warm["available"],retrospective_available=g0_rows[i] is not None,
                G0_segment=g0_rows[i]["segment"] if g0_rows[i] is not None else -1, G2_segment=warm["segment"],
                detected=int((data.states[i]==1).sum()),G2_vs_G0_iou=iou(masks["G2"][i],g0[i]),
                G1_vs_G2_iou=iou(masks["G1"][i],masks["G2"][i]),G2_vs_revised_iou=iou(masks["G2"][i],revised[i]))
        both=(masks["G2"][i]>0)&(revised[i]>0)
        pp["G2_revised_both_assigned"]=int(both.sum())
        pp["G2_revised_ID_changed"]=int(np.count_nonzero(both&(masks["G2"][i]!=revised[i])))
        for mode,owner,r in (("G0",g0[i],g0_rows[i]),("G1",masks["G1"][i],cold),
                             ("G2",masks["G2"][i],warm),("G2_revised",revised[i],None)):
            pp[f"{mode}_assigned"]=int((owner>0).sum())
            pp[f"{mode}_unassigned"]=pp["detected"]-pp[f"{mode}_assigned"]
            if r is not None and "k" in r:
                for field in ("k","active","residual"):
                    pp[f"{mode}_{field}"]=r[field]
                if mode!="G0":
                    pp[f"{mode}_r"]=r["r"]
                    pp[f"{mode}_j"]=r["j"]
                    pp[f"{mode}_new_ids"]=json.dumps(r["new_ids"])
                    projection=prediction(np.asarray(r["parameters"]).reshape(-1,5),np.array([r["hours"][-1]]),data.pa).sum(0)[0]
                    weak=(data.pa>=200)&(data.pa<=220)
                    pp[f"{mode}_weak_fit"]=projection[weak].sum()
            if reference is not None and 33<=pair<=49:
                for key,val in reference_summary(owner,reference[i]).items():
                    pp[f"{mode}_{key}"]=json.dumps(val) if isinstance(val,dict) else val
        pp["weak_observed"]=np.nansum(data.projection[i,(data.pa>=200)&(data.pa<=220)])
        rows.append(pp)
    write("comparison.csv",rows)


def panel(ax,values,h,title,upper,current,signed=False,positive=False):
    if positive:
        values=np.maximum(values,0.)
    xedges=np.r_[h[0]-(h[1]-h[0])/2,(h[:-1]+h[1:])/2,h[-1]+(h[-1]-h[-2])/2] if len(h)>1 else np.array([-.25,.25])
    pa=np.arange(values.shape[1]+1)*360./values.shape[1]
    ax.pcolormesh(xedges,pa,values.T,shading="flat",vmin=-upper if signed else 0,vmax=upper,
                  cmap="RdBu_r" if signed else "magma")
    ax.axvline(current,color="white",lw=.7,ls="--")
    ax.set_xlabel("Hours since available segment start"); ax.set_ylabel("PA (deg)")
    ax.set_title(title,fontsize=9)


def prefix_frame(path,r,data,title):
    g,axs=plt.subplots(2,3,figsize=(12.,6.15),layout="constrained")
    if not r["available"]:
        for ax in axs.flat:
            ax.axis("off")
        axs[0,1].text(.5,.5,"QC excluded or unavailable\nNo Gaussian fitting update",ha="center")
    else:
        h=np.asarray(r["hours"])
        y=data.projection[r["indices"]]
        p=np.asarray(r["parameters"]).reshape(-1,5)
        maps=prediction(p,h,data.pa)
        model=maps.sum(0)
        valid=np.isfinite(y)
        residual=np.where(valid,y-model,np.nan)
        upper=max(float(np.nanmax(y)),float(model.max()),1e-9)
        panel(axs[0,0],y,h,"Observed prefix",upper,h[-1])
        panel(axs[0,1],np.where(valid,model,np.nan),h,"Combined reconstruction",upper,h[-1])
        panel(axs[0,2],residual,h,"Signed residual",upper,h[-1],signed=True)
        panel(axs[1,0],residual,h,"Positive residual",upper,h[-1],positive=True)
        panel(axs[1,1],y,h,"Gaussian centers on observed prefix",upper,h[-1])
        for q,tid in zip(p,r["ids"]):
            if q[2]>0:
                color=ref.fig.rgb(np.asarray([tid]),3)[0]/255.
                axs[1,1].axhline(q[0],color=color,lw=1.1)
                axs[1,1].text(h[-1],q[0],str(tid),color=color,fontsize=8)
        for m,tid,q in zip(maps,r["ids"],p):
            if q[2]>0:
                color=ref.fig.rgb(np.asarray([tid]),3)[0]/255.
                axs[1,2].plot(data.pa,m[-1],color=color,label=f"ID {tid}")
        axs[1,2].set(xlim=(0,360),ylim=(0,upper),title="Current component profiles",xlabel="PA (deg)")
        if r["active"]:
            axs[1,2].legend(fontsize=6)
        title+=f" | K {r['k']} active {r['active']} | born {r['new_ids']} | scale 0–{upper:.3g}"
    g.suptitle(title,fontsize=10)
    g.savefig(path,dpi=95)
    plt.close(g)


def plots(loc,day,data,hist):
    dest=loc/"figures"
    dest.mkdir()
    g,ax=plt.subplots(2,1,figsize=(13,7),layout="constrained",sharex=True)
    for mode,c in zip(("G1","G2"),("tab:orange","tab:blue")):
        rows=[r for r in hist[mode] if r["available"]]
        tt=pd.to_datetime([r["utc"] for r in rows],utc=True)
        ax[0].step(tt,[r["k"] for r in rows],where="post",label=mode,c=c)
        ax[0].plot(tt,[r["active"] for r in rows],ls=":",c=c)
        ax[1].scatter(tt,[r["update_seconds"] for r in rows],label=mode,c=c,s=11)
        for stamp,r in zip(tt,rows):
            if r["new_ids"]:
                ax[0].scatter([stamp],[r["k"]],marker="^",c=c,s=20)
            if r["stop"]=="budget_limit":
                ax[0].scatter([stamp],[r["k"]],marker="x",c=c,s=20)
            if r["reset"] and mode=="G2":
                ax[0].axvline(stamp,color="gray",lw=.7,alpha=.6)
    for a in ax:
        a.grid(alpha=.25)
        a.legend()
    ax[0].set_ylabel("Requested K (line), active (dots)")
    ax[1].set_ylabel("Causal update (s)")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
    g.suptitle(day+" | triangle: birth | x: budget | gray: causal reset")
    g.savefig(dest/"count_and_runtime.png",dpi=118)
    plt.close(g)
    pars=pd.read_csv(loc/"parameters.csv").query("mode=='G2' and id>0")
    g,axs=plt.subplots(5,1,figsize=(14,12),sharex=True,layout="constrained")
    for tid,q in pars.groupby("id"):
        c=ref.fig.rgb(np.asarray([tid]),3)[0]/255.
        for ax,k in zip(axs,("amplitude","pa_center","pa_width","time_center","time_width")):
            tt=pd.to_datetime(q.utc,utc=True)
            ax.plot(tt,q[k],color=c,label=str(tid),lw=1)
            ax.scatter(tt[q.birth],q[k][q.birth],marker="^",s=22,color=c)
            ax.scatter(tt[~q.active],q[k][~q.active],marker="x",s=16,color=c)
            ax.set_ylabel(k)
    axs[0].legend(ncol=9,fontsize=7)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
    g.suptitle(day+" | G2 lineage parameters | triangle: birth | x: inactive")
    g.savefig(dest/"parameters.png",dpi=115)
    plt.close(g)
    wanted=(34,36,44,49) if day=="20101212" else (103,121,124) if day=="20240503" else (112,132,134)
    for r in hist["G2"]:
        if not r["available"] or r["pair"] not in wanted:
            continue
        h=np.asarray(r["hours"])
        y=data.projection[r["indices"]]
        trials=r["trials"]
        compared=trials[1] if len(trials)>1 else trials[0]
        h0=trials[0]
        old=h0.get("previous",[])
        cases=[("Previous parameters",old),("H0 update",h0["parameters"]),
               (f"H1 K={compared['k']} J={compared['total']:.4f}",compared["parameters"]),
               (f"Selected K={r['k']} J={r['j']:.4f}",r["parameters"])]
        g,axs=plt.subplots(1,5,figsize=(16,4.25),layout="constrained")
        upper=max(float(np.nanmax(y)),1e-8)
        panel(axs[0],y,h,"Observed prefix",upper,h[-1])
        for ax,(name,p) in zip(axs[1:],cases):
            m=prediction(np.asarray(p).reshape(-1,5),h,data.pa).sum(0)
            panel(ax,np.where(np.isfinite(y),m,np.nan),h,name,upper,h[-1])
        g.suptitle(f"Pair {r['pair']:03d} | H0 J={h0['total']:.4f} | H1 gain vs H0 "
                   f"{h0['total']-compared['total']:+.4f} | α=.01 | IDs born {r['new_ids']}")
        g.savefig(dest/f"Pair{r['pair']:03d}_hypotheses.png",dpi=104)
        plt.close(g)


def objective_plot(loc,day,rows):
    valid=[r for r in rows if r["available"] and r["target"] and len(r["trials"])>1]
    born=[r for r in valid if r["new_ids"]]
    refused=[r for r in valid if not r["new_ids"] and r["k"]>0]
    points=sorted({r["frame"]:r for r in born[:2]+refused[-2:]}.values(),key=lambda r:r["frame"])
    if day=="20101212":
        points=[r for r in valid if r["pair"] in (33,34,36,49)]
    g,axes=plt.subplots(1,len(points),figsize=(3.4*len(points),4),squeeze=False,layout="constrained")
    for r,ax in zip(points,axes[0]):
        trials=pd.DataFrame(r["trials"])
        ax.bar(trials.k,trials.r,label="Normalized SSE",color="#6084a9")
        ax.bar(trials.k,trials.count_penalty,bottom=trials.r,label="Count cost",color="#dd9b48")
        selected=trials[trials.chosen].iloc[0]
        ax.scatter([selected.k],[selected.total],c="#a6243b",marker="*",zorder=5,s=95)
        ax.set(xlabel="Requested K",title=f"Pair {r['pair']:03d} | born {r['new_ids']}")
        ax.legend(fontsize=6)
    axes[0,0].set_ylabel("Current-prefix objective")
    g.suptitle("G2 update / additions | star marks accepted model")
    g.savefig(loc/"figures"/"birth_objectives.png",dpi=120)
    plt.close(g)


def candidate_energy(loc,data,hist):
    """Supplement the model energy with positive residual evidence under its new slot."""
    rows=[]
    for mode,records in hist.items():
        for r in records:
            if not r["available"] or len(r["trials"])<2:
                continue
            y=data.projection[r["indices"]]
            h=np.asarray(r["hours"])
            h0=np.asarray(r["trials"][0]["parameters"]).reshape(-1,5)
            positive=np.where(np.isfinite(y),np.maximum(y-prediction(h0,h,data.pa).sum(0),0.),0.)
            for trial in r["trials"][1:]:
                proposed=np.asarray(trial["parameters"])[-1:]
                joint=np.minimum(positive,prediction(proposed,h,data.pa)[0])
                rows.append(dict(mode=mode,pair=r["pair"],k=trial["k"],selected=trial["chosen"],
                            residual_evidence_energy=float((joint**2).sum()),
                            current_residual_evidence_energy=float((joint[-1]**2).sum()),
                            newest_slot_pa=float(proposed[0,0])))
    pd.DataFrame(rows).to_csv(loc/"candidate_residual_energy.csv",index=False)
    g,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for mode,records in hist.items():
        active=[r for r in records if r["available"]]
        for subplot,k,label in zip(ax,("prefix","k"),("Measured prefix length","Selected K")):
            subplot.scatter([r[k] for r in active],[r["update_seconds"] for r in active],
                            s=11,alpha=.65,label=mode)
            subplot.set(xlabel=label,ylabel="Update latency (s)")
            subplot.legend()
    g.savefig(loc/"figures"/"latency_scaling.png",dpi=120)
    plt.close(g)


def render(loc,day,data,g0,g0_rows,hist,masks,revised):
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(D22,day)
    target=ref.d21.target_indices(saved.subset)
    np.testing.assert_array_equal(target,np.flatnonzero(data.target))
    for group in ("tracking","revision","causal_prefix"):
        dest=loc/"animations"/group
        directory=dest/"frames"
        directory.mkdir(parents=True)
        paths=[]
        for i in target:
            p=directory/f"Pair{data.pairs[i]:03d}.png"
            title=rd.header(i)
            if group=="causal_prefix":
                prefix_frame(p,hist["G2"][i],data,title+" | G2 causal")
            else:
                image=ref.fig.rd_image(rd,i)
                detection=data.states[i]==1
                cards=[ref.fig.panel(Image.fromarray(image),"Canonical RD"),
                       ref.fig.panel(ref.fig.patch_overlay(image,detection),"Detected P04")]
                specs=(("G0 retrospective",g0[i],g0_rows[i],8),
                       ("G1 snapshot-local",masks["G1"][i],hist["G1"][i],100+i),
                       ("G2 immutable online",masks["G2"][i],hist["G2"][i],3)) if group=="tracking" else (
                       ("G2 immutable online",masks["G2"][i],hist["G2"][i],3),
                       ("G2 revised at segment end",revised[i],None,3))
                for label,own,r,scope in specs:
                    if r is not None and "k" in r:
                        label+=f" | K {r['k']} active {r['active']}"
                    cards.append(ref.d19.d18.view_patch(image,detection,own,scope,label))
                ref.fig.canvas(cards,title,3 if group=="tracking" else 2).save(p,compress_level=2)
            paths.append(p)
        ref.frames_export(dest,paths,target,rd,z,saved)
        meta=json.loads((dest/"export.json").read_text())
        meta["background"]=dict(tracking="RD; G0 retrospective, G1/G2 causal",
            revision="RD; immutable online versus segment-final",causal_prefix="prefix-only scales and axes")[group]
        (dest/"export.json").write_text(json.dumps(meta,indent=2)+"\n")


def review(root,day):
    tick=perf_counter()
    loc=root/day
    data=load(day)
    g0,r0,archive=retrospect(day,data)
    hist={m:records(loc/m/"history.jsonl") for m in ("G1","G2")}
    masks={}
    for m in hist:
        with np.load(loc/m/"online.npz") as f:
            masks[m]=f["owners"]
            np.testing.assert_array_equal(f["utc"],data.times)
    with np.load(loc/"G2"/"final_revised.npz") as f:
        revised=f["owners"]
    evaluate(loc,day,data,g0,r0,archive,hist,masks,revised)
    plots(loc,day,data,hist)
    objective_plot(loc,day,hist["G2"])
    candidate_energy(loc,data,hist)
    render(loc,day,data,g0,r0,hist,masks,revised)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def plot_synthetic(root):
    loc=root/"synthetic"
    selected=["gradual_M1","internal_peaks","PA_center_drift","sequential_same_PA",
              "strong_then_weak","weak_during_strong","adjacent_independent","transient_and_background"]
    g,axs=plt.subplots(len(selected),4,figsize=(15,17.5),layout="constrained")
    for name,row in zip(selected,axs):
        sub=loc/name
        with np.load(sub/"input.npz") as f:
            obs,truth=f["y"],f["truth"]
        style.heat(row[0],obs.T,f"{name} | Observed")
        style.heat(row[1],truth.any(0).T,"Reference footprints",cmap="gray")
        with np.load(sub/"G2.npz") as f:
            for ax,k in zip(row[2:],("online","final_revised")):
                own=f[k][:,0].T
                rgb=ref.fig.rgb(own,3)
                rgb[own==0]=0
                ax.imshow(rgb,origin="lower",aspect="auto")
                ax.set_title(k,fontsize=9)
        for ax in row:
            ax.set_xlabel("Frame"); ax.set_ylabel("PA bin")
    g.suptitle("Synthetic causal and segment-final ownership | color encodes G2 ID")
    g.savefig(loc/"identity_failures.png",dpi=102)
    plt.close(g)


def verify(root):
    exports=[]
    for day,wanted in zip(DAYS,(33,43,43)):
        loc=root/day
        z,_,saved,source=ref.read(D22,day)
        subset=ref.d21.target_indices(saved.subset)
        assert len(subset)==wanted
        proof=pd.read_csv(loc/"causality.csv")
        assert len(proof)==10 and proof.scientific_state_identical.all()
        for a in pd.read_csv(loc/"G0_archive.csv").itertuples():
            assert d24.base.raw.sha(Path(a.path))==a.sha256
        data=load(day)
        for mode in ("G1","G2"):
            with np.load(loc/mode/"online.npz") as f:
                np.testing.assert_array_equal(f["utc"],data.times)
                np.testing.assert_array_equal(f["pair"],data.pairs)
                assert (f["owners"][~data.accepted]==0).all()
                assert not np.any((f["owners"]>0)&(data.states!=1))
                assert len(f["digests"])==len(data.pairs)
        for name in ("tracking","revision","causal_prefix"):
            d=loc/"animations"/name
            info=json.loads((d/"export.json").read_text())
            manifest=pd.read_csv(d/"target_manifest.csv")
            np.testing.assert_array_equal(manifest.pair,z["pair_index"][subset])
            np.testing.assert_array_equal(pd.to_datetime(manifest.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          z["timestamp_ns"][subset])
            with Image.open(d/"tracking.gif") as im,ZipFile(d/"tracking.zip") as f:
                assert im.n_frames==wanted and f.namelist()==manifest.filename.tolist() and f.testzip() is None
                assert all(f.read(x)==(d/"frames"/x).read_bytes() for x in f.namelist())
            exports.append(dict(date=day,topic=name,qc_excluded=int((~source["accepted"][subset]).sum()),**info))
    pd.DataFrame(exports).to_csv(root/"verified_exports.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{d24.base.raw.sha(f)}  {f.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("review","verify","synthetic","synthetic_plot"))
    p.add_argument("--run-id",default="v01")
    p.add_argument("--date",choices=DAYS,default=DAYS[0])
    a=p.parse_args()
    root=OUT/a.run_id
    if a.stage=="review":
        review(root,a.date)
    elif a.stage=="verify":
        verify(root)
    else:
        if a.stage=="synthetic":
            from experiments.ret_tracking.d25_causal_synthetic import run
            run(root/"synthetic")
        plot_synthetic(root)


if __name__=="__main__":
    main()
