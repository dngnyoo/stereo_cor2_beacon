"""D26 comparisons, angular diagnostics, and target-only canonical overlays."""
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

from experiments.ret_tracking.d25_causal_review import records, reference_summary, iou
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.run_d26_angular import OUT,D25,DAYS,MODES,prior

ref=prior.ref


def load(root,day):
    d=prior.load(day)
    loc=root/day
    previous=D25/day/"G2"
    with np.load(previous/"online.npz") as f:
        np.testing.assert_array_equal(f["pair"],d.pairs)
        np.testing.assert_array_equal(f["utc"],d.times)
        old=f["owners"]
    hist=records(previous/"history.jsonl")
    history={"G0":[{**r,"births":r.get("new_ids",[])} for r in hist]}
    results={"G0":{"owners":old}}
    for m in MODES:
        history[m]=records(loc/m/"history.jsonl")
        with np.load(loc/m/"online.npz") as f:
            results[m]={k:f[k] for k in ("owners","profiles","ids","reconstruction","residual")}
    return d,history,results


def tables(loc,day,d,history,results):
    rd=ref.d19.d18.Inputs(day)
    z,_,_,_=ref.read(prior.D22,day)
    reference=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    frame,changes,params,trials,stages,births=[],[],[],[],[],[]
    for i,pair in enumerate(d.pairs):
        r=dict(frame=i,pair=int(pair),utc=d.times[i],target=d.target[i],detected=int((d.states[i]==1).sum()),
               weak_observed=np.nansum(d.projection[i,(d.pa>=200)&(d.pa<=220)]))
        for m in ("G0",*MODES):
            h=history[m][i]
            own=results[m]["owners"][i]
            n=int((own>0).sum())
            r.update({f"{m}_assigned":n,f"{m}_unassigned":r["detected"]-n})
            if m!="G0":
                r[f"{m}_vs_G0_iou"]=iou(own,results["G0"]["owners"][i])
            if reference is not None and 33<=pair<=49:
                for k,v in reference_summary(own,reference[i]).items():
                    r[f"{m}_{k}"]=json.dumps(v) if isinstance(v,dict) else v
            if not h["available"]:
                continue
            for k in ("k","active","r","j","residual","segment","stop","update_seconds","calls"):
                r[f"{m}_{k}"]=h[k]
            r[f"{m}_births"]=json.dumps(h["births"])
            if m=="G0":
                continue
            r[f"{m}_weak_fit"]=results[m]["reconstruction"][i,(d.pa>=200)&(d.pa<=220)].sum()
            for j,(tid,p) in enumerate(zip(h["ids"],h["parameters"])):
                params.append(dict(mode=m,frame=i,pair=pair,utc=d.times[i],slot=j,id=tid,
                                   center=p[0],width=p[1],amplitude=p[2],active=p[2]>0,born=tid in h["births"]))
                if tid in h["births"]:
                    births.append(dict(mode=m,pair=pair,utc=d.times[i],id=tid,center=p[0],width=p[1],
                                       amplitude=p[2],energy=h["energy"],mass=h["mass"],maximum=h["maximum"],
                                       selected_J=h["j"],base_J=h["h0_j"],gain=h["selected_gain"]))
            for item in h["changes"]:
                changes.append(dict(mode=m,pair=pair,utc=d.times[i],**item))
            for item in h["trials"]:
                trials.append(dict(mode=m,pair=pair,utc=d.times[i],**{k:v for k,v in item.items()
                                   if not isinstance(v,(dict,list))}))
            st=h["stage"]
            if st:
                stages.append(dict(mode=m,pair=pair,utc=d.times[i],existing_k=h["existing_k"],
                                   **{k:v for k,v in st.items() if not isinstance(v,(list,dict))}))
        frame.append(r)
    stage_summary(loc,stages)
    for filename,rows in (("comparison",frame),("angular_changes",changes),("parameters",params),("trials",trials),
                          ("staged_updates",stages),("births",births)):
        pd.DataFrame(rows).to_csv(loc/f"{filename}.csv",index=False)


def stage_summary(loc,stages):
    f=pd.DataFrame(stages)
    cost=.01*f.existing_k
    for name in ("amplitude","full","previous"):
        f[f"{name}_J"]=f[f"{name}_r"]+cost
    f.to_csv(loc/"staged_objectives.csv",index=False)


def angular_frame(path,d,r,caption):
    g,axs=plt.subplots(2,2,figsize=(10,6.2),layout="constrained")
    if not r["available"]:
        for ax in axs.flat:
            ax.axis("off")
        axs[0,0].text(.15,.5,"QC excluded or unavailable",fontsize=15)
    else:
        i=r["i"]
        y=d.projection[i]
        p=r["parameters"]
        st=r["stage"]
        fit=profiles(p,d.pa)
        model=fit.sum(0)
        ax=axs[0,0]
        ax.plot(d.pa,y,color="black",label="Observed")
        for fields,label in (("previous","Previous sum"),("amplitude","Amplitude-only"),("full","Unrestricted")):
            if st.get(fields) is not None:
                ax.plot(d.pa,profiles(st[fields],d.pa).sum(0),label=label,lw=1)
        ax.legend(fontsize=7)
        ax.set_title("Existing-component hypotheses")
        ax=axs[0,1]
        ax.plot(d.pa,y,color="black",label="Observed")
        ax.plot(d.pa,model,color="tab:blue",label="Accepted reconstruction")
        ax.plot(d.pa,np.maximum(y-model,0.),color="tab:red",label="Positive residual")
        ax.set_title("Current-frame reconstruction")
        ax.legend(fontsize=7)
        ax=axs[1,0]
        for j,(ids,component) in enumerate(zip(r["ids"],fit)):
            if not np.any(component>0):
                continue
            c=ref.fig.rgb(np.asarray([ids]),9)[0]/255.
            label=f"ID {ids}"+(" (birth)" if ids in r["births"] else "")
            if j>=r["existing_k"]:
                label+=" + slot"
            ax.plot(d.pa,component,label=label,color=c)
        if r["active"]:
            ax.legend(ncol=2,fontsize=7)
        ax.set_title("Accepted component profiles")
        for ax in list(axs[0])+[axs[1,0]]:
            ax.set_xlim(0,360)
            ax.set_xlabel("PA (deg)")
            ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,3))
        ax=axs[1,1]
        t=pd.DataFrame(r["trials"])
        ax.bar(t.k,t.r,label="R")
        ax.bar(t.k,t.count_penalty,bottom=t.r,label="α K")
        ax.scatter([r["k"]],[r["j"]],c="darkred",marker="*",s=90,zorder=4,label="Accepted")
        ax.set(xlabel="Requested K",title=f"A2 objective | {r['stop']}")
        ax.legend(fontsize=7)
        caption+=f" | K {r['k']} active {r['active']} | {st.get('chosen','initialize')} | births {r['births']}"
    g.suptitle(caption,fontsize=10)
    g.savefig(path,dpi=94)
    plt.close(g)


def pa_time(dest,d,history,results):
    tt=mdates.date2num(pd.to_datetime(d.times,utc=True).to_pydatetime())
    cuts=np.r_[0,np.flatnonzero(np.diff(tt)*1440>75)+1,len(tt)]
    def format_axis(ax):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
        ax.tick_params(axis="x",labelrotation=18)
        ax.set_ylabel("PA (deg)")
    def heat(ax,x,title,lim,signed=False):
        for a,b in zip(cuts[:-1],cuts[1:]):
            ax.pcolormesh(tt[a:b],d.pa,x[a:b].T,shading="nearest",
                          cmap="RdBu_r" if signed else "magma",vmin=-lim if signed else 0,vmax=lim)
        format_axis(ax)
        ax.set_title(title)
    g,axs=plt.subplots(3,4,figsize=(18,10),layout="constrained")
    lim=float(np.nanmax(d.projection))
    for m,row in zip(MODES,axs):
        r=results[m]
        valid=np.isfinite(d.projection)
        heat(row[0],d.projection,m+" observed",lim)
        heat(row[1],np.where(valid,r["reconstruction"],np.nan),"Published reconstruction",lim)
        heat(row[2],r["residual"],"Signed residual",lim,True)
        ax=row[3]
        maxi=np.argmax(r["profiles"],axis=1)
        tid=np.take_along_axis(r["ids"][:,:,None],maxi[:,None,:],axis=1)[:,0]
        v=np.max(r["profiles"],axis=1)
        rgb=ref.fig.rgb(tid,6 if m=="G2" else 9 if m=="G3" else 0)/255.
        rgba=np.concatenate((rgb,np.where(valid,np.clip(v/lim,0.,1.),0.)[...,None]),axis=2)
        for a,b in zip(cuts[:-1],cuts[1:]):
            ax.pcolormesh(tt[a:b],d.pa,rgba[a:b].transpose(1,0,2),shading="nearest")
        for h in history[m]:
            for new in h.get("births",[]):
                k=h["ids"].index(new)
                ax.scatter(tt[h["i"]],h["parameters"][k][0],marker="^",s=10,c="black")
        format_axis(ax)
        ax.set_title("Dominant slot; triangles mark births" if m!="G1" else "Snapshot-local slots")
    g.suptitle("Stacked current observations | no temporal fit")
    g.savefig(dest/"pa_time.png",dpi=112)
    plt.close(g)


def histories_plot(dest,loc):
    f=pd.read_csv(loc/"comparison.csv")
    g,ax=plt.subplots(2,1,figsize=(14,6),sharex=True,layout="constrained")
    tt=pd.to_datetime(f.utc,utc=True)
    for m in ("G0",*MODES):
        ax[0].step(tt,f[f"{m}_k"],where="post",label=m)
        ax[0].plot(tt,f[f"{m}_active"],ls=":",c=ax[0].lines[-1].get_color())
        ax[1].scatter(tt,f[f"{m}_update_seconds"],label=m,s=10)
    ax[0].set_ylabel("Requested K, dotted active")
    ax[1].set_ylabel("Update duration (s)")
    ax[0].legend()
    ax[1].legend()
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
    g.savefig(dest/"count_and_runtime.png",dpi=114)
    plt.close(g)
    p=pd.read_csv(loc/"parameters.csv")
    g,ax=plt.subplots(3,2,figsize=(15,8),sharex="col",layout="constrained")
    for m,axs in zip(("G2","G3"),ax.T):
        a=p[(p["mode"]==m)&(p.id>0)]
        for tid,q in a.groupby("id"):
            c=ref.fig.rgb(np.asarray([tid]),6 if m=="G2" else 9)[0]/255.
            stamp=pd.to_datetime(q.utc,utc=True)
            for axis,key in zip(axs,("amplitude","center","width")):
                axis.plot(stamp,q[key],label=str(tid),color=c,lw=.9)
                axis.scatter(stamp[q.born],q[key][q.born],c=[c],s=15,marker="^")
                axis.scatter(stamp[~q.active],q[key][~q.active],c=[c],s=12,marker="x")
                axis.set_ylabel(key)
        axs[0].set_title(m+" | triangle birth, x inactive")
        axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
    g.savefig(dest/"parameters.png",dpi=114)
    plt.close(g)


def render(loc,day,d,history,results):
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(prior.D22,day)
    target=np.flatnonzero(d.target)
    np.testing.assert_array_equal(target,ref.d21.target_indices(saved.subset))
    for kind in ("tracking","angular"):
        dest=loc/"animations"/kind
        frames=dest/"frames"
        frames.mkdir(parents=True)
        exported=[]
        for i in target:
            img=frames/f"Pair{d.pairs[i]:03d}.png"
            title=rd.header(i)
            if kind=="angular":
                angular_frame(img,d,history["G3"][i],title+" | G3 causal")
            else:
                raw=ref.fig.rd_image(rd,i)
                detection=d.states[i]==1
                cards=[ref.fig.panel(Image.fromarray(raw),"Canonical RD"),
                       ref.fig.panel(ref.fig.patch_overlay(raw,detection),"Detected P04")]
                for m,label,scope in zip(("G0",*MODES),
                      ("G0 D25 2D online","G1 1D snapshot-local","G2 1D warm","G3 1D amplitude-first"),
                      (3,100+i,6,9)):
                    h=history[m][i]
                    if h["available"]:
                        label+=f" | K {h['k']} active {h['active']}"
                    else:
                        label+=" | unavailable"
                    cards.append(ref.d19.d18.view_patch(raw,detection,results[m]["owners"][i],scope,label))
                ref.fig.canvas(cards,title,3).save(img,compress_level=2)
            exported.append(img)
        ref.frames_export(dest,exported,target,rd,z,saved)
        info=json.loads((dest/"export.json").read_text())
        info["background"]="immutable causal outputs" if kind=="tracking" else "current PA observation only"
        (dest/"export.json").write_text(json.dumps(info,indent=2)+"\n")


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,h,outputs=load(root,day)
    np.savez_compressed(loc/"G0_reference.npz",owners=outputs["G0"]["owners"],utc=d.times,pair=d.pairs)
    tables(loc,day,d,h,outputs)
    figures=loc/"figures"
    figures.mkdir()
    pa_time(figures,d,h,outputs)
    histories_plot(figures,loc)
    wanted=(33,34,36,38,44,49) if day=="20101212" else (103,121,124) if day=="20240503" else (112,132,134)
    for i,p in enumerate(d.pairs):
        if p in wanted:
            angular_frame(figures/f"Pair{p:03d}_angular.png",d,h["G3"][i],f"{day} | Pair {p:03d} | G3")
    render(loc,day,d,h,outputs)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def synthetic_plot(root):
    loc=root/"synthetic"
    cases=("numerical_background","isolated_transient","fixed_geometry_rising","internal_peaks",
           "partially_overlapping","strong_then_weak","sequential_same_PA","PA_wrap")
    g,ax=plt.subplots(len(cases),4,figsize=(14,16),layout="constrained")
    for case,row in zip(cases,ax):
        folder=loc/case
        with np.load(folder/"input.npz") as f:
            row[0].imshow(f["y"].T,origin="lower",aspect="auto",cmap="magma")
            row[0].set_title(case+" | evidence",fontsize=8)
        for m,a,scope in zip(MODES,row[1:],(0,6,9)):
            with np.load(folder/f"{m}.npz") as f:
                ids=f["owners"][:,0,:].T
            rgb=ref.fig.rgb(ids,scope)
            rgb[ids==0]=0
            a.imshow(rgb,origin="lower",aspect="auto")
            a.set_title(m+" | ownership",fontsize=8)
        for a in row:
            a.set_xlabel("Frame")
            a.set_ylabel("PA bin")
    g.suptitle("Synthetic failures and controls | stable G2/G3 ID colors")
    g.savefig(loc/"identity_controls.png",dpi=102)
    plt.close(g)


def verify(root):
    exports=[]
    for day,n in zip(DAYS,(33,43,43)):
        loc=root/day
        d=prior.load(day)
        z,_,saved,source=ref.read(prior.D22,day)
        target=np.flatnonzero(d.target)
        assert n==len(target)
        a=pd.read_csv(loc/"causality.csv")
        assert len(a)==15 and a.exact.all()
        for path,sha in json.loads((loc/"inputs.json").read_text()).items():
            assert prior.d24.base.raw.sha(Path(path))==sha
        g0=D25/day/"G2"/"online.npz"
        with np.load(loc/"G0_reference.npz") as f,np.load(g0) as old:
            np.testing.assert_array_equal(f["owners"],old["owners"])
        for m in MODES:
            with np.load(loc/m/"online.npz") as f:
                np.testing.assert_array_equal(f["utc"],d.times)
                assert (f["owners"][~d.accepted]==0).all()
                assert not np.any((f["owners"]>0)&(d.states!=1))
                np.testing.assert_array_equal(f["profiles"].sum(1),f["reconstruction"])
        for group in ("tracking","angular"):
            a=loc/"animations"/group
            m=pd.read_csv(a/"target_manifest.csv")
            np.testing.assert_array_equal(m.pair,d.pairs[target])
            np.testing.assert_array_equal(pd.to_datetime(m.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          d.times[target])
            with Image.open(a/"tracking.gif") as im,ZipFile(a/"tracking.zip") as zipf:
                assert im.n_frames==n and zipf.namelist()==m.filename.tolist() and zipf.testzip() is None
                assert all(zipf.read(f)==(a/"frames"/f).read_bytes() for f in zipf.namelist())
            info=json.loads((a/"export.json").read_text())
            exports.append(dict(date=day,topic=group,qc_excluded=int((~source["accepted"][target]).sum()),**info))
    pd.DataFrame(exports).to_csv(root/"verified_exports.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{prior.d24.base.raw.sha(f)}  {f.relative_to(root)}\n")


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
            from experiments.ret_tracking.d26_synthetic import run
            run(root/"synthetic")
        synthetic_plot(root)


if __name__=="__main__":
    main()
