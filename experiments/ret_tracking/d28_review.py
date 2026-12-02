"""D28 qualification, velocity diagnostics, and target-day causal renders."""
import argparse
import gzip
import json
from ast import literal_eval
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d25_causal_review import reference_summary
from experiments.ret_tracking.d27_review import volume_figure,orthogonal
from experiments.ret_tracking.d27_volume import guided,HOUR
from experiments.ret_tracking.d28_tracker import MODES
from experiments.ret_tracking.d28_transport import transport
from experiments.ret_tracking.run_d28_velocity import OUT,D27,DAYS,base,raw,load
ref=base.ref


def records(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def load_run(root,day):
    loc=root/day
    d,p,r,rs,v,*_=load(day)
    with np.load(D27/day/"volume_factorization.npz") as f:
        w,res=f["weights"],f["residual"]
    with np.load(loc/"online.npz") as f:
        own={m:f[m] for m in MODES}
        ids=f["ids"]
    q=w[:,:,:,None]*d.evidence[:,None]
    nodes=records(loc/"decisions.jsonl.gz")
    es=records(loc/"scores.jsonl.gz")
    return d,p,r,rs,v,w,res,q,own,ids,nodes,es


def assess(loc,day,data,own,nodes):
    basef=pd.read_csv(loc/"frames.csv")
    d=ref.d19.d18.Inputs(day)
    z,*_=ref.read(base.D22,day)
    focal=ref.d19.d18.archived(day,d,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    t=pd.DataFrame([{key:x.get(key) for key in ("mode","frame","component","track","reason","historical_frames")}
                    | {"elapsed":x.get("link",{}).get("seconds_elapsed",np.nan),
                       "chosen_score":x.get("link",{}).get("aligned",np.nan)} for x in nodes])
    t["pair"]=data.pairs[t.frame]
    t["target"]=data.target[t.frame]
    t.to_csv(loc/"temporal_objects.csv",index=False)
    audit=pd.read_csv(loc/"mass_audit.csv")
    a=t.merge(audit,on=["frame","component","pair","target"])
    a.to_csv(loc/"qualified_objects_with_support.csv",index=False)
    tracks=[]
    endings={tuple(x) for c in basef.ends for x in literal_eval(c)}
    for (m,tid),x in t.query("track>0").groupby(["mode","track"]):
        i,j=x.frame.min(),x.frame.max()
        tracks.append(dict(mode=m,track=tid,first_pair=data.pairs[i],last_pair=data.pairs[j],
            target_birth=data.target[i],target_frames=int(data.target[x.frame.unique()].sum()),
            frames=x.frame.nunique(),duration_h=(data.times[j]-data.times[i])/HOUR,
            ended=(m,tid) in endings))
    pd.DataFrame(tracks).to_csv(loc/"tracks.csv",index=False)
    if focal is not None:
        rows=[]
        for i in np.flatnonzero((data.pairs>=33)&(data.pairs<=49)):
            for m in MODES:
                row=reference_summary(own[m][i],focal[i])
                rows.append(dict(mode=m,pair=data.pairs[i],assigned=(own[m][i]>0).sum(),**row))
        pd.DataFrame(rows).to_csv(loc/"focused_2010.csv",index=False)


def selected_edges(nodes,edges):
    preferred={n["frame"]:n["link"] for n in nodes if n["mode"]=="E0-V0" and "link" in n
               and n["link"]["previous"]==n["frame"]-1}
    by={}
    for e in edges:
        if e["current"]-e["previous"]==1:
            by.setdefault(e["current"],[]).append(e)
    out={}
    for i,options in by.items():
        # Select maximum V0 among published links; retain a rejected candidate if none links.
        published={(n["link"]["old"],n["component"]) for n in nodes if n["mode"]=="E0-V0" and n["frame"]==i
                   and "link" in n}
        allowed=[e for e in options if (e["old"],e["new"]) in published]
        out[i]=max(allowed or options,key=lambda x:x["V0"])
    return out,by


def edge_maps(path,d,i,radius,rs,v,q,edge,ids,nodeflags,caption,compact=False):
    g,a=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    if edge is None:
        for x in a.flat:
            x.axis("off")
        a[0,1].text(.15,.5,"No usable previous/current object pair",fontsize=14)
    else:
        j=edge["previous"]
        k,l=edge["old"],edge["new"]
        previous,current=q[j,k],q[i,l]
        dt=edge["seconds_elapsed"]
        ex=np.array([np.interp(radius-edge["displacement_px"],radius,z,left=0,right=0) for z in previous])
        support=np.array([np.interp(radius-edge["displacement_px"],radius,z,left=0,right=0)>=1-1e-10
                          for z in d.valid[j]])
        ex=np.where(support&d.valid[i],ex,np.nan)
        rep,_=transport(previous,edge["median"],d.valid[i],radius,rs,dt)
        fwd,_=transport(previous,v[j],d.valid[i],radius,rs,dt)
        bwd,_=transport(current,v[i],d.valid[j],radius,rs,dt,-1)
        if compact:
            maps=(previous,v[j],current,ex,rep,fwd,bwd)
            titles=("Previous Q","Previous RET winner (km/s)","Current Q","V0 exhaustive","V1 representative",
                    "V2 forward","V3 backward")
        else:
            maps=(previous,current,ex,rep,fwd,np.minimum(fwd,current),bwd,np.minimum(bwd,previous))
            titles=("Previous Q","Current Q","V0 exhaustive","V1 representative",
                    "Forward prediction","Forward intersection","Backward prediction","Backward intersection")
        lim=max(previous.max(),current.max(),fwd.max(),bwd.max(),1e-30)
        for index,(x,y,title) in enumerate(zip(a.flat,maps,titles)):
            velocity="km/s" in title
            x.imshow(y,origin="lower",aspect="auto",extent=(radius[0],radius[-1],0,360),
                     vmin=20 if velocity else 0,vmax=2000 if velocity else lim,
                     cmap="viridis" if velocity else "magma")
            x.set(title=title,xlabel="Radius (px)",ylabel="PA (deg)")
        if compact:
            x=a.flat[-1]
            names=["V0","V1","V2","V3","backward"]
            x.bar(names,[edge[k] for k in names],color="#597ca3")
            x.axhline(.25,ls="--",color="black")
            x.set(ylim=(0,1),ylabel="Overlap",title="Same previous/current slot pair")
        pids=[int(ids[j,MODES.index(f"E1-V{m}"),k]) for m in range(4)]
        tids=[int(ids[i,MODES.index(f"E1-V{m}"),l]) for m in range(4)]
        reason=nodeflags.get((i,l,"E1-V2"),"")
        prev_reason=nodeflags.get((j,k,"E1-V2"),"")
        caption+=f" | Pair {d.pairs[j]}→{d.pairs[i]} | Δt {dt/60:.1f} min | " \
                 f"median {edge['median']:.0f} km/s | E1 IDs {pids}→{tids}\n" \
                 f"V0 {edge['V0']:.3f} | V1 {edge['V1']:.3f} | V2 {edge['V2']:.3f} | " \
                 f"backward {edge['backward']:.3f} | V3 {edge['V3']:.3f} | V2 {prev_reason}→{reason}"
    g.suptitle(caption,fontsize=10)
    g.savefig(path,dpi=87)
    plt.close(g)


def history_plot(path,d,p,ids):
    g,axs=plt.subplots(2,2,figsize=(15,8),layout="constrained")
    tt=mdates.date2num(pd.to_datetime(d.times,utc=True).to_pydatetime())
    cuts=np.r_[0,np.flatnonzero(np.diff(d.times)/HOUR>1.25)+1,len(tt)]
    for ax,mode,scope in zip(axs.flat,("E0-V0","E1-V0","E1-V2","T3-qualified-V2"),(1,2,3,3)):
        for a,b in zip(cuts[:-1],cuts[1:]):
            ax.pcolormesh(tt[a:b],d.pa,d.projection[a:b].T,shading="nearest",cmap="magma")
        h=ids[:,MODES.index(mode)]
        for i,params in enumerate(p):
            for j,row in enumerate(params):
                tid=h[i,j]
                c=ref.fig.rgb(np.asarray([tid]),scope)[0]/255 if tid else "#777777"
                ax.scatter(tt[i],row[0],s=11,c=[c],marker="o" if tid else "x")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
        ax.tick_params(axis="x",rotation=15)
        ax.set(title=mode,ylabel="PA (deg)")
    g.suptitle("Observed PA–Time with immutable provisional IDs; gray x = unresolved or rejected")
    g.savefig(path,dpi=110)
    plt.close(g)


def synth_plot(root):
    p=root/"synthetic"
    a=pd.read_csv(p/"mass_audit.csv")
    sens=pd.read_csv(p/"mass_sensitivity.csv")
    cut=json.loads((p/"frozen.json").read_text())["mass_cut"]
    groups=("numerical_background","noise","transient","stationary_inward","weak_outward","uniform","strong_weak")
    g,x=plt.subplots(1,2,figsize=(13,4.5),layout="constrained")
    for j,case in enumerate(groups):
        y=a.query("case==@case and kind=='ideal'").mass
        x[0].scatter(y.clip(lower=1e-16),np.full(len(y),j),s=13,alpha=.65)
    x[0].set(xscale="log",yticks=np.arange(len(groups)),yticklabels=groups,xlabel="Actual owned evidence mass")
    x[0].axvline(cut,ls="--",color="black",label=f"Frozen {cut:g}")
    x[0].legend()
    x[1].semilogx(sens.cut,sens.weak_remaining/sens.weak_total,"o-",label="Ideal weak retained")
    x[1].semilogx(sens.cut,sens.near_rejected/sens.near_total,"o-",label="Numerical rejected")
    x[1].set(xlabel="Candidate cutoff",ylabel="Fraction",ylim=(-.05,1.05))
    x[1].legend()
    g.savefig(p/"mass_audit.png",dpi=127)
    plt.close(g)
    e=pd.read_csv(p/"scores.csv.gz")
    subset=e.query("case in ['accidental','differential','biased','partial_velocity'] and kind=='ideal'")
    g,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,(case,n) in zip(axs.flat,subset.groupby("case")):
        n=n.groupby("current")[["V0","V1","V2","V3"]].max()
        for k in n:
            ax.plot(n.index,n[k],marker="o",label=k)
        ax.axhline(.25,ls="--",color="black")
        ax.set(title=case,ylim=(0,1.04),xlabel="Current observation",ylabel="Maximum pair score")
        ax.legend(fontsize=7)
    g.savefig(p/"prediction_controls.png",dpi=120)
    plt.close(g)


def real_mass_plot(path,day,loc,cut):
    a=pd.read_csv(loc/"mass_audit.csv").query("target")
    focus=a.query("pair in [33,34,35,36,47,48,49]") if day=="20101212" else a
    g,ax=plt.subplots(1,2,figsize=(13,4.5),layout="constrained")
    for u,boolean,title in (("#2c8291",True,"Accepted"),("#df7b45",False,"Rejected")):
        x=a[a.accepted==boolean]
        ax[0].scatter(x.mass.clip(lower=1e-16),x.amplitude.clip(lower=1e-16),c=u,s=12,label=title)
        x=focus[focus.accepted==boolean]
        ax[1].scatter(x.pair,x.mass.clip(lower=1e-16),c=u,s=17,label=title)
    ax[0].set(xscale="log",yscale="log",xlabel="Actual owned mass",ylabel="Fitted amplitude")
    ax[0].axvline(cut,ls="--",color="black")
    ax[1].set(yscale="log",xlabel="Pair",ylabel="Actual owned mass")
    ax[1].axhline(cut,ls="--",color="black")
    for x in ax:
        x.legend()
    g.suptitle(day+" | frozen synthetic-calibrated cutoff")
    g.savefig(path,dpi=122)
    plt.close(g)


def animate(loc,day,d,radius,rs,v,w,res,q,own,ids,nodes,edges):
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(base.D22,day)
    target=np.flatnonzero(d.target)
    np.testing.assert_array_equal(target,ref.d21.target_indices(saved.subset))
    select,by=selected_edges(nodes,edges)
    flags={(x["frame"],x["component"],x["mode"]):x["reason"] for x in nodes}
    plot_cases={}
    admissible=[x for es in by.values() for x in es if d.target[x["current"]]]
    okay=[x for x in admissible if x["V3"]>=.25]
    missed=[x for x in admissible if x["V0"]>=.25 and x["V3"]<.25]
    if okay:
        x=max(okay,key=lambda x:x["V3"])
        plot_cases["bidirectional_support"]=x
    if missed:
        x=max(missed,key=lambda x:x["V0"]-x["V3"])
        plot_cases["exhaustive_only"]=x
    if admissible:
        plot_cases["directional_disagreement"]=max(admissible,key=lambda x:x["disagreement"])
    for k,x in plot_cases.items():
        edge_maps(loc/"figures"/f"{k}.png",d,x["current"],radius,rs,v,q,x,ids,flags,day+" | "+k)
    scopes=("qualification","qualified_methods","velocity","causal_volume")
    for group in scopes:
        host=loc/"animations"/group
        frames=host/"frames"
        frames.mkdir(parents=True)
        files=[]
        for i in target:
            path=frames/f"Pair{d.pairs[i]:03d}.png"
            title=rd.header(i)
            if group=="velocity":
                edge_maps(path,d,i,radius,rs,v,q,select.get(i),ids,flags,title,True)
            elif group=="causal_volume":
                volume_figure(path,d,i,radius,w,res,ids[:,MODES.index("T3-qualified-V2")],title+" | qualified T3 with V2")
            else:
                img=ref.fig.rd_image(rd,i)
                det=d.states[i]==1
                tiles=[ref.fig.panel(Image.fromarray(img),"Canonical RD"),ref.fig.panel(ref.fig.patch_overlay(img,det),"Detected P04")]
                modes=("E0-V0","E1-V0","E0-V2","E1-V2") if group=="qualification" else tuple(f"E1-V{j}" for j in range(4))
                for j,m in enumerate(modes):
                    tiles.append(ref.d19.d18.view_patch(img,det,own[m][i],j+1,
                        f"{m} | assigned {(own[m][i]>0).sum()}"))
                ref.fig.canvas(tiles,title,3).save(path,compress_level=2)
            files.append(path)
        ref.frames_export(host,files,target,rd,z,saved)
        info=json.loads((host/"export.json").read_text())
        info["background"]="causal 6-hour qualified V2 graph" if group=="causal_volume" else "immutable chronological D28"
        (host/"export.json").write_text(json.dumps(info,indent=2)+"\n")


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,p,radius,rs,v,w,res,q,own,ids,nodes,edges=load_run(root,day)
    assess(loc,day,d,own,nodes)
    figs=loc/"figures"
    figs.mkdir()
    cut=json.loads((root/"synthetic"/"frozen.json").read_text())["mass_cut"]
    real_mass_plot(figs/"mass_audit.png",day,loc,cut)
    history_plot(figs/"pa_time.png",d,p,ids)
    focus={"20101212":36,"20240503":121,"20240510":134}[day]
    i=int(np.flatnonzero(d.pairs==focus)[0])
    if day=="20101212":
        alt=[e for e in edges if (e["previous"],e["current"])==(i-1,i)]
        edge=max(alt,key=lambda e:e["V0"],default=None)
        edge_maps(figs/"Pair036_velocity.png",d,i,radius,rs,v,q,edge,ids,{},"2010-12-12 Pair 035→036")
    orthogonal(figs,d,i,radius,w,res,ids[:,MODES.index("T3-qualified-V2")])
    animate(loc,day,d,radius,rs,v,w,res,q,own,ids,nodes,edges)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick))+"\n")


def verify(root):
    check=[]
    for day,n in zip(DAYS,(33,43,43)):
        loc=root/day
        d,*_=load(day)
        z,_,saved,source=ref.read(base.D22,day)
        target=np.flatnonzero(d.target)
        assert len(target)==n
        proof=pd.read_csv(loc/"causality.csv")
        assert len(proof)==3 and proof.exact.all()
        for p,h in json.loads((loc/"inputs.json").read_text()).items():
            assert raw.sha(Path(p))==h
        with np.load(loc/"online.npz") as f,np.load(D27/day/"online.npz") as prior:
            np.testing.assert_array_equal(f["pairs"],d.pairs)
            np.testing.assert_array_equal(f["utc"],d.times)
            np.testing.assert_array_equal(f["E0-V0"],prior["T2"])
            np.testing.assert_array_equal(f["T3-original"],prior["T3"])
            for key in MODES:
                assert not f[key][~d.accepted].any()
                assert not np.any((f[key]>0)&(d.states!=1))
        for group in ("qualification","qualified_methods","velocity","causal_volume"):
            dest=loc/"animations"/group
            a=pd.read_csv(dest/"target_manifest.csv")
            np.testing.assert_array_equal(a.pair,d.pairs[target])
            np.testing.assert_array_equal(pd.to_datetime(a.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          d.times[target])
            with Image.open(dest/"tracking.gif") as i,ZipFile(dest/"tracking.zip") as f:
                assert i.n_frames==n and f.namelist()==a.filename.tolist() and f.testzip() is None
                assert all(f.read(k)==(dest/"frames"/k).read_bytes() for k in f.namelist())
            info=json.loads((dest/"export.json").read_text())
            check.append(dict(date=day,group=group,qc=int((~d.accepted[target]).sum()),**info))
    pd.DataFrame(check).to_csv(root/"verified_exports.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for f in files:
            out.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("review","synthetic","synthetic_plot","verify"))
    p.add_argument("--date",choices=DAYS,default=DAYS[0])
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id
    if a.stage=="review":
        review(root,a.date)
    elif a.stage=="verify":
        verify(root)
    else:
        if a.stage=="synthetic":
            from experiments.ret_tracking.d28_synthetic import run
            run(root/"synthetic")
        synth_plot(root)


if __name__=="__main__":
    main()
