"""D27 reference comparisons, spatial/volumetric diagnostics, and media verification."""
import argparse
from ast import literal_eval
import gzip
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d25_causal_review import reference_summary,iou
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d27_volume import HOUR,METHODS
from experiments.ret_tracking.run_d27_volume import OUT,D26,DAYS,base,raw,inputs

ref=base.ref


def lines(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def arrays(loc,d):
    with np.load(loc/"volume_factorization.npz") as f:
        w=f["weights"]
        r=f["residual"]
        ids={m:f[m+"_ids"] for m in METHODS}
    return w,r,ids


def summarize(loc,day,d,hist,owners,nodes):
    rd=ref.d19.d18.Inputs(day)
    z,_,_,_=ref.read(base.D22,day)
    focal=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    f=pd.read_csv(loc/"frames.csv")
    lookup=pd.DataFrame([{k:x.get(k) for k in ("mode","frame","pair","track","component","reason",
                         "amplitude","pa","width","angular_mass","spatial_mass","historical_frames",
                         "candidate_nodes","potential_split")} for x in nodes])
    counts=pd.read_csv(loc/"patches.csv.gz").query("owner>0").groupby(["mode","frame","owner"]).size().to_dict()
    prior=[]
    with np.load(D26/day/"G1"/"online.npz") as a:
        for x in a["owners"]:
            unique,n=np.unique(x[x>0],return_counts=True)
            prior.append(dict(zip(unique,n)))
    slots=[]
    with (D26/day/"G1/history.jsonl").open() as h:
        for r in map(json.loads,h):
            slots.append([j+1 for j,v in enumerate(r.get("parameters",[])) if v[2]>0])
    lookup["snapshot_P04_support"]=[prior[i].get(slots[i][c],0) for i,c in zip(lookup.frame,lookup.component)]
    lookup["track_P04_owned"]=[counts.get((m,i,x),0) if x else 0 for m,i,x in zip(lookup["mode"],lookup.frame,lookup.track)]
    lookup.to_csv(loc/"object_support.csv",index=False)
    tracks=[]
    for (m,t),a in lookup.query("track>0").groupby(["mode","track"]):
        i,j=int(a.frame.min()),int(a.frame.max())
        tracks.append(dict(mode=m,track=t,first_pair=d.pairs[i],last_pair=d.pairs[j],utc_first=d.times[i],
                           utc_last=d.times[j],duration_hours=(d.times[j]-d.times[i])/HOUR,
                           frames=a.frame.nunique(),components=len(a),target_birth=d.target[i],
                           target_frames=int(d.target[a.frame.unique()].sum()),
                           patches=sum(counts.get((m,k,t),0) for k in a.frame.unique()),
                           ended_observed=any((m,t) in literal_eval(x) for x in f.ends)))
    pd.DataFrame(tracks).to_csv(loc/"tracks.csv",index=False)
    rows=[]
    for i,pair in enumerate(d.pairs):
        r=f.iloc[i].to_dict()
        r["detected"]=int((d.states[i]==1).sum())
        r["T0_assigned"]=int((owners["T0"][i]>0).sum())
        for method in owners:
            a=owners[method][i]
            if method!="T0":
                r[method+"_vs_T0_iou"]=iou(a,owners["T0"][i])
            if focal is not None and 33<=pair<=49:
                for k,v in reference_summary(a,focal[i]).items():
                    r[f"{method}_{k}"]=json.dumps(v) if isinstance(v,dict) else v
        rows.append(r)
    pd.DataFrame(rows).to_csv(loc/"comparison.csv",index=False)


def time_axis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
    ax.tick_params(axis="x",labelrotation=16)


def pa_time(dest,day,d,hist,w,ids,nodes):
    tt=mdates.date2num(pd.to_datetime(d.times,utc=True).to_pydatetime())
    split=np.r_[0,np.flatnonzero(np.diff(d.times)/HOUR>1.25)+1,len(tt)]
    def heat(ax,a,title):
        for i,j in zip(split[:-1],split[1:]):
            ax.pcolormesh(tt[i:j],d.pa,a[i:j].T,shading="nearest",cmap="magma")
        time_axis(ax)
        ax.set(ylabel="PA (deg)",title=title)
    g,ax=plt.subplots(1,3,figsize=(16,5),layout="constrained")
    heat(ax[0],d.projection,"Observed PA–Time evidence")
    guided=np.where(np.isfinite(d.projection),w.sum(1)*d.projection,np.nan)
    heat(ax[1],guided,"Allocated independent Gaussian contributions")
    heat(ax[2],d.projection,"T1 detections and accepted links")
    for node in nodes:
        if node["mode"]!="T1":
            continue
        i=node["frame"]
        p=node["pa"]
        tid=node["track"]
        color=ref.fig.rgb(np.array([tid]),3)[0]/255 if tid else "#999999"
        ax[2].scatter(tt[i],p,s=12,color=color,marker="o" if tid else "x")
        if "link" in node:
            link=node["link"]
            j=link["previous"]
            from_pa=hist[j][link["old"],0]
            if abs(from_pa-p)<=180:
                ax[2].plot([tt[j],tt[i]],[from_pa,p],color=color,lw=.8)
    g.suptitle(day+" | archived current angular fits | retrospective display of immutable links")
    g.savefig(dest/"T1_pa_time.png",dpi=110)
    plt.close(g)


def focus_maps(dest,day,d,hist,radius,w,nodes,edges):
    pair={"20101212":36,"20240503":121,"20240510":134}[day]
    i=int(np.flatnonzero(d.pairs==pair)[0])
    for pp in ((33,34,36,47,49) if day=="20101212" else (pair,)):
        j=int(np.flatnonzero(d.pairs==pp)[0])
        y=d.projection[j]
        f=profiles(hist[j],d.pa)
        g,ax=plt.subplots(figsize=(9,3.5),layout="constrained")
        ax.plot(d.pa,y,label="Observed",c="black")
        for k,(p,a) in enumerate(zip(hist[j],f)):
            ax.plot(d.pa,a,label=f"slot {k} | A={p[2]:.3g} PA={p[0]:.1f} σ={p[1]:.1f}°")
        ax.plot(d.pa,y-f.sum(0),label="Signed residual",ls="--")
        ax.set(xlabel="PA (deg)",title=f"{day} Pair {pp:03d} | common G1 snapshot")
        ax.legend(fontsize=7)
        g.savefig(dest/f"Pair{pp:03d}_angular.png",dpi=113)
        plt.close(g)
    candidates=[x for x in edges if x["current"]==i and x["previous"]==i-1]
    linked=[x["link"] for x in nodes if x["mode"]=="T2" and x["frame"]==i and "link" in x]
    chosen=max(linked or candidates,key=lambda x:x["aligned"],default=None)
    if chosen is None:
        return
    j=chosen["previous"]
    old=w[j,chosen["old"],:,None]*d.evidence[j]
    new=w[i,chosen["new"],:,None]*d.evidence[i]
    adv=np.array([np.interp(radius-chosen["displacement_px"],radius,a,left=0,right=0) for a in old])
    supported=np.array([np.interp(radius-chosen["displacement_px"],radius,s,left=0,right=0)>=1-1e-10 for s in d.valid[j]])
    adv=np.where(supported&d.valid[i],adv,np.nan)
    g,a=plt.subplots(1,5,figsize=(20,4.2),layout="constrained")
    vmax=max(old.max(),new.max())
    for ax,v,title in zip(a[:4],(old,new,adv,np.fmin(adv,new)),
                         ("Previous field","Current field","Transported previous","Aligned intersection")):
        if title=="Aligned intersection":
            v=np.where(np.isfinite(adv),v,np.nan)
        ax.imshow(v,origin="lower",aspect="auto",extent=(radius[0],radius[-1],0,360),vmin=0,vmax=vmax,cmap="magma")
        ax.set(title=title,xlabel="Radius (px)",ylabel="PA (deg)")
    alt=sorted(candidates,key=lambda x:x["aligned"],reverse=True)[:8]
    a[4].barh(np.arange(len(alt)),[x["aligned"] for x in alt])
    a[4].set_yticks(np.arange(len(alt)),[f"{x['old']} → {x['new']}" for x in alt])
    a[4].set(title="Candidate aligned scores",xlabel="Conservative overlap")
    g.suptitle(f"Pair {pair} | {'accepted' if linked else 'rejected candidate'} | direct {chosen['direct']:.3f} | "
               f"best {chosen['aligned']:.3f} | {chosen['velocity_kms']:.0f} km/s, Δr {chosen['displacement_px']:.2f} px")
    g.savefig(dest/"T2_alignment.png",dpi=112)
    plt.close(g)


def window(d,i):
    if not d.accepted[i]:
        return np.empty(0,int)
    j=i
    while j>0 and d.accepted[j-1] and d.times[j]-d.times[j-1]<=1.25*HOUR and d.times[i]-d.times[j-1]<=6*HOUR:
        j-=1
    return np.arange(j,i+1)


def volumes(d,i,w,r,ids):
    ix=window(d,i)
    original=d.evidence[ix]
    accepted={}
    # Factorization makes these arrays for the plotted window only.
    q=w[ix,:,:,None]*original[:,None]
    guided=q.sum(1)
    missing=r[ix,:,None]*original+np.where(ids[ix,:,None,None]==0,q,0.).sum(1)
    for t in np.unique(ids[ix]):
        if t>0:
            accepted[int(t)]=np.where(ids[ix,:,None,None]==t,q,0.).sum(1)
    return ix,original,guided,missing,accepted


def visible(a,limit):
    if not a.size or not np.any(a>0):
        return np.empty(0,int)
    nz=np.flatnonzero(a.ravel()>0)
    loc=nz[np.argsort(a.ravel()[nz],kind="stable")[-limit:]]
    return loc


def volume_figure(path,d,i,radius,w,r,ids,title):
    ix,orig,guided,unknown,accepted=volumes(d,i,w,r,ids)
    g=plt.figure(figsize=(11,7.8),layout="constrained")
    ax=[g.add_subplot(2,2,j+1,projection="3d") for j in range(4)]
    tracked=orig-unknown
    peak=max(float(orig.max(initial=0)),1e-30)
    h=(d.times[ix]-d.times[i])/HOUR
    for x,a,label in zip(ax,(orig,guided,tracked,unknown),
                         ("F0 evidence","Gaussian-guided evidence","T3 tracked evidence","Unassigned incl. O2 residual")):
        where=visible(a,1800)
        if len(where):
            t,p,b=np.unravel_index(where,a.shape)
            val=a.ravel()[where]
            strength=np.sqrt(np.clip(val/peak,0,1))
            if label=="T3 tracked evidence" and accepted:
                keys=np.array(list(accepted))
                aa=np.array([g.ravel()[where] for g in accepted.values()])
                ids_at=keys[aa.argmax(0)]
                rgb=ref.fig.rgb(ids_at,3)/255.
            else:
                rgb=plt.cm.inferno(.15+.8*strength)[:,:3]
            color=np.c_[rgb,.20+.73*strength]
            x.scatter(d.pa[p],radius[b],h[t],s=5,c=color,depthshade=False)
        if not len(ix):
            x.text2D(.22,.65,"QC excluded or unavailable",transform=x.transAxes)
        x.plot([0,360],[radius[0],radius[0]],[0,0],c="gray",lw=.8)
        x.set(xlabel="PA (deg)",ylabel="Radius (px)",zlabel="Hours to current",
              xlim=(0,360),ylim=(radius[0],radius[-1]),zlim=(-6,0.1),title=label)
        x.view_init(elev=24,azim=-68)
    g.suptitle(title+" | each panel up to 1,800 strongest cells | intensity opacity | gray line: current UTC",fontsize=10)
    g.savefig(path,dpi=87)
    plt.close(g)


def orthogonal(dest,d,i,radius,w,r,ids):
    ix,orig,guided,missing,by=volumes(d,i,w,r,ids)
    if not len(ix):
        return
    tt=(d.times[ix]-d.times[i])/HOUR
    bands=(40,110,210)
    projections=[(lambda a:a.sum(2).T,tt,d.pa,"PA–Time"),
                 (lambda a:a.sum(1).T,tt,radius,"Radius–Time"),
                 (lambda a:a[-1],radius,d.pa,"PA–Radius current")]
    for a in bands:
        sel=abs((d.pa-a+180)%360-180)<=6
        projections.append((lambda x,sel=sel:x[:,sel].sum(1).T,tt,radius,f"Radius–Time | PA {a}±6°"))
    g,axs=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for ax,(project,x,y,name) in zip(axs.flat,projections):
        o=project(orig)
        level=o.max(initial=0) or 1.
        if by:
            ts=np.array(list(by))
            contrib=np.stack([project(s) for s in by.values()])
            tracked=contrib.sum(0)
            rgba=ref.fig.rgb(ts[contrib.argmax(0)],3)/255.
            rgba=rgba*np.sqrt(np.clip(tracked/level,0,1))[...,None]
        else:
            rgba=np.zeros((*o.shape,3))
        gray=.45*np.sqrt(np.clip(project(missing)/level,0,1))[...,None]
        rgb=np.clip(rgba+gray,0,1)
        ax.pcolormesh(x,y,rgb,shading="nearest")
        ax.set_title(name)
        ax.set_xlabel("Radius (px)" if "current" in name else "Hours to current")
        ax.set_ylabel("PA (deg)" if name.startswith("PA") else "Radius (px)")
    g.suptitle(f"Pair {d.pairs[i]:03d} | causal T3 | track color + gray residual | per-projection display")
    g.savefig(dest/"T3_orthogonal.png",dpi=112)
    plt.close(g)


def export(loc,day,d,owners,radius,w,r,ids):
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(base.D22,day)
    target=np.flatnonzero(d.target)
    np.testing.assert_array_equal(target,ref.d21.target_indices(saved.subset))
    for topic in ("tracking","causal_volume"):
        dest=loc/"animations"/topic
        frames=dest/"frames"
        frames.mkdir(parents=True)
        paths=[]
        for i in target:
            p=frames/f"Pair{d.pairs[i]:03d}.png"
            header=rd.header(i)
            if topic=="causal_volume":
                volume_figure(p,d,i,radius,w,r,ids,header)
            else:
                image=ref.fig.rd_image(rd,i)
                detection=d.states[i]==1
                tiles=[ref.fig.panel(Image.fromarray(image),"Canonical RD"),
                       ref.fig.panel(ref.fig.patch_overlay(image,detection),"Detected P04")]
                for m,label,scope in zip(("T0",*METHODS),("T0 D26 slot lineage","T1 PA link","T2 pairwise spatial",
                                           "T3 causal volume"),(4,1,2,3)):
                    label+=f" | assigned {(owners[m][i]>0).sum()}"
                    tiles.append(ref.d19.d18.view_patch(image,detection,owners[m][i],scope,label))
                ref.fig.canvas(tiles,header,3).save(p,compress_level=2)
            paths.append(p)
        ref.frames_export(dest,paths,target,rd,z,saved)
        info=json.loads((dest/"export.json").read_text())
        info["background"]="causal 6-hour T3 window" if topic=="causal_volume" else "immutable online PATCH owners"
        (dest/"export.json").write_text(json.dumps(info,indent=2)+"\n")


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,hist,radius,_=inputs(day)
    w,r,ids=arrays(loc,d)
    with np.load(loc/"online.npz") as f:
        owners={m:f[m] for m in METHODS}
    with np.load(D26/day/"G2"/"online.npz") as f:
        np.testing.assert_array_equal(f["utc"],d.times)
        owners["T0"]=f["owners"]
    np.savez_compressed(loc/"T0_reference.npz",owners=owners["T0"],pair=d.pairs,utc=d.times)
    nodes=lines(loc/"decisions.jsonl.gz")
    edges=lines(loc/"candidate_edges.jsonl.gz")
    summarize(loc,day,d,hist,owners,nodes)
    dest=loc/"figures"
    dest.mkdir()
    pa_time(dest,day,d,hist,w,ids,nodes)
    focus_maps(dest,day,d,hist,radius,w,nodes,edges)
    pair={"20101212":36,"20240503":121,"20240510":134}[day]
    i=int(np.flatnonzero(d.pairs==pair)[0])
    volume_figure(dest/"T3_volume.png",d,i,radius,w,r,ids["T3"],f"{day} Pair {pair} | T3")
    orthogonal(dest,d,i,radius,w,r,ids["T3"])
    export(loc,day,d,owners,radius,w,r,ids["T3"])
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick))+"\n")


def synth_plot(root):
    s=root/"synthetic"
    x=pd.read_csv(s/"score_calibration.csv")
    g,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for a,k in zip(ax,("angular","direct","aligned")):
        for is_same,label in ((True,"Same dominant reference"),(False,"Other or no reference")):
            a.hist(x.loc[x.same_reference==is_same,k],bins=np.linspace(0,1,24),histtype="step",density=True,label=label)
        for cut in (.15,.25,.35):
            a.axvline(cut,ls=":" if cut!=.25 else "--",c="black",lw=.8)
        a.set(title=k,xlabel="Overlap",ylabel="Density"); a.legend(fontsize=7)
    g.savefig(s/"score_audit.png",dpi=128)
    plt.close(g)
    rows=list(map(json.loads,(s/"examples.jsonl").read_text().splitlines()))
    examples=("fragment_gap","same_pa_sequential","same_pa_simultaneous","outer_trailing")
    g,axes=plt.subplots(4,3,figsize=(13,9),layout="constrained")
    for name,axs in zip(examples,axes):
        for m,ax in zip(METHODS,axs):
            a=next(x for x in rows if (x["case"],x["mode"])==(name,m))
            for k,seq in enumerate(a["dominant"]):
                ax.plot(np.where(np.asarray(seq)>0,seq,np.nan),marker="o",label=f"Reference {k+1}")
            ax.set(title=name+" "+m,xlabel="Frame",ylabel="Dominant ID"); ax.legend(fontsize=6)
    g.savefig(s/"identity_examples.png",dpi=118)
    plt.close(g)


def verify(root):
    exports=[]
    for day,n in zip(DAYS,(33,43,43)):
        loc=root/day
        d,hist,radius,_=inputs(day)
        target=np.flatnonzero(d.target)
        assert len(target)==n
        c=pd.read_csv(loc/"causality.csv")
        assert len(c)==3 and c.exact.all()
        w,r,ids=arrays(loc,d)
        np.testing.assert_allclose(w.sum(1)+r,1.,atol=1e-12,rtol=0)
        for path,sha in json.loads((loc/"inputs.json").read_text()).items():
            assert raw.sha(Path(path))==sha
        with np.load(loc/"T0_reference.npz") as f,np.load(D26/day/"G2"/"online.npz") as old:
            np.testing.assert_array_equal(f["owners"],old["owners"])
        with np.load(loc/"online.npz") as f:
            np.testing.assert_array_equal(f["pair"],d.pairs)
            np.testing.assert_array_equal(f["utc"],d.times)
            for m in METHODS:
                assert (f[m][~d.accepted]==0).all()
                assert not np.any((f[m]>0)&(d.states!=1))
        for topic in ("tracking","causal_volume"):
            a=loc/"animations"/topic
            m=pd.read_csv(a/"target_manifest.csv")
            np.testing.assert_array_equal(m.pair,d.pairs[target])
            np.testing.assert_array_equal(pd.to_datetime(m.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),d.times[target])
            with Image.open(a/"tracking.gif") as im,ZipFile(a/"tracking.zip") as z:
                assert len(m)==im.n_frames==n and z.namelist()==m.filename.tolist() and z.testzip() is None
                assert all(z.read(x)==(a/"frames"/x).read_bytes() for x in z.namelist())
            info=json.loads((a/"export.json").read_text())
            exports.append(dict(date=day,topic=topic,qc_excluded=int((~d.accepted[target]).sum()),**info))
    pd.DataFrame(exports).to_csv(root/"verified_exports.csv",index=False)
    f=sorted(x for x in root.rglob("*") if x.is_file())
    with (root/"artifacts.sha256").open("x") as out:
        for x in f:
            out.write(f"{raw.sha(x)}  {x.relative_to(root)}\n")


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
            from experiments.ret_tracking.d27_synthetic import run
            run(root/"synthetic")
        synth_plot(root)


if __name__=="__main__":
    main()
