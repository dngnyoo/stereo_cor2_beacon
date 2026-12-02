"""Canonical RD exports and causal ridge diagnostics."""
import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.ret_tracking import d29_review as ref29
from experiments.ret_tracking.run_d30_ridge import OUT,SOURCE,INPUTS,METHODS,d29,records,frame_at,write
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec

ref = ref29.ref


def maps(ax, field, radius, vmax, title, *, log=False):
    ax.imshow(np.log1p(field) if log else field,origin="lower",aspect="auto",cmap="magma",
              extent=(radius[0],radius[-1],0,360),vmin=0,vmax=np.log1p(vmax) if log else vmax)
    ax.set(title=title,xlabel="Radius (px)",ylabel="PA (deg)")


def evidence_card(path,d,rd,i,radius,rsun,models,steps,scale,log=False):
    x,keep,_,f = frame_at(d,i,models[i])
    now = steps[i]
    current = now["ridge"]["T4"]["objects"]
    which = np.array(now["ids"]["T4"],dtype=int)
    confirmed = f.q[which>0].sum(0)
    pending = f.q[which==0].sum(0)
    q = d.evidence[i]
    fig,axes = plt.subplots(2,4,figsize=(15,6.7),layout="constrained")
    for ax,field,title in zip(axes.flat[:5],(q,f.q.sum(0),confirmed,pending,q-confirmed),
                              ("RET positive","All accepted Gaussian Q","Confirmed Q",
                               "Pending / unresolved Q","Effective residual")):
        maps(ax,np.where(d.valid[i],field,np.nan),radius,scale,title,log=log)
    a = axes.flat[5]
    a.plot(d.pa,d.projection[i],c="black",label="Observed PA Sum")
    a.axhline(x["b"],c="#666666",ls="--",label=f"B={x['b']:.3g}")
    for g,k in zip(x["g"],keep):
        a.plot(d.pa,g,ls="-" if k else ":",alpha=.7)
    a.legend(fontsize=6)
    a.set(xlabel="PA (deg)",title="Gaussian model and background")
    good = [r for r in current if "fit" in r]
    a,b = axes.flat[6:]
    tmax = 0.
    for r in good:
        fit = r["fit"]
        offsets = np.array([(w["utc"]-f.utc)/6e10 for w in fit["witnesses"]])
        dist = kms_to_px_per_sec(fit["velocity"],rsun)*offsets*60
        a.plot(offsets,fit["radius"]+dist,label=f"ID={r['track'] or 'pending'} v={fit['velocity']:g}")
        for w,minute,shift in zip(fit["witnesses"],offsets,dist):
            _,_,_,ff=frame_at(d,w["frame"],models[w["frame"]])
            profile = ff.q[w["component"]].sum(0)
            b.plot(radius-shift,minute+profile/max(scale*len(d.pa),1e-12)*15,alpha=.75)
            if w["supports"]:
                a.scatter(minute,fit["radius"]+shift,s=14)
        b.axvline(fit["radius"],ls=":",alpha=.6)
        tmax = min(tmax,offsets.min())
    if good:
        a.legend(fontsize=6)
    a.set(title="Causal selected ridges / witnesses",xlabel="Minutes relative to current",ylabel="Radius (px)")
    b.set(title="Motion-aligned radial profiles",xlabel="Aligned radius (px)",ylabel="Minutes relative to current")
    fig.suptitle(rd.header(i)+(" | log1p" if log else " | shared absolute RET scale"))
    fig.savefig(path,dpi=78)
    plt.close(fig)


def three_d(path,d,i,radius,rsun,models,steps,scale):
    f = plt.figure(figsize=(10,7),layout="constrained")
    ax = f.add_subplot(projection="3d")
    for t in range(i,-1,-1):
        minute=(int(d.times[t])-int(d.times[i]))/6e10
        if minute < -360:
            break
        _,_,_,frame=frame_at(d,t,models[t])
        for j,q in enumerate(frame.q):
            jj,kk=np.unravel_index(np.argsort(q.ravel())[-70:],q.shape)
            val=q[jj,kk]
            if val.max(initial=0)<=0:
                continue
            ax.scatter(d.pa[jj],radius[kk],minute,c=val,vmin=0,vmax=scale,cmap="magma",s=7)
    current = steps[i]["ridge"]["T4"]
    for r in current["hypotheses"]:
        u=np.array([(x["utc"]-int(d.times[i]))/6e10 for x in r["witnesses"]])
        ax.plot(np.full(len(u),r["angle"]),r["radius"]+kms_to_px_per_sec(r["velocity"],rsun)*60*u,u,
                color="gray",alpha=.35,ls=":")
    for r in current["objects"]:
        if "fit" not in r:
            continue
        fit=r["fit"]
        u=np.array([(x["utc"]-int(d.times[i]))/6e10 for x in fit["witnesses"] if x["supports"]])
        ax.plot(np.full(len(u),fit["angle"]),fit["radius"]+kms_to_px_per_sec(fit["velocity"],rsun)*60*u,u,
                marker="o",lw=2,color="tab:blue" if r["track"] else "tab:orange")
    ax.set(xlabel="PA (deg)",ylabel="Radius (px)",zlabel="Causal time (minutes)",
           title="Owned evidence samples | blue confirmed, orange pending, gray alternatives")
    f.savefig(path,dpi=105)
    plt.close(f)


def review(root,day):
    start=perf_counter()
    dest=root/day
    d,_,radius,rsun,*_=d29.prior.load(day)
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(d29.base.D22,day)
    primary=np.flatnonzero(d.target)
    np.testing.assert_array_equal(primary,ref.d21.target_indices(saved.subset))
    rows=records(SOURCE/day/"models.jsonl.gz")
    models=[x for x in rows if x["method"]==INPUTS["G1"]]
    steps=records(dest/"G1_decisions.jsonl.gz")
    scale=max(float(d.evidence[primary].max()),1e-12)
    with np.load(dest/"G1_ownership.npz") as f:
        owners=f["online"]
    sums=[]
    for topic in ("ownership","evidence"):
        host=dest/"animations"/topic
        (host/"frames").mkdir(parents=True)
        files=[]
        for i in primary:
            p=host/"frames"/f"Pair{d.pairs[i]:03d}.png"
            if topic=="ownership":
                image=ref.fig.rd_image(rd,i)
                detections=d.states[i]==1
                panels=[ref.fig.panel(Image.fromarray(image),"Canonical RD"),
                        ref.fig.panel(ref.fig.patch_overlay(image,detections),"Detected P04")]
                for method in ("T0","T1","T2","T3","T4"):
                    panels.append(ref.d19.d18.view_patch(image,detections,owners[METHODS.index(method),i],3,
                                  f"G1 {method} | {'legacy publication' if method in ('T0','T1') else 'online confirmed'}"))
                ref.fig.canvas(panels,rd.header(i),3).save(p,compress_level=2)
            else:
                evidence_card(p,d,rd,i,radius,rsun,models,steps,scale)
            files.append(p)
        ref.frames_export(host,files,primary,rd,z,saved)
        with ZipFile(host/"tracking.zip") as f:
            assert f.testzip() is None
            assert f.namelist()==[p.name for p in files]
            assert all(f.read(p.name)==p.read_bytes() for p in files)
        with Image.open(host/"tracking.gif") as f:
            assert f.n_frames==len(primary)
        assert np.all(np.diff(d.times[primary])>0) and np.all(np.diff(d.pairs[primary])>0)
        sums.append(dict(date=day,topic=topic,frames=len(primary),qc=int((~d.accepted[primary]).sum()),
                         warmup=int((~d.target).sum()),verified=True))
    figures=dest/"figures"
    figures.mkdir()
    focus={"20101212":(34,36,37,38,44,49),"20240503":(106,110,112,114,118),"20240510":(110,113,116)}
    for i in primary:
        pair=int(d.pairs[i])
        if pair in focus[day]:
            evidence_card(figures/f"Pair{pair:03d}_log.png",d,rd,i,radius,rsun,models,steps,scale,log=True)
            three_d(figures/f"Pair{pair:03d}_3d.png",d,i,radius,rsun,models,steps,scale)
    fig,ax=plt.subplots(figsize=(12,4),layout="constrained")
    ax.imshow(d.projection[primary].T,origin="lower",aspect="auto",vmin=0,cmap="magma",
              extent=(d.pairs[primary[0]]-.5,d.pairs[primary[-1]]+.5,0,360))
    for i in primary:
        p=np.asarray(models[i]["parameters"]).reshape(-1,3)[np.asarray(models[i]["keep"],bool)]
        for param,state in zip(p,steps[i]["ids"]["T4"]):
            ax.scatter(d.pairs[i],param[0],s=9,color="cyan" if state else "orange")
    ax.set(xlabel="Pair",ylabel="PA (deg)",title="G1 PA–time | cyan confirmed, orange pending or unresolved")
    fig.savefig(figures/"pa_time.png",dpi=125)
    plt.close(fig)
    write(dest/"verified_exports.csv",sums)
    (dest/"render_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start)))


def input_comparison(root,day):
    dest=root/day
    d,_,radius,_,*_=d29.prior.load(day)
    rd=ref.d19.d18.Inputs(day)
    rows=records(SOURCE/day/"models.jsonl.gz")
    grouped={g:[x for x in rows if x["method"]==method] for g,method in INPUTS.items()}
    traces={g:records(dest/f"{g}_decisions.jsonl.gz") for g in INPUTS}
    pair={"20101212":36,"20240503":112,"20240510":113}[day]
    i=int(np.flatnonzero(d.pairs==pair)[0])
    scale=max(float(d.evidence[d.target].max()),1e-12)
    fig,axes=plt.subplots(3,3,figsize=(12,9),layout="constrained")
    for a,(g,model) in enumerate(grouped.items()):
        x,_,_,f=frame_at(d,i,model[i])
        ids=np.asarray(traces[g][i]["ids"]["T4"],int)
        accepted=f.q.sum(0)
        explained=f.q[ids>0].sum(0)
        maps(axes[a,0],accepted,radius,scale,f"{g} all accepted | B={x['b']:.3g}")
        maps(axes[a,1],explained,radius,scale,f"{g} confirmed | {list(ids[ids>0])}")
        maps(axes[a,2],d.evidence[i]-explained,radius,scale,f"{g} residual")
    fig.suptitle(rd.header(i)+" | T4, shared absolute evidence scale")
    fig.savefig(dest/"figures"/f"Pair{pair:03d}_inputs.png",dpi=105)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("review","synthetic","compare","seal"))
    p.add_argument("--run-id",default="v01")
    p.add_argument("--date",choices=d29.DAYS)
    a=p.parse_args()
    root=OUT/a.run_id
    if a.stage=="review":
        review(root,a.date)
    elif a.stage=="compare":
        input_comparison(root,a.date)
    elif a.stage=="synthetic":
        from experiments.ret_tracking.d30_synthetic import run
        run(root/"synthetic")
    else:
        files=sorted(f for f in root.rglob("*") if f.is_file())
        with (root/"artifacts.sha256").open("x") as f:
            for x in files:
                f.write(f"{d29.raw.sha(x)}  {x.relative_to(root)}\n")


if __name__=="__main__":
    main()
