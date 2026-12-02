"""Read-only model diagnostics, absolute-scale graphical comparisons, and exports."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image,ImageOps,ImageDraw

from experiments.ret_tracking.d25_causal_review import reference_summary
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d29_gaussian import GRID,METHODS
from experiments.ret_tracking.run_d29_gaussian import OUT,DAYS,D28,base,raw,prior,model,focus

ref=base.ref
DISPLAY=("F0","F1-100","F2-100","F3-100")
TOPICS=("profiles","spatial","ownership")


def records(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def details(data,i,row):
    y=data.projection[i]
    z=model(row["parameters"],row["background"],y,data.pa)
    keep=np.asarray(row["keep"],bool)
    ids=np.asarray(row["ids"])
    e=data.evidence[i]
    total=z["g"][keep].sum(0)+z["b"]
    q=z["w"][keep].sum(0)[:,None]*e
    bg=z["bg"][:,None]*e
    un=z["un"][:,None]*e+z["w"][~keep].sum(0)[:,None]*e
    effective=e-z["w"][keep&(ids>0)].sum(0)[:,None]*e
    np.testing.assert_allclose(q+bg+un,e,atol=1e-12,rtol=1e-12)
    return dict(z,row=row,total=total,q=q,bg=bg,un=un,effective=effective)


def summarize(loc,day,d,models,candidate,owners,decisions):
    rd=ref.d19.d18.Inputs(day)
    z,*_=ref.read(base.D22,day)
    focal=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    dcounts=Counter((x["mode"],x["frame"],x["reason"]) for x in decisions)
    objects=[]
    obs=[]
    summaries=[]
    for i,y in enumerate(d.projection):
        value=y[np.isfinite(y)]
        obs.append(dict(frame=i,pair=d.pairs[i],utc_ns=d.times[i],target=d.target[i],available=d.accepted[i],
            mass=value.sum(),energy=value@value,minimum=value.min() if len(value) else np.nan,
            mean=value.mean() if len(value) else np.nan,median=np.median(value) if len(value) else np.nan,
            maximum=value.max() if len(value) else np.nan,variance=value.var() if len(value) else np.nan,
            detected=np.count_nonzero(d.states[i]==1)))
    pd.DataFrame(obs).to_csv(loc/"profile_audit.csv",index=False)
    for x in models:
        i=x["frame"]; m=x["method"]
        elementary={k:v for k,v in x.items() if not isinstance(v,(list,dict))}
        ownership=owners[METHODS.index(m),i]
        y=obs[i]
        elementary.update(target=y["target"],available=y["available"],utc_ns=y["utc_ns"],detected=y["detected"],
            mass_observed=y["mass"],gaussian_owned=float(np.sum(np.asarray(x["mass"])[np.asarray(x["keep"],bool)])),
            rejected=int(x["requested"]-x["accepted"]),bg_fraction=x["bg_mass"]/y["mass"] if y["mass"] else 0.,
            infeasible=sum(not q["feasible"] for q in x["trials"]),budget=x["stop"]=="budget_limit",
            **{k:dcounts[m,i,k] for k in ("birth","continue","ambiguous_split","ambiguous_merge")})
        if focal is not None and 33<=x["pair"]<=49:
            for k,v in reference_summary(ownership,focal[i]).items():
                elementary[k]=json.dumps(v) if isinstance(v,dict) else v
        for j,(p,a,keep,tid) in enumerate(zip(x["parameters"],x["mass"],x["keep"],x["ids"])):
            objects.append(dict(method=m,frame=i,pair=x["pair"],component=j,
                center=p[0],width=p[1],amplitude=p[2],mass=a,accepted=keep,track=tid,target=y["target"]))
        summaries.append(elementary)
    df=pd.DataFrame(summaries)
    df.to_csv(loc/"model_summary.csv",index=False)
    obj=pd.DataFrame(objects)
    obj.to_csv(loc/"components.csv",index=False)
    tracks=[]
    for (m,k),n in obj.query("track>0").groupby(["method","track"]):
        i,j=n.frame.min(),n.frame.max()
        tracks.append(dict(method=m,track=k,first_pair=d.pairs[i],last_pair=d.pairs[j],
             duration_h=(d.times[j]-d.times[i])/3.6e12,frames=n.frame.nunique(),target_birth=d.target[i],
             target_frames=int(d.target[n.frame.unique()].sum()),ended=j<len(d.pairs)-1))
    tr=pd.DataFrame(tracks)
    tr.to_csv(loc/"tracks.csv",index=False)
    grad=[]
    audit=[]
    all_count=[]
    for x in candidate:
        if x.get("full_diagnostic"):
            all_count.append(x)
            continue
        audit.append({k:v for k,v in x.items() if k.endswith("seconds") or k in ("family","pair","frame","k")})
        grad+= [dict(frame=x["frame"],pair=x["pair"],family=x["family"],k=x["k"],**a) for a in x["optimizer"]]
    pd.DataFrame(grad).to_csv(loc/"optimizer.csv",index=False)
    pd.DataFrame(audit).to_csv(loc/"fit_phases.csv",index=False)
    pd.DataFrame(all_count).to_csv(loc/"full_count.csv",index=False)
    center,window=focus(day,d)
    df[df.pair.isin(window)].to_csv(loc/"focus_models.csv",index=False)
    return df,tr


def model_panel(ax,d,i,x,limit):
    row=x["row"]
    ax.plot(d.pa,d.projection[i],c="black",lw=.8,label="Observed")
    for p,m,g,tid,keep in zip(x["p"],row["mass"],x["g"],row["ids"],row["keep"]):
        c=ref.fig.rgb(np.array([tid]),3)[0]/255. if tid else ("#d38d38" if keep else "#929292")
        ax.plot(d.pa,g,lw=1.,ls="-" if keep else "--",color=c,label=f"{tid or 'unassigned'} M={m:.3g}")
    if row["method"].startswith("F3"):
        ax.axhline(x["b"],color="#a33765",lw=.8,label=f"B={x['b']:.3g}")
    ax.plot(d.pa,x["total"],c="#427da0",label="Published model",lw=1.0)
    ax.set(xlim=(0,360),ylim=(0,limit),xlabel="PA (deg)",ylabel="Absolute PA Sum")
    title=f"{row['method']} | K {row['requested']}→{row['accepted']}"
    if row["stop"]=="unavailable":
        title+=" | QC unavailable"
    elif row["accepted"]==0:
        title+="\n"+("Background only — no Gaussian / no CME track" if row["method"].startswith("F3") else "No accepted Gaussian")
    ax.set_title(title,fontsize=8)
    ax.legend(fontsize=5.5,ncol=2,loc="upper right",framealpha=.88)


def profile_sheet(path,d,i,rd,lims,values,local=False):
    fig,axes=plt.subplots(2,3,figsize=(13,6.6),layout="constrained")
    image=ref.fig.rd_image(rd,i)
    axes[0,0].imshow(image); axes[0,0].set_title("Canonical RD")
    axes[0,1].imshow(ref.fig.patch_overlay(image,d.states[i]==1));axes[0,1].set_title("Detected P04")
    for ax in axes[0,:2]:
        ax.axis("off")
    upper=max(np.nanmax(d.projection[i],initial=0),*(x["total"].max(initial=0) for x in values),1e-12)*1.04 if local else lims["profile"]
    for ax,x in zip(list(axes.flat)[2:],values):
        model_panel(ax,d,i,x,upper)
    fig.suptitle(rd.header(i)+f" | {'local' if local else 'date-fixed'} original scale 0–{upper:.4g}",fontsize=9)
    fig.savefig(path,dpi=89)
    plt.close(fig)


def spatial_sheet(path,d,i,rd,lims,values,radius,log=False):
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    z=values[-1]
    pictures=[d.evidence[i],*(x["q"] for x in values),z["bg"],z["un"],z["effective"]]
    labels=["Original positive RET",*(x["row"]["method"]+" Gaussian-owned" for x in values),
            "F3 background-assigned","F3 unexplained","F3 actual residual competitor"]
    for ax,v,title in zip(axes.flat,pictures,labels):
        a=np.where(d.valid[i],v,np.nan)
        ax.imshow(np.log1p(a) if log else a,origin="lower",aspect="auto",cmap="magma",
            extent=(radius[0],radius[-1],0,360),vmin=0,vmax=np.log1p(lims["spatial"]) if log else lims["spatial"])
        ax.set(title=title,xlabel="Radius (px)",ylabel="PA (deg)")
    fig.suptitle(rd.header(i)+f" | date-shared {'log1p' if log else 'linear'} | raw 0–{lims['spatial']:.4g}",fontsize=9)
    fig.savefig(path,dpi=89)
    plt.close(fig)


def overview(dest,d,grouped,lims):
    tt=mdates.date2num(pd.to_datetime(d.times,utc=True).to_pydatetime())
    cuts=np.r_[0,np.flatnonzero(np.diff(d.times)>4500e9)+1,len(tt)]
    fig,axes=plt.subplots(2,4,figsize=(18,9),layout="constrained")
    picked=grouped["F3-100"]
    fields=[details(d,i,row) for i,row in enumerate(picked)]
    gauss=np.stack([x["total"]-x["b"] for x in fields])
    bg=np.stack([np.full(len(d.pa),x["b"]) for x in fields])
    mask=np.isfinite(d.projection)
    mats=(d.projection,gauss,bg,gauss+bg,np.stack([x["q"].sum(1) for x in fields]),
          np.stack([x["effective"].sum(1) for x in fields]),d.projection,d.projection)
    for ax,arr,title in zip(axes.flat,mats,("PA Sum original","F3 Gaussian-only fit","F3 background B",
                "F3 total reconstruction","F3 Gaussian-owned observed","F3 residual competitor","F3 IDs and K0","F0 IDs")):
        for a,b in zip(cuts[:-1],cuts[1:]):
            ax.pcolormesh(tt[a:b],d.pa,np.where(mask,arr,np.nan)[a:b].T,shading="nearest",
                          cmap="magma",vmin=0,vmax=lims["profile"])
        if "IDs" in title:
            rows=picked if title.startswith("F3") else grouped["F0"]
            for i,x in enumerate(rows):
                for p,tid in zip(x["parameters"],x["ids"]):
                    if tid:
                        ax.scatter(tt[i],p[0],s=9,color=ref.fig.rgb(np.array([tid]),3)[0]/255.)
                if x["accepted"]==0 and x["stop"]!="unavailable":
                    ax.scatter(tt[i],5,marker="x",s=11,color="cyan")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M",tz=mdates.UTC))
        ax.tick_params(axis="x",rotation=20);ax.set(title=title,ylabel="PA (deg)")
    fig.suptitle("Chronological published models | F3 at mass 100 | cyan x: K0")
    fig.savefig(dest/"pa_time.png",dpi=106);plt.close(fig)


def cutoff_plot(dest,df,tr):
    f=df[df.target&df.available]
    colors=("tab:blue","tab:orange","tab:green")
    g,axs=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    for family,color in zip((1,2,3),colors):
        methods=[f"F{family}-{c:g}" for c in GRID]
        counts=[f[f.method==m] for m in methods]
        tt=[tr[(tr.method==m)&(tr.target_frames>0)] for m in methods]
        for ax,vals,title in zip(axs.flat,([x.accepted.mean() for x in counts],
                 [(x.accepted==0).mean() for x in counts],[x.bg_fraction.mean() for x in counts],
                 [x.birth.sum() for x in counts],[(x.frames==1).sum() for x in tt],
                 [x.gaussian_owned.sum() for x in counts]),
                ("Mean accepted K","K0 observation fraction","Mean background fraction",
                 "Provisional births","Single-observation tracks","Gaussian-owned mass")):
            ax.semilogx(GRID,vals,marker="o",label=f"F{family}",c=color)
            ax.set(title=title,xlabel="Absolute owned mass cutoff")
            ax.legend(fontsize=7)
    g.savefig(dest/"cutoff_grid.png",dpi=120);plt.close(g)
    components=pd.read_csv(dest.parent/"components.csv")
    g,ax=plt.subplots(figsize=(10,4),layout="constrained")
    for i,m in enumerate(DISPLAY):
        s=components[(components.method==m)&components.target]
        for keep,col in ((True,"#437ca7"),(False,"#e27933")):
            a=s[s.accepted==keep].mass
            ax.scatter(a.clip(lower=1e-16),np.full(len(a),i)+(.10 if not keep else 0),s=9,c=col,alpha=.6)
    ax.axvline(100,color="black",ls="--")
    ax.set(xscale="log",yticks=range(4),yticklabels=DISPLAY,xlabel="Actual component mass",
           title="Blue accepted / orange rejected post-fit components")
    g.savefig(dest/"component_mass.png",dpi=120);plt.close(g)


def iterations(out,y,pa,rows,title):
    fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout="constrained")
    for obj,ax in zip((2,3),axes):
        z=[x for x in rows if x["family"]==obj and x["k"]==1 and x["trace"]]
        if not z:
            continue
        z=z[0]
        run=min(z["trace"],key=lambda p:p["path"][-1]["r"])["path"]
        ax[0].plot(pa,y,c="black",label="Observed")
        keep=[run[0],run[len(run)//2],run[-1]]
        for r in keep:
            p=r["parameters"]
            ax[0].plot(pa,profiles(p,pa).sum(0)+r["background"],
                       label=f"{r['phase']} {r['iteration']}")
        ax[0].axhline(z["b"],c="gray",ls=":",label="Final B")
        ax[0].set(xlabel="PA (deg)",title=f"F{obj} K1 Gaussian/background path")
        ax[0].legend(fontsize=7)
        ax[1].plot([p["iteration"] for p in run],[p["r"] for p in run],"o-",label="Normalized SSE")
        ax[1].plot([p["iteration"] for p in run],[p["gradient_norm"] for p in run],".-",label="Gradient norm")
        ax[1].set(yscale="symlog",xlabel="L-BFGS-B iteration",title=f"F{obj} objective & gradient")
        ax[1].legend(fontsize=6)
        other=ax[2].twinx()
        ax[2].plot([p["iteration"] for p in run],[p["background"] for p in run],label="B",c="tab:purple")
        other.plot([p["iteration"] for p in run],[p["parameters"][0][1] for p in run],label="Width",c="tab:orange")
        ax[2].set(xlabel="Iteration",ylabel="B",title=f"F{obj} background and width")
        other.set_ylabel("Angular width (deg)")
    fig.suptitle(title+" | callbacks sampled without changing optimizer budget")
    fig.savefig(out,dpi=118);plt.close(fig)


def slot_fields(out,d,i,values,radius,lims,rd):
    look=[("Original",d.evidence[i])]
    for x in (values[0],values[-1]):
        for j,(w,k,tid) in enumerate(zip(x["w"],x["row"]["keep"],x["row"]["ids"])):
            look.append((f"{x['row']['method']} slot {j} ID {tid} | {'kept' if k else 'rejected'}",
                          w[:,None]*d.evidence[i]))
    look.extend((("F3 background",values[-1]["bg"]),("F3 unexplained",values[-1]["un"])))
    fig,axes=plt.subplots((len(look)+3)//4,4,figsize=(14,3*((len(look)+3)//4)),squeeze=False,layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax,(key,a) in zip(axes.flat,look):
        ax.imshow(np.where(d.valid[i],a,np.nan),origin="lower",aspect="auto",cmap="magma",
                  extent=(radius[0],radius[-1],0,360),vmin=0,vmax=lims["spatial"])
        ax.set_title(key,fontsize=8)
    fig.suptitle(rd.header(i)+" | component O2 fields on shared absolute scale")
    fig.savefig(out,dpi=104);plt.close(fig)


def owner_card(path,d,i,rd,owners,values):
    image=ref.fig.rd_image(rd,i)
    det=d.states[i]==1
    panels=[ref.fig.panel(Image.fromarray(image),"Canonical RD"),
            ref.fig.panel(ref.fig.patch_overlay(image,det),"Detected P04")]
    for j,(m,x) in enumerate(zip(DISPLAY,values)):
        row=x["row"]
        label=f"{m} | K={row['accepted']} | P04={row['assigned']}"
        if m.startswith("F3") and not row["accepted"] and row["stop"]!="unavailable":
            label="F3 Background only | no CME track"
        panels.append(ref.d19.d18.view_patch(image,det,owners[METHODS.index(m),i],3,label))
    ref.fig.canvas(panels,rd.header(i),3).save(path,compress_level=2)


def contact_sheet(loc,day,topic,indices,d):
    if day!="20240503":
        return
    dest=loc/"animations"/topic/"frames"
    w,h=480,255
    canvas=Image.new("RGB",(w*3,h*((len(indices)+2)//3)),(20,23,29))
    for j,i in enumerate(indices):
        path=dest/f"Pair{d.pairs[i]:03d}.png"
        if path.exists():
            with Image.open(path) as f:
                canvas.paste(ImageOps.contain(f.convert("RGB"),(w,h)),(j%3*w,j//3*h))
    canvas.save(loc/"figures"/f"focus_window_{topic}.png")


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,_,radius,_,*_=prior.load(day)
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(base.D22,day)
    primary=np.flatnonzero(d.target)
    np.testing.assert_array_equal(primary,ref.d21.target_indices(saved.subset))
    rows=records(loc/"models.jsonl.gz")
    candidate=records(loc/"candidates.jsonl.gz")
    dec=records(loc/"decisions.jsonl.gz")
    with np.load(loc/"online.npz") as f:
        owners=f["owners"]
    df,tr=summarize(loc,day,d,rows,candidate,owners,dec)
    grouped={m:[] for m in METHODS}
    for x in rows:
        grouped[x["method"]].append(x)
    limits=dict(profile=max(np.nanmax(d.projection[primary],initial=0),1e-12)*1.05,
                spatial=max(float(d.evidence[primary].max()),1e-12),linear_vmin=0.,log_transform="log1p")
    # Fix the same PA scale for comparison even when one reconstruction exceeds observations.
    for m in DISPLAY:
        for i in primary:
            ztemp=details(d,i,grouped[m][i])["total"].max(initial=0)
            limits["profile"]=max(limits["profile"],1.025*ztemp)
    (loc/"visualization_scales.json").write_text(json.dumps(limits,indent=2)+"\n")
    dest=loc/"figures"
    dest.mkdir()
    overview(dest,d,grouped,limits)
    cutoff_plot(dest,df,tr)
    center,window=focus(day,d)
    trace=[x for x in candidate if x.get("frame")==center and not x.get("full_diagnostic")]
    iterations(dest/"optimization.png",d.projection[center],d.pa,trace,rd.header(center))
    focal=set((33,36,49)) if day=="20101212" else {int(d.pairs[center])}
    for i,pair in enumerate(d.pairs):
        if pair in focal:
            val=[details(d,i,grouped[m][i]) for m in DISPLAY]
            profile_sheet(dest/f"Pair{pair:03d}_local.png",d,i,rd,limits,val,True)
            spatial_sheet(dest/f"Pair{pair:03d}_log.png",d,i,rd,limits,val,radius,True)
            if day=="20240510":
                slot_fields(dest/f"Pair{pair:03d}_components.png",d,i,val,radius,limits,rd)
    for topic in TOPICS:
        host=loc/"animations"/topic
        frames=host/"frames"
        frames.mkdir(parents=True)
        files=[]
        for i in primary:
            p=frames/f"Pair{d.pairs[i]:03d}.png"
            val=[details(d,i,grouped[m][i]) for m in DISPLAY]
            if topic=="profiles":
                profile_sheet(p,d,i,rd,limits,val)
            elif topic=="spatial":
                spatial_sheet(p,d,i,rd,limits,val,radius)
            else:
                owner_card(p,d,i,rd,owners,val)
            files.append(p)
        ref.frames_export(host,files,primary,rd,z,saved)
        meta=json.loads((host/"export.json").read_text())
        meta["background"]="current-frame F0–F3 causal models, archived F0 input"
        (host/"export.json").write_text(json.dumps(meta,indent=2)+"\n")
        contact_sheet(loc,day,topic,np.flatnonzero(np.isin(d.pairs,list(window))),d)
    (loc/"visualization_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick))+"\n")


def synthetic_plot(root):
    dest=root/"synthetic"
    u=[]
    for f in (2,3):
        x=json.loads((dest/f"flat_structured_F{f}_trace.json").read_text())
        u.extend(dict(family=f,**r) for r in x["candidates"])
    iterations(dest/"flat_optimizer.png",np.array(x["y"]),np.array(x["pa"]),u,"Nearly flat structured profile")
    a=pd.read_csv(dest/"controls.csv").query("kind=='ideal' and mode=='F3' and cut==100")
    g,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for case in ("flat","flat_structured","flat_annulus","flat_diffuse","partial_annulus","broad_strong","narrow_on_background"):
        q=a[a.case==case].sort_values("scale")
        ax[0].semilogx(q.scale,q.k,"o-",label=case)
        ax[1].semilogx(q.scale,q.bg_frac,"o-",label=case)
    for x,y in zip(ax,("Selected K","Background-assigned fraction")):
        x.set(xlabel="Absolute input scale",ylabel=y);x.legend(fontsize=7)
    g.savefig(dest/"background_controls.png",dpi=122);plt.close(g)


def verify(root):
    rows=[]
    for day,n in zip(DAYS,(33,43,43)):
        loc=root/day
        d,_,_,_,*_=prior.load(day)
        target=np.flatnonzero(d.target)
        assert n==len(target)
        truth=pd.read_csv(loc/"causality.csv")
        assert len(truth)==3 and truth.exact.all()
        for name,sha in json.loads((loc/"inputs.json").read_text()).items():
            assert raw.sha(Path(name))==sha
        with np.load(loc/"online.npz") as f,np.load(D28/day/"online.npz") as old:
            np.testing.assert_array_equal(f["pairs"],d.pairs)
            np.testing.assert_array_equal(f["utc"],d.times)
            np.testing.assert_array_equal(f["owners"][0],old["E1-V0"])
            np.testing.assert_array_equal(f["ids"][0],old["ids"][:,list(old["methods"]).index("E1-V0")])
            assert not f["owners"][:,~d.accepted].any()
            assert not np.any((f["owners"]>0)&(d.states[None]!=1))
        for x in records(loc/"models.jsonl.gz"):
            if x["stop"]=="unavailable":
                continue
            m=x["method"]
            if m.startswith(("F2-","F3-")):
                assert x["requested"]==x["accepted"]==x["active"]
                assert all(z>=float(m.split("-")[1]) for z in x["mass"])
            if x["accepted"]==0:
                assert not any(x["ids"]) and x["assigned"]==0
        for topic in TOPICS:
            host=loc/"animations"/topic
            z=pd.read_csv(host/"target_manifest.csv")
            np.testing.assert_array_equal(z.pair,d.pairs[target])
            np.testing.assert_array_equal(pd.to_datetime(z.utc,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),
                                          d.times[target])
            with Image.open(host/"tracking.gif") as im,ZipFile(host/"tracking.zip") as f:
                assert im.n_frames==n and f.namelist()==z.filename.tolist() and f.testzip() is None
                assert all(f.read(x)==(host/"frames"/x).read_bytes() for x in f.namelist())
            rows.append(dict(date=day,topic=topic,qc=int((~d.accepted[target]).sum()),
                             **json.loads((host/"export.json").read_text())))
    pd.DataFrame(rows).to_csv(root/"verified_exports.csv",index=False)
    files=sorted(f for f in root.rglob("*") if f.is_file())
    with (root/"artifacts.sha256").open("x") as f:
        for x in files:
            f.write(f"{raw.sha(x)}  {x.relative_to(root)}\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("review","verify","synthetic","synthetic_plot"))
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
            from experiments.ret_tracking.d29_synthetic import run
            run(root/"synthetic")
        synthetic_plot(root)


if __name__=="__main__":
    main()
