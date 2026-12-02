"""Canonical RD and state-aware views of initial-evidence policies."""
import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

from experiments.ret_tracking.d31_review import ref,rgba,rd_panel,polar,contours,colors,LEVELS
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.run_d31 import frame_at,write
from experiments.ret_tracking.d32_initial import OUT,STATIC,POLICIES,FIELDS,splice,d29,records
from experiments.ret_tracking.run_d32 import FOCUS

TOPICS=("initial_evidence","gaussian_rd","ownership","ridge_tracking")
PENDING_ALPHA=.40
CONFIRMED_ALPHA=.55


def overlay(image,science,pending,*,alpha=PENDING_ALPHA,display=True):
    result=image.copy()
    pending=np.where((science==0)&display,pending,0)
    for grid,opacity,temporary in ((pending,alpha,True),(science,CONFIRMED_ALPHA,False)):
        g=np.repeat(np.repeat(grid,4,axis=0),4,axis=1)[::-1]
        mask=g>0
        color=rgba(g[mask],temporary)
        result[mask]=np.rint((1-opacity)*result[mask]+opacity*255*color).astype(np.uint8)
    out=Image.fromarray(result)
    draw=ImageDraw.Draw(out)
    for r,c in zip(*np.nonzero(pending)):
        k=pending[r,c]
        color=tuple(np.rint(255*rgba(k,False)).astype(int))
        draw.rectangle((4*c,252-4*r,4*c+3,255-4*r),outline=color,width=1)
    return np.asarray(out)


def support_label(row):
    return f"K={row.gaussians} · P={row.pending_p04} · C={row.assigned}"


def panel_frame(outfile,topic,f,i,rd,images,variants,steps,fit,arch,table,stats,polar_input,rad,rsun,
                science,pending,sampler,scale,profile_scale,log=False):
    u=table.iloc[i]
    label="INITIAL APPEARANCE · velocity unidentifiable" if u["first"] else "Maximum-static RET"
    title=(f"{rd.header(i)} | {label} | RD interval {u.rd_interval_min:.2f} min"
           f" | RD gap {u.rd_gap_min:.2f} min | segment {u.segment} | RET history {u.history}")
    panels={}
    for b,d in variants.items():
        x,k,_,frame=frame_at(d,i,fit[b][i])
        panels[b]=(x,k,frame,np.where(sampler.support(d.valid[i],rd.valid[i]),sampler.sample(frame.q),np.nan))
    if topic=="initial_evidence":
        fig,ax=plt.subplots(2,5,figsize=(16.7,7.2),layout="constrained")
        a=list(ax.flat)
        rd_panel(a[0],images[i][::-1],"Canonical signed RD")
        mask=arch["B0"]["publication_valid"][i]
        fields=(np.where(mask,polar_input[i].T,np.nan),arch["B0"]["outward"][i],arch["B0"]["static"][i],
                *(d.evidence[i] for d in variants.values()))
        names=("Positive ST0 input","Outward at S0 winner","Maximum Static at S0 winner","B0","B1","B2")
        for k,(ax0,z,n) in enumerate(zip(a[1:],fields,names)):
            z=np.where(mask,z,np.nan)
            polar(ax0,np.log1p(z) if log else z,rad,n,np.log1p(scale) if log else scale)
        for b,d in variants.items():
            a[7].plot(d.pa,d.projection[i],label=b)
            x,k,_,_=panels[b]
            a[8].plot(d.pa,x["g"].sum(0)+x["b"],label=f"{b} B={x['b']:.2g}")
        for j,name in ((7,"Observed PA Sum"),(8,"F3 background and fitted total")):
            a[j].set(title=name,xlabel="PA (deg)",ylim=(0,profile_scale) if not log else None)
            a[j].legend(fontsize=7)
        idx="B2"
        pic=overlay(images[i],science[idx][i],pending[idx][i])
        rd_panel(a[9],pic[::-1],f"{idx} P04 and Q | {support_label(stats[idx].loc[i])}")
        contours(a[9],panels[idx][3],steps[idx][i]["objects"],scale,rad,rd.geometry)
    elif topic in ("ownership","gaussian_rd"):
        fig,ax=plt.subplots(2,3,figsize=(12,7),layout="constrained")
        for j,(b,d) in enumerate(variants.items()):
            img=overlay(images[i],science[b][i],pending[b][i])
            rd_panel(ax[0,j],img[::-1],f"{b} · {support_label(stats[b].loc[i])}")
            if topic=="ownership":
                rd_panel(ax[1,j],np.asarray(ref.fig.patch_overlay(images[i],d.states[i]==1))[::-1],"Original D4 P04 footprints")
            else:
                rd_panel(ax[1,j],img[::-1],"Pending dashed, confirmed solid")
                _,_,_,cart=panels[b]
                contours(ax[1,j],cart,steps[b][i]["objects"],scale,rad,rd.geometry)
    else:
        fig,ax=plt.subplots(2,3,figsize=(13,7),layout="constrained")
        for j,b in enumerate(variants):
            image=overlay(images[i],science[b][i],pending[b][i])
            rd_panel(ax[0,j],image[::-1],f"{b} · {support_label(stats[b].loc[i])}")
            for o in steps[b][i]["objects"]:
                h=o.get("fit")
                if not h:
                    continue
                ws=h["support"]
                dt=(np.array([w["utc"] for w in ws])-int(u.utc))/6e10
                rr=h["radius"]+kms_to_px_per_sec(h["velocity"],rsun)*dt*60
                col,style,n=colors(o)
                ax[1,j].plot(dt,rr,ls=style,c=col,marker="o",ms=3,label=f"{n} · {h['velocity']:g} km/s")
                if "first" in table:
                    sel=[k for k,w in enumerate(ws) if table.iloc[w["frame"]]["first"]]
                    ax[1,j].scatter(dt[sel],rr[sel],facecolors="none",edgecolors=[col],s=80)
            ax[1,j].set(title="Causal supporting UTCs · ring = segment start",xlabel="Minutes from now",ylabel="Radius (px)",
                        xlim=(-360,5),ylim=(rad[0],rad[-1]))
            if ax[1,j].get_legend_handles_labels()[0]:
                ax[1,j].legend(fontsize=7)
    fig.suptitle(title+(" | log1p" if log else ""),fontsize=10)
    fig.savefig(outfile,dpi=78)
    plt.close(fig)


def review(root,day):
    tick=perf_counter()
    loc=root/day
    d,_,rad,rsun,*_=d29.prior.load(day)
    rd=ref.d19.d18.Inputs(day)
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    z,_,saved,_=ref.read(d29.base.D22,day)
    primary=np.flatnonzero(d.target)
    table=pd.read_csv(loc/"rd_timetable.csv")
    first=table["first"].to_numpy(bool)
    arch={}
    for b,s in POLICIES.items():
        with np.load(STATIC/"v01"/day/s/"evidence.npz") as a:
            arch[b]={k:a[k] for k in FIELDS}
    variant={b:splice(d,arch["B0"],a,first) if b!="B0" else d for b,a in arch.items()}
    rows=records(loc/"fits.jsonl.gz")
    fit={b:[r["model"] for r in rows if r["policy"]==b and r["cut"]==100] for b in variant}
    log={b:records(loc/f"{b}-100-M4_decisions.jsonl.gz") for b in variant}
    stats=pd.read_csv(loc/"frames.csv")
    frame={b:stats[stats["mode"]==f"{b}-100-M4"].set_index("frame") for b in variant}
    with np.load(loc/"ownership.npz") as a:
        keys=list(a["methods"])
        sc={b:a["online"][keys.index(f"{b}-100-M4")] for b in variant}
        pe={b:a["pending"][keys.index(f"{b}-100-M4")] for b in variant}
    images=[ref.fig.rd_image(rd,i) for i in range(len(d.times))]
    with np.load(d29.base.D22/day/"inputs.npz") as a:
        positive=a["polar"][0]
    scale=max(float(np.nanmax(arch["B0"]["outward"][primary])),float(np.nanmax(arch["B0"]["static"][primary])),
              max(float(x.evidence[primary].max()) for x in variant.values()),1e-10)
    profile=max(float(np.nanmax(x.projection[primary])) for x in variant.values())*1.20
    args=(d,rd,images,variant,log,fit,arch,table,frame,positive,rad,rsun,sc,pe,sampler,scale,profile)
    def draw(out,topic,i,lg=False):
        panel_frame(out,topic,args[0],i,*args[1:],log=lg)
    exports=[]
    for topic in TOPICS:
        folder=loc/"animations"/topic
        (folder/"frames").mkdir(parents=True)
        paths=[]
        for i in primary:
            p=folder/"frames"/f"Pair{d.pairs[i]:03d}.png"
            draw(p,topic,i)
            paths.append(p)
        ref.frames_export(folder,paths,primary,rd,z,saved)
        q=folder/"export.json"
        meta=json.loads(q.read_text())
        meta["background"]="causal online. pending diagnostic only"
        q.write_text(json.dumps(meta,indent=2))
        with ZipFile(folder/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in paths)
        exports.append(dict(date=day,topic=topic,frames=len(primary),qc=int((~d.accepted[primary]).sum())))
    figs=loc/"figures"
    figs.mkdir()
    for i,pair in enumerate(d.pairs):
        if first[i] or day=="20101212" and pair in FOCUS:
            draw(figs/f"Pair{pair:03d}_audit.png","initial_evidence",i)
            draw(figs/f"Pair{pair:03d}_log.png","initial_evidence",i,True)
    write(loc/"verified_exports.csv",exports)
    (loc/"visualization_config.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,pending_alpha=PENDING_ALPHA,
        confirmed_alpha=CONFIRMED_ALPHA,scale=scale,profile_scale=profile,levels=[scale*k for k in LEVELS])))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--date",choices=d29.DAYS,required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    review(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
