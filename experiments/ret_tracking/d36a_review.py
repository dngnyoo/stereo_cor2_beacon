"""Render immutable D36 decisions and independent D36-A lifecycle annotations."""
import argparse
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d31_review import contours, polar, rd_panel
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d33_review import ray
from experiments.ret_tracking.d35_review import profile
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d36a import DAY, OUT, SOURCE

TOPICS=("association_lifecycle","online_delayed_comparison","front_patch_comparison",
        "track10_audit","fitting_failure_audit")


def export(out,paths,chrono=None):
    if chrono is not None:
        inds,rd,z,saved=chrono
        assert len(paths)==33
        ref.frames_export(out,paths,inds,rd,z,saved)
        name="tracking"
    else:
        name="steps"
        ref.fig.export(paths,out,name)
    with Image.open(out/f"{name}.gif") as im,ZipFile(out/f"{name}.zip") as archive:
        assert im.n_frames==len(paths) and archive.namelist()==[p.name for p in paths]
        assert archive.testzip() is None and all(archive.read(p.name)==p.read_bytes() for p in paths)


def render(root):
    d,rad,_,_,_=load(DAY,"B2-100")
    rd=ref.d19.d18.Inputs(DAY)
    z,_,saved,_=ref.read(d29.base.D22,DAY)
    loc=SOURCE/DAY
    models={(a["mode"],a["frame"]):a["model"] for a in records(loc/"fitting/models.jsonl.gz")}
    ans={(a["mode"],a["frame"]):a for a in records(loc/"tracking/decisions.jsonl.gz")}
    hist={(a["mode"],a["pair"]):a for a in records(loc/"fitting/search.jsonl.gz")}
    lifecycle=pd.read_csv(root/"track10_lifecycle.csv").set_index("pair")
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    with np.load(loc/"tracking/ownership.npz") as f:
        masks={m:(f["online"][j],f["pending"][j],f["delayed"][j]) for j,m in enumerate(f["methods"])}
    inds=np.flatnonzero(d.target)
    scale=float(d.evidence[inds].max()) or 1.
    figs=root/"figures"
    figs.mkdir()

    def draw(topic,i,dest):
        pair=int(d.pairs[i])
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
        a,b,c,e=axes.flat
        bg=ref.fig.rd_image(rd,i)
        mode="E7"
        x,k,_,f=frame_at(d,i,models[mode,i])
        trace=ans[mode,i]
        s,p,t=[v[i] for v in masks[mode]]
        support=sampler.support(d.valid[i],rd.valid[i])
        if topic=="fitting_failure_audit":
            for ax,m in zip(axes.flat,("O0","E3","E5","E7")):
                q,keep,_,_=frame_at(d,i,models[m,i])
                profile(ax,d.pa,d.projection[i],q,keep,f"{m.replace('O0','E0')} · K={keep.sum()} · R={models[m,i]['r']:.4f}")
        elif topic=="online_delayed_comparison":
            rd_panel(a,bg[::-1],"Canonical RD")
            rd_panel(b,overlay(bg,s,p)[::-1],"Online scientific + pending")
            rd_panel(c,overlay(bg,t,np.zeros_like(t))[::-1],"Delayed scientific")
            e.axis("off")
            e.text(.02,.95,"E7 witnesses are selected at birth\n\n"+
                   "\n".join(f"Gaussian {o['component']} · {o['state']} · "
                             f"T{o['track']} · pending label {o['group']}" for o in trace["objects"]),
                   va="top",transform=e.transAxes,fontsize=8)
        elif topic=="front_patch_comparison":
            rd_panel(a,bg[::-1],"Canonical RD + Gaussian-owned Q contours")
            contours(a,np.where(support,sampler.sample(f.q),np.nan),trace["objects"],scale,rad,rd.geometry)
            rd_panel(b, overlay(bg,np.zeros_like(s),np.where(d.states[i]==1,1,0))[::-1],"Current detected P04")
            polar(c,np.where(d.valid[i],d.evidence[i],np.nan),rad,"Accumulated positive RET",scale)
            sector=(d.pa>=90)&(d.pa<=150)
            e.plot(rad,d.evidence[i,sector].sum(0),c="black",label="RET · PA90–150°")
            for j,v in enumerate(f.q):
                e.plot(rad,v[sector].sum(0),label=f"Q{j}")
            e.set(xlabel="Native radius (px)",ylabel="PA sum")
            e2=e.twinx()
            select=(d.states[i]==1)&(rd.geometry.patch_pa>=90)&(rd.geometry.patch_pa<=150)
            e2.hist(rd.geometry.patch_rad[select],bins=rad,alpha=.18,color="grey")
            e2.set_ylabel("P04 centers")
            e.legend(fontsize=7)
        else:
            rd_panel(a,bg[::-1],"Gaussian association · contours are Q")
            contours(a,np.where(support,sampler.sample(f.q),np.nan),trace["objects"],scale,rad,rd.geometry)
            for q in f.params:
                ray(a,q[0],rad,rd.geometry,"cyan",":")
            rd_panel(b,overlay(bg,s,p)[::-1],f"Scientific {np.count_nonzero(s)} · pending {np.count_nonzero(p)} P04")
            profile(c,d.pa,d.projection[i],x,k,"E7 current Gaussian fit")
            e.axis("off")
            row=lifecycle.loc[pair] if pair in lifecycle.index else None
            lines=[] if row is None else [f"T10 lifecycle: {row.lifecycle_after}",
                  f"Last accepted association: {row.last_association_utc}",
                  f"Selected slot: {row.selected_slot if row.associated else '—'}",
                  f"Decision: {row.reason}",f"Online / delayed T10 P04: {row.science} / {row.delayed}"]
            if topic=="association_lifecycle":
                lines.extend(f"T{o['track']} · slot {o['component']} · {o['state']} · "
                             f"group {o['group']}" for o in trace["objects"])
            e.text(.02,.95,"\n".join(lines) or "T10 has no active lifecycle at this observation.",
                   va="top",transform=e.transAxes,fontsize=8)
        fig.suptitle(rd.header(i))
        fig.savefig(dest,dpi=92)
        plt.close(fig)

    for topic in TOPICS:
        out=root/"animations"/topic
        frames=out/"frames"
        frames.mkdir(parents=True)
        paths=[]
        for i in inds:
            path=frames/f"Pair{d.pairs[i]:03d}.png"
            draw(topic,i,path)
            paths.append(path)
        export(out,paths,(inds,rd,z,saved))
        sheet=Image.new("RGB",(1150,7*161),"white")
        for j,p in enumerate(paths):
            with Image.open(p) as im:
                sheet.paste(im.resize((230,161)).convert("RGB"),(230*(j%5),161*(j//5)))
        sheet.save(out/"contact_sheet.png")
    for pair,topic in {33:"online_delayed_comparison",34:"online_delayed_comparison",
                       38:"front_patch_comparison",39:"track10_audit",40:"fitting_failure_audit",
                       41:"track10_audit",43:"track10_audit"}.items():
        i=int(np.flatnonzero(d.pairs==pair)[0])
        draw(topic,i,figs/f"Pair{pair:03d}_dashboard.png")
    for pair in (39,40,41):
        out=root/"steps"/f"Pair{pair:03d}"
        out.mkdir(parents=True)
        h=hist["E7",pair]
        paths=[]
        for step in h["history"]:
            fig,(a,b)=plt.subplots(2,1,figsize=(9,5),layout="constrained")
            a.plot(d.pa,d.projection[h["frame"]],label="Observed")
            a.axhline(step["background"],c="grey",ls=":",label="Background")
            a.legend()
            b.plot(d.pa,step["residual"],label="Signed residual")
            b.fill_between(d.pa,0,1,where=~np.asarray(step["available"],bool),
                           transform=b.get_xaxis_transform(),alpha=.17)
            for attempt in h["attempts"]:
                if attempt["k"]==step["k"]+1:
                    b.axvline(attempt["seed"],lw=.65,c="green" if attempt.get("selected") else "red",alpha=.4)
            b.set(xlabel="PA (deg)",title="Next attempted seeds · green accepted")
            fig.suptitle(f"Pair {pair:03} · E7 fitting step · K={step['k']} (within observation)")
            path=out/f"step_{step['k']:02d}.png"
            fig.savefig(path,dpi=100)
            plt.close(fig)
            paths.append(path)
        export(out,paths)
    fig,ax=plt.subplots(figsize=(11,4),layout="constrained")
    ax.step(lifecycle.index,lifecycle.science,where="mid",label="Online T10 patches")
    ax.step(lifecycle.index,lifecycle.delayed,where="mid",label="Delayed T10 patches")
    ax.scatter(lifecycle.index[lifecycle.associated],np.zeros(lifecycle.associated.sum()),
               marker="|",s=180,label="Accepted Gaussian association")
    ax.set(xlabel="RET Pair",ylabel="P04 count",title="E7 Track 10 lifecycle")
    ax.legend()
    fig.savefig(figs/"Track10_timeline.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="v01")
    render(OUT/parser.parse_args().run_id)
