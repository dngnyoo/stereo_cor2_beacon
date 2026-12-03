"""Canonical RD and mode-specific diagnostics for D37 chronological exports."""
import argparse
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d31_review import contours,rd_panel
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d33_review import ray
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d37 import ARCHIVE,INPUTS,OUT,MODES

TOPICS=("ownership","association","raw_vs_s2","persistent_model","lifecycle",
        "main_cme_continuity","upper_left_continuity","gaussian_input_comparison")


def read(root,day,group):
    loc=root/day/group
    models=[r["model"] for r in records(ARCHIVE/day/"fitting/models.jsonl.gz") if r["mode"]==INPUTS[group]]
    # Store small render-relevant rows only after reading each branch.
    logs={(r["mode"],r["frame"]):dict(objects=r["objects"],trials=r["trials"],states=r["states"],
            expired=r["expired"]) for r in records(loc/"decisions.jsonl.gz")}
    with np.load(loc/"ownership.npz") as f:
        masks={m:(f["online"][i],f["pending"][i],f["delayed"][i]) for i,m in enumerate(f["methods"])}
    return models,logs,masks


def render(root,day):
    d,rad,_,_,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(d29.base.D22,day)
    inds=np.flatnonzero(d.target)
    assert len(inds)==(33 if day=="20101212" else 43)
    if day=="20240510":
        assert int((~d.accepted[inds]).sum())==12
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    scale=float(d.evidence[inds].max()) or 1.
    branches={g:read(root,day,g) for g in (INPUTS if day=="20101212" else ("G0",))}
    out=root/day/"figures"
    out.mkdir()

    def draw(topic,i,path):
        fig,axes=plt.subplots(2,2,figsize=(9.6,7),layout="constrained")
        bg=ref.fig.rd_image(rd,i)
        area=sampler.support(d.valid[i],rd.valid[i])
        chosen=[("G0",m) for m in MODES] if topic!="gaussian_input_comparison" else [
            ("G0","T0"),("G0","T1"),("G1","T1"),("G2","T1")]
        for ax,(g,m) in zip(axes.flat,chosen):
            models,logs,masks=branches[g]
            r=logs[m,i]
            s,p,t=[a[i] for a in masks[m]]
            title=f"{g} / {m} · online {np.count_nonzero(s)} P04"
            if topic=="raw_vs_s2":
                for a in r["trials"]:
                    style="o" if a["eligible"] else "x"
                    winner=a.get("accepted") is not None
                    ax.scatter(a["s2"],a["absolute"],marker=style,color="green" if winner else "grey",s=21)
                    if winner or a["absolute"]>0 and a["angular_fraction"]>=.1 and a["s2"]<.025:
                        ax.annotate(f"T{a['track']}/G{a['component']}",(a["s2"],a["absolute"]),fontsize=6)
                ax.axvline(.025,c="red",ls=":",lw=.8)
                ax.set(title=title,xlabel="Normalized S2 (diagnostic)",ylabel="Absolute Q corridor")
            elif topic=="persistent_model":
                ax.axis("off")
                lines=[title]
                for a in r["trials"]:
                    if a.get("accepted") is None:
                        continue
                    old,new=a["old"],a["accepted"]
                    lines.append(f"T{a['track']}/G{a['component']}: {old['pa']:.0f}° → {new['pa']:.0f}°, "
                                 f"{old['velocity']:.0f} → {new['velocity']:.0f} km/s · {a['reason']}")
                    support=a.get("new_support") if a["reason"]=="refined" else a["old_support"]
                    if support:
                        a0=a["old_support"][-1]["predicted_radius"]
                        a1=support[-1]["predicted_radius"]
                        lines.append(f"   Predicted current radius {a0:.1f} → {a1:.1f} px")
                ax.text(.01,.98,"\n".join(lines),va="top",transform=ax.transAxes,fontsize=8)
            else:
                if topic=="lifecycle":
                    own=t
                    title+=f" · delayed {np.count_nonzero(t)}"
                else:
                    own=s
                rd_panel(ax,overlay(bg,own,np.where(own>0,0,p))[::-1],title)
                if topic in ("association","main_cme_continuity","upper_left_continuity","gaussian_input_comparison"):
                    _,_,_,f=frame_at(d,i,models[i])
                    contours(ax,np.where(area,sampler.sample(f.q),np.nan),r["objects"],scale,rad,rd.geometry)
                if topic in ("main_cme_continuity","upper_left_continuity"):
                    for angle in ((90,150) if topic=="main_cme_continuity" else (20,80)):
                        ray(ax,angle,rad,rd.geometry,"yellow","--")
        fig.suptitle(rd.header(i)+( " · delayed reconstruction + pending" if topic=="lifecycle" else ""))
        fig.savefig(path,dpi=86)
        plt.close(fig)

    for topic in TOPICS if day=="20101212" else TOPICS[:5]:
        loc=root/day/"animations"/topic
        frames=loc/"frames"
        frames.mkdir(parents=True)
        paths=[]
        for i in inds:
            path=frames/f"Pair{d.pairs[i]:03d}.png"
            draw(topic,i,path)
            paths.append(path)
        ref.frames_export(loc,paths,inds,rd,z,saved)
        with ZipFile(loc/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in paths)
        sheet=Image.new("RGB",(1150,166*((len(paths)+4)//5)), "white")
        for j,p in enumerate(paths):
            with Image.open(p) as img:
                sheet.paste(img.resize((230,166)).convert("RGB"),(230*(j%5),166*(j//5)))
        sheet.save(loc/"contact_sheet.png")
        print(day,topic,flush=True)
    if day=="20101212":
        for pair in (37,38,39,40,41,42,43,44):
            i=int(np.flatnonzero(d.pairs==pair)[0])
            for topic in ("association","raw_vs_s2","persistent_model"):
                draw(topic,i,out/f"Pair{pair:03d}_{topic}.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    render(OUT/a.run_id,a.date)
