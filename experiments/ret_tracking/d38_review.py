"""Canonical tracking, radial support, adaptive-line and signed RD exports."""
import argparse
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d31_review import contours,polar,rd_panel
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.d33_model import frames_witness
from experiments.ret_tracking.d33_review import ray
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d38_relative import MODES,native_corridors
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d38 import ARCHIVE,OUT

TOPICS=("maximum_relative_tracking","radial_support","lifecycle","adaptive_continuation",
        "polarity_bridge","main_cme_continuity","upper_left_continuity")


def render(root,day):
    loc=root/day
    rd=ref.d19.d18.Inputs(day)
    d,rad,rsun,_,_=load(day,"B2-100")
    z,_,saved,_=ref.read(d29.base.D22,day)
    inds=np.flatnonzero(d.target)
    assert len(inds)==(33 if day=="20101212" else 43)
    assert day!="20240510" or int((~d.accepted[inds]).sum())==12
    models=[r["model"] for r in records(ARCHIVE/day/"fitting/models.jsonl.gz") if r["mode"]=="O0"]
    ans={(a["mode"],a["frame"]):{k:a[k] for k in ("trials","objects","states","expired")}
         for a in records(loc/"G0/decisions.jsonl.gz")}
    with np.load(loc/"G0/ownership.npz") as f:
        masks={m:(f["online"][j],f["pending"][j],f["delayed"][j]) for j,m in enumerate(f["methods"])}
    with np.load(loc/"bridge/signed_bridge.npz") as f:
        signed=f["signed"]
        bridge=f["bridge_rate"]
    meta=pd.read_csv(loc/"bridge/shared_rd_observations.csv")
    sampler=PatchSampling(rd.rd.shape[1:],rd.geometry.sx,rd.geometry.sy,rad)
    scale=float(d.evidence[inds].max()) or 1.
    rd_scale=float(np.nanpercentile(np.abs(signed[inds]),99.5)) or 1.

    def save(topic,i,path):
        bg=ref.fig.rd_image(rd,i)
        _,_,_,f=frame_at(d,i,models[i])
        pair=int(d.pairs[i])
        fig,axes=plt.subplots(2,3 if topic=="maximum_relative_tracking" else 2,
                              figsize=(11,7),layout="constrained")
        axes=list(axes.flat)
        if topic=="polarity_bridge":
            reason=meta.status.iloc[i]
            if reason=="available":
                e0=np.maximum(signed[i-1],0)
                e1=np.maximum(-signed[i],0)
                e2=np.maximum(signed[i],0)
                for a,e,name in zip(axes,(e0,e1,bridge[i],e2),
                    ("Previous positive (DN/s)","Current negative magnitude (DN/s)",
                     "Same-location bridge (DN/s)","Current positive (DN/s)")):
                    polar(a,e,rad,name,rd_scale)
            else:
                rd_panel(axes[0],bg[::-1],"Current canonical RD")
                for a in axes[1:]:
                    a.axis("off")
                axes[1].text(.03,.8,f"Bridge unavailable · {reason}",transform=axes[1].transAxes)
        elif topic=="radial_support":
            native=[native_corridors(w) for w in frames_witness(f,d.pa)]
            for a,m in zip(axes,("M0","M2","M4","M5")):
                trials=ans[m,i]["trials"]
                r=max(trials,key=lambda t:t["absolute"],default=None)
                if r is not None:
                    angle=int(np.argmin(abs((d.pa-r["old"]["pa"]+180)%360-180)))
                    y=native[r["component"]][angle]
                    a.plot(rad,y,color="black",label="Observed Q corridor")
                    a.axvline(r["predicted_px"],color="orange",ls="--",label="Predicted radius")
                    for frac in (.25,.5,.75):
                        a.axhline(frac*y.max(),lw=.6,ls=":",color="steelblue")
                    a.set(title=f"{m} · T{r['track']} / G{r['component']} · {r['reason']}",
                          xlabel="Native radius (px)",ylabel="Raw corridor")
                    a.legend(fontsize=7)
                else:
                    a.set_title(f"{m} · no active candidate")
        elif topic=="adaptive_continuation":
            for a,m in zip(axes,("M0","M4","M6-A","M6-B")):
                trials=ans[m,i]["trials"]
                chosen=[t for t in trials if t["accepted"] is not None or (t.get("adaptive") or {}).get("proposed")]
                for j,t in enumerate(chosen[:6]):
                    adapt=t.get("adaptive")
                    end=t["accepted"] or adapt["proposed"]
                    tt=np.linspace(-1.25,0,25)
                    for line,ls in ((t["old"],"--"),(end,"-")):
                        radius=line["radius"]+kms_to_px_per_sec(line["velocity"],rsun)*(
                            (f.utc-line["utc"])/1e9+tt*3600)
                        a.plot(tt,radius,ls=ls,color=f"C{j}",label=f"T{t['track']}" if ls=="-" else None)
                a.set(title=f"{m} · adaptive accepted {sum(t['reason']=='adaptive' for t in trials)}",
                      xlabel="Hours before observation",ylabel="Model radius (px)")
                if chosen:
                    a.legend(fontsize=7)
        else:
            modes=MODES[:6] if topic=="maximum_relative_tracking" else ("M0","M1","M4","M6-B")
            for a,m in zip(axes,modes):
                s,p,t=[q[i] for q in masks[m]]
                r=ans[m,i]
                image=overlay(bg,s,p)
                title=f"{m} · {np.count_nonzero(s)} scientific P04"
                if topic=="lifecycle":
                    title+=f" · delayed {np.count_nonzero(t)} · associated {sum(o['track']>0 for o in r['objects'])}"
                rd_panel(a,image[::-1],title)
                if topic in ("lifecycle","main_cme_continuity","upper_left_continuity"):
                    area=sampler.support(d.valid[i],rd.valid[i])
                    contours(a,np.where(area,sampler.sample(f.q),np.nan),r["objects"],scale,rad,rd.geometry)
                if topic in ("main_cme_continuity","upper_left_continuity"):
                    for angle in ((90,150) if topic=="main_cme_continuity" else (20,80)):
                        ray(a,angle,rad,rd.geometry,"yellow","--")
        fig.suptitle(rd.header(i))
        fig.savefig(path,dpi=84)
        plt.close(fig)

    for topic in TOPICS if day=="20101212" else TOPICS[:5]:
        dest=loc/"animations"/topic
        path=dest/"frames"
        path.mkdir(parents=True)
        imgs=[]
        for i in inds:
            f=path/f"Pair{d.pairs[i]:03d}.png"
            save(topic,i,f)
            imgs.append(f)
        ref.frames_export(dest,imgs,inds,rd,z,saved)
        with ZipFile(dest/"tracking.zip") as f:
            assert all(f.read(p.name)==p.read_bytes() for p in imgs)
        sheet=Image.new("RGB",(1150,150*((len(imgs)+4)//5)),"white")
        for j,p in enumerate(imgs):
            with Image.open(p) as im:
                sheet.paste(im.resize((230,150)).convert("RGB"),(230*(j%5),150*(j//5)))
        sheet.save(dest/"contact_sheet.png")
        print(day,topic,flush=True)
    if day=="20101212":
        out=loc/"figures"
        out.mkdir()
        for pair in (37,38,39,40,41,42,43,44):
            i=int(np.flatnonzero(d.pairs==pair)[0])
            for topic in ("radial_support","adaptive_continuation","polarity_bridge"):
                save(topic,i,out/f"Pair{pair:03d}_{topic}.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",required=True)
    parser.add_argument("--run-id",default="v01")
    a=parser.parse_args()
    render(OUT/a.run_id,a.date)
