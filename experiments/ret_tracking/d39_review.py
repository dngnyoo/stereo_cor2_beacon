"""Continuous-evidence views and canonical-RD comparisons for D39."""
import argparse
from collections import defaultdict
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.d39_accumulate import Summary,CHANNELS
from experiments.ret_tracking.run_d39 import Inputs,D38,OUT,MODES

TOPICS=("patch_free_current","q_accumulation","signed_rd_accumulation","patch_comparison",
        "tracking_configuration_comparison","polarity_bridge")
C=ref.fig
CMAP={k:matplotlib.colormaps[k] for k in ("magma","coolwarm","viridis")}


def tile(v,title,scale,cmap="magma",flip=False):
    q=np.asarray(v)
    x=np.clip((q/scale+1)/2,0,1) if cmap=="coolwarm" else np.clip(q/scale,0,1)
    rgb=CMAP[cmap](np.nan_to_num(x),bytes=True)[...,:3].copy()
    rgb[~np.isfinite(q)]=22
    if flip:
        rgb=rgb[::-1]
    return C.panel(Image.fromarray(rgb),title)


def save_archive(out,frames,chrono=None):
    if chrono is None:
        label="tracking"
        C.export(frames,out,label)
    else:
        ref.frames_export(out,frames,*chrono)
    with ZipFile(out/"tracking.zip") as a,Image.open(out/"tracking.gif") as g:
        assert a.namelist()==[p.name for p in frames] and len(frames)==g.n_frames and a.testzip() is None
        assert all(a.read(p.name)==p.read_bytes() for p in frames)


def render(root,day):
    d=Inputs(day)
    canonical=ref.d19.d18.Inputs(day)
    z,_,saved,_=ref.read(d29.base.D22,day)
    loc=root/day
    selected=np.flatnonzero(d.target)
    assert len(selected)==(33 if day=="20101212" else 43)
    assert day!="20240510" or int((~d.available[selected]).sum())==12
    qmax=float(d.ev[selected].max()) or 1.
    rdmax=float(np.nanpercentile(abs(d.rd[selected]),99.4)) or 1.
    with np.load(D38/day/"G0/ownership.npz") as f:
        p04=f["online"][list(f["methods"]).index("M0")]
    member={m:pd.read_csv(loc/m/"track_membership.csv") for m in MODES}
    current={}
    snapshots={}
    groups={}
    for m in MODES:
        current[m]=defaultdict(dict)
        snapshots[m]=defaultdict(dict)
        groups[m]={}
        rows=member[m]
        for tid,table in rows.groupby("track"):
            directory=loc/m/"tracks"/f"T{tid:04d}"
            with np.load(directory/"observations.npz") as f:
                frames=f["frame"]
                val=f["polar"]
            for i,v in zip(frames,val):
                if not table.loc[table.frame==i,"historical"].iloc[0]:
                    current[m][i][tid]=v
            with np.load(directory/"confirmation_backfill.npz") as f:
                for i,v in zip(f["published"],f["sum"]):
                    snapshots[m][i][tid]=v
            groups[m][tid]=directory
    for topic in TOPICS:
        folder=loc/"animations"/topic
        dest=folder/"frames"
        dest.mkdir(parents=True)
        photos=[]
        state={m:{} for m in MODES}
        for i in range(len(d.pair)):
            for m in MODES:
                state[m].update(snapshots[m][i])
            if not d.target[i]:
                continue
            pair=int(d.pair[i])
            status=str(d.meta.qc.iloc[i])
            im=C.rd_image(canonical,i)
            active=current["M0"][i]
            focus=max(active,key=lambda t:np.nansum(active[t][0]),default=None)
            blank=np.full(d.ev.shape[1:],np.nan)
            curr=active.get(focus,np.stack([blank]*3))
            old=state["M0"].get(focus,np.stack([blank]*5))
            title=f"{canonical.header(i)} | M0 Track {focus if focus else 'unassociated'}"
            rd=C.panel(Image.fromarray(im),"Canonical RD")
            if topic=="patch_free_current":
                panels=[rd,tile(curr[0],"Owned Q",qmax),tile(curr[1],"Owned positive DN/s",rdmax),
                        tile(curr[2],"Owned negative magnitude DN/s",rdmax),
                        tile(curr[1]+curr[2],"Owned absolute DN/s",rdmax),
                        tile(curr[1]-curr[2],"Owned signed DN/s",rdmax,"coolwarm")]
            elif topic=="q_accumulation":
                history=groups["M0"].get(focus)
                stack=blank[None]
                if history is not None:
                    with np.load(history/"observations.npz") as npz:
                        available=member["M0"]
                        index=available[(available.track==focus)&(available.published<=i)].frame
                        stack=npz["polar"][np.isin(npz["frame"],index),0]
                n=np.isfinite(stack).sum(0)
                high=np.where(n>0,np.max(np.where(np.isfinite(stack),stack,-np.inf),axis=0),np.nan)
                mean=np.divide(np.nansum(stack,axis=0),n,out=blank.copy(),where=n>0)
                panels=[rd,tile(curr[0],"Current Q",qmax),tile(old[0],"Causal backfill Q sum",qmax*3),
                        tile(high,"Q max",qmax),tile(mean,"Valid-count Q mean",qmax)]
            elif topic=="signed_rd_accumulation":
                panels=[rd,tile(curr[1]-curr[2],"Current owned signed DN/s",rdmax,"coolwarm"),
                        tile(old[1],"Positive rate sum",rdmax*3),tile(old[2],"Negative magnitude rate sum",rdmax*3),
                        tile(old[3],"Absolute rate sum",rdmax*3),tile(old[4],"Signed rate sum",rdmax*3,"coolwarm")]
            elif topic=="patch_comparison":
                panels=[rd,C.panel(Image.fromarray(overlay(im,p04[i],np.zeros_like(p04[i]))),
                    "Original P04 scientific ownership"),tile(curr[0],"Patch-free Q",qmax),
                    tile(curr[1],"Patch-free current positive DN/s",rdmax)]
            elif topic=="tracking_configuration_comparison":
                panels=[rd]
                for m in MODES:
                    x=current[m][i]
                    t=max(x,key=lambda k:np.nansum(x[k][0]),default=None)
                    panels.append(tile(state[m].get(t,np.stack([blank]*5))[0],f"{m} T{t} backfill sum",qmax*3))
            else:
                s=d.meta.status.iloc[i]
                if s=="available":
                    previous=d.signed[i-1]
                    sig=d.signed[i]
                    b=np.minimum(np.maximum(previous,0),np.maximum(-sig,0))
                    panels=[rd,tile(np.maximum(previous,0),"Previous positive DN/s",rdmax),
                            tile(np.maximum(-sig,0),"Current negative DN/s",rdmax),
                            tile(b,"Shared-location bridge DN/s",rdmax),
                            tile(np.maximum(sig,0),"Current positive DN/s",rdmax),tile(curr[0],"Current owned Q",qmax)]
                else:
                    panels=[rd,tile(blank,f"Unavailable · {s}",rdmax)]
            png=dest/f"Pair{pair:03d}.png"
            C.canvas(panels,title,2 if len(panels)==4 else 3).save(png,compress_level=2)
            photos.append(png)
        save_archive(folder,photos,(selected,canonical,z,saved))
        print(day,topic,flush=True)

    for m in MODES:
        sum_images={name:np.zeros((*d.ev.shape[1:],3)) for name in ("Q","Positive","Negative","Absolute")}
        for tid,dest in groups[m].items():
            with np.load(dest/"final_delayed_accumulation.npz") as f:
                whole=f["polar_L0_sum"]
                target=f["polar_L1_sum"] if "polar_L1_sum" in f else np.full_like(whole,np.nan)
                mx=f["polar_L0_max"][0]
                mean=f["polar_L0_mean"][0]
            panels=[tile(whole[0],"Lifetime Q sum",qmax*3),tile(mx,"Lifetime Q max",qmax),
                    tile(mean,"Lifetime Q mean",qmax),tile(target[0],"Target-day Q sum",qmax*3),
                    tile(whole[1],"Lifetime positive rate sum",rdmax*3),
                    tile(whole[2],"Lifetime negative magnitude rate sum",rdmax*3),
                    tile(whole[3],"Lifetime absolute rate sum",rdmax*3),
                    tile(whole[4],"Lifetime signed rate sum",rdmax*3,"coolwarm"),
                    tile(target[3],"Target-day absolute rate sum",rdmax*3)]
            C.canvas(panels,f"{day} | {m} T{tid} | final delayed reconstruction",3).save(dest/"summary.png")
            color=np.asarray(matplotlib.colormaps["tab20"]((tid-1)%20)[:3])
            for name,j,scale in (("Q",0,qmax),("Positive",1,rdmax),("Negative",2,rdmax),("Absolute",3,rdmax)):
                val=np.clip(np.nan_to_num(whole[j])/(scale*3),0,1)
                sum_images[name]+=val[...,None]*color
            with np.load(dest/"observations.npz") as f:
                vals=dict(zip(f["frame"],f["polar"]))
            group=member[m][member[m].track==tid]
            changed=snapshots[m]
            state=None
            pp=[]
            folder=dest/"frames"
            folder.mkdir()
            first,last=int(group.frame.min()),int(group.frame.max())
            # Retrospective lifetime chronology. Causal backfill appears only at its original publication time.
            for i in range(first,last+1):
                if tid in changed[i]:
                    state=changed[i][tid]
                v=vals.get(i)
                miss=np.full(d.ev.shape[1:],np.nan)
                q,pos,neg=v if v is not None else [miss]*3
                a=state if state is not None else np.stack([miss]*5)
                panels=[C.panel(Image.fromarray(C.rd_image(canonical,i)),"Canonical signed RD"),
                        tile(q,"Current archived Q" if v is not None else "No accepted observation",qmax),
                        tile(a[0],"Causal backfill Q sum",qmax*3),tile(pos,"Current positive DN/s",rdmax),
                        tile(neg,"Current negative magnitude DN/s",rdmax),tile(a[3],"Accumulated absolute rate",rdmax*3),
                        tile(a[4],"Accumulated signed rate",rdmax*3,"coolwarm")]
                p=folder/f"Pair{d.pair[i]:03d}.png"
                C.canvas(panels,f"{canonical.header(i)} | {m} T{tid} | lifetime chronology",3).save(p,compress_level=2)
                pp.append(p)
            save_archive(dest,pp)
            pd.DataFrame(dict(pair=d.pair[first:last+1],utc=d.utc[first:last+1],
                accepted=[i in vals for i in range(first,last+1)],target=d.target[first:last+1])).to_csv(
                dest/"animation_manifest.csv",index=False)
        grid=[C.panel(Image.fromarray((255*np.clip(x,0,1)).astype(np.uint8)),label)
              for label,x in sum_images.items()]
        C.canvas(grid,f"{day} {m} | Track-coloured complete lifetime evidence",2).save(loc/m/"overview.png")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--date",required=True)
    args.add_argument("--run-id",default="v01")
    a=args.parse_args()
    render(OUT/a.run_id,a.date)
