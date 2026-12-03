"""Cartesian RD diagnostics, cancellation figures, and focused chronology."""
import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d39_review import C,tile,save_archive
from experiments.ret_tracking.run_d39 import Inputs,OUT


def final_profiles(root,day):
    loc=root/day
    d=Inputs(day)
    for mode in ("M0","M4","M5"):
        for folder in (loc/mode/"tracks").glob("T*"):
            data=pd.read_csv(folder/"measurements.csv")
            with np.load(folder/"final_delayed_accumulation.npz") as x:
                polar=x["polar_L0_sum"]
                cart=x["cart_L0_sum"]
                maxima=x["cart_L0_max"]
            fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
            a,b,c,e,f,g=axes.flat
            rdlim=float(np.nanpercentile(abs(cart[3]),99.5)) or 1.
            for axis,field,title in ((a,cart[1],"Positive rate sum"),(b,cart[2],"Negative magnitude sum"),
                     (c,cart[4],"Signed rate sum")):
                arr=axis.imshow(field,origin="lower",cmap="coolwarm" if axis is c else "magma",
                    vmin=-rdlim if axis is c else 0,vmax=rdlim)
                fig.colorbar(arr,ax=axis,label="Sampled DN/s sum",shrink=.8)
                axis.set_title(title)
            e.plot(d.pa,np.nansum(polar[1],axis=1),label="Positive")
            e.plot(d.pa,np.nansum(polar[2],axis=1),label="Negative")
            e.set(xlabel="PA (deg)",ylabel="Rate sample sum")
            e.legend(fontsize=7)
            f.plot(d.rad,np.nansum(polar[1],axis=0),label="Positive")
            f.plot(d.rad,np.nansum(polar[2],axis=0),label="Negative")
            f.set(xlabel="Radius (native px)",ylabel="Rate sample sum")
            f.legend(fontsize=7)
            g.plot(data.pair,data.q_r90_rsun,"o-",label="Q R90")
            g.plot(data.pair,data.positive_r90_rsun,"o-",label="Current positive RD R90")
            g.plot(data.pair,data.model_radius/d.rsun,"s:",label="Accepted model")
            g.set(xlabel="RET Pair",ylabel="Radius (solar radii)")
            g.legend(fontsize=7)
            fig.suptitle(f"{day} {mode} {folder.name} · final delayed lifetime")
            fig.savefig(folder/"cartesian_measurements.png",dpi=100)
            plt.close(fig)


def focus(root):
    day="20101212"
    loc=root/day
    d=Inputs(day)
    rd=ref.d19.d18.Inputs(day)
    out=loc/"focused"
    out.mkdir()
    by_pair={int(p):i for i,p in enumerate(d.pair)}
    rdmax=float(np.nanpercentile(abs(d.rd[d.target]),99.4)) or 1.
    qmax=float(d.ev.max()) or 1.
    # IDs trace the original M0 main and upper-left objects; provisional labels are deliberately distinct.
    for label,mode,tid,lo,hi in (("main_cme","M0",5,33,41),("upper_left","M0",6,33,44),
                                ("initial_delayed","M0",5,32,38),("main_m4","M4",5,33,44)):
        folder=out/label
        frames=folder/"frames"
        frames.mkdir(parents=True)
        track=loc/mode/"tracks"/f"T{tid:04d}"
        with np.load(track/"observations.npz") as f:
            fields=dict(zip(f["frame"],f["cart"]))
        with np.load(track/"confirmation_backfill.npz") as f:
            published=dict(zip(f["published"],f["sum"]))
        mem=pd.read_csv(loc/mode/"track_membership.csv")
        mem=mem[mem.track==tid]
        latest=None
        images=[]; metadata=[]
        for p in range(lo,hi+1):
            i=by_pair[p]
            current=fields.get(i)
            if i in published:
                latest=published[i]
            miss=np.full(d.rd.shape[1:],np.nan)
            q,x,y=current if current is not None else [miss]*3
            old_label="Historical witness · retrospective" if any((mem.frame==i)&mem.historical) else (
                "Current association" if current is not None else "No accepted Gaussian")
            z=latest if latest is not None else np.full((5,*d.signed.shape[1:]),np.nan)
            panels=[C.panel(Image.fromarray(C.rd_image(rd,i)),"Canonical signed RD"),
                tile(q,old_label+" Q",qmax,flip=True),
                tile(x,"Direct Cartesian positive DN/s",rdmax,flip=True),tile(y,"Direct Cartesian negative magnitude DN/s",rdmax,flip=True),
                tile(z[0],"Causal backfill Q sum",qmax*3),tile(z[4],"Causal signed rate sum",rdmax*3,"coolwarm")]
            path=frames/f"Pair{p:03d}.png"
            C.canvas(panels,f"{rd.header(i)} | {mode} T{tid}",3).save(path,compress_level=2)
            images.append(path)
            metadata.append(dict(pair=p,utc=d.utc[i],current=bool(current is not None),target=bool(d.target[i]),
                scope="focused chronology with unsupported observations"))
        pd.DataFrame(metadata).to_csv(folder/"interval_manifest.csv",index=False)
        save_archive(folder,images)
    track=loc/"M0/tracks/T0005"
    with np.load(track/"observations.npz") as f:
        values=dict(zip(f["frame"],f["cart"]))
    with np.load(track/"final_delayed_accumulation.npz") as f:
        life=f["cart_L0_sum"]
    i=by_pair[36]
    a,b=values[i-1],values[i]
    prev=a[1]-a[2]; curr=b[1]-b[2]
    panels=[tile(a[1],"Previous owned positive",rdmax,flip=True),tile(b[2],"Current owned negative",rdmax,flip=True),
            tile(b[1],"Current owned positive",rdmax,flip=True),tile(prev+curr,"Two-frame signed sum",rdmax*2,"coolwarm",True),
            tile(abs(prev)+abs(curr),"Two-frame absolute sum",rdmax*2,flip=True),
            tile(life[4],"Lifetime signed sum",rdmax*3,"coolwarm",True),tile(life[3],"Lifetime absolute sum",rdmax*3,flip=True)]
    C.canvas(panels,"20101212 Pair 035→036 | exact shared image | M0 T5",3).save(out/"actual_temporal_cancellation.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id
    final_profiles(root,a.date)
    if a.date=="20101212":
        focus(root)
