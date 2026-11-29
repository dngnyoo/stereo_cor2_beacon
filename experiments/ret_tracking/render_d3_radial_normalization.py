"""Main-compatible RD and shared-scale RET evidence views from saved D3 maps."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import backproject_polar_to_rd
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs, base, save
from experiments.ret_tracking.run_d3_radial_normalization import OUT, DETECTION
VIEWS = ("cartesian", "polar")


def render(day):
    folder=OUT/day
    viz=folder/"visualization"
    viz.mkdir(exist_ok=False)
    data=Inputs(day)
    with np.load(folder/"projections.npz") as f:
        maps,radius,ev,valid=(f[k] for k in ("maps","radius","input","input_valid"))
    vmax=float(np.nanmax(maps)) or 1
    raw_max=float(ev.max()) or 1
    cmap=plt.get_cmap("magma").copy()
    cmap.set_bad("black")
    timeline=[]
    for i in range(len(maps)):
        fr=data.frame(i)
        name=f"pair_{fr['pair_idx']:03d}_{fr['timestamp']:%Y%m%dT%H%M%SZ}.png"
        row=dict(pair=fr["pair_idx"],timestamp=str(fr["timestamp"]),qc=fr["observation_status"],subset=data.subset(i))
        for kind,polar in zip(VIEWS[:2],(False,True)):
            fig,ax=plt.subplots(2,2,figsize=(8,7),layout="constrained")
            axes=ax.ravel()
            dr=(radius[1]-radius[0])/2
            extent=(-.5,359.5,radius[0]-dr,radius[-1]+dr)
            if polar:
                raw=axes[0].imshow(np.where(valid[i],ev[i],np.nan),origin="lower",extent=extent,
                                   aspect="auto",cmap=cmap,vmin=0,vmax=raw_max,interpolation="nearest")
                fig.colorbar(raw,ax=axes[0],shrink=.65,label="ST0 input (z units)")
                axes[0].set(title="Original ST0",xlabel="PA (deg)",ylabel="Radius (pixel)")
            else:
                rd=base(axes[0],fr)
                axes[0].set_title("Canonical north-up RD")
                fig.colorbar(rd,ax=axes[0],shrink=.65,label="DN/s")
            for k,a in enumerate(axes[1:]):
                panel=maps[i,k]
                title=f"R{k} positive RET"
                if k and row["subset"]!="EVALUATION":
                    panel=np.full_like(panel,np.nan)
                    title=f"R{k} | Calibration history"
                if polar:
                    field=panel.T
                    a.set(xlabel="PA (deg)",ylabel="Radius (pixel)")
                else:
                    field=backproject_polar_to_rd(panel,radius,data.geometry.sx,data.geometry.sy,fr["val"])
                    a.set(xlim=(-.5,255.5),ylim=(-.5,255.5),aspect="equal",xlabel="X (pixel)",ylabel="Y (pixel)")
                im=a.imshow(field,origin="lower",extent=extent if polar else (-.5,255.5,-.5,255.5),
                            aspect="auto" if polar else "equal",cmap=cmap,vmin=0,vmax=vmax,interpolation="nearest")
                a.set_title(title)
            fig.colorbar(im,ax=list(axes[1:]),shrink=.65,label="Positive D1-F1 score")
            fig.suptitle(data.header(i))
            path=viz/"frames"/kind/name
            path.parent.mkdir(parents=True,exist_ok=True)
            save(fig,path,dpi=90)
            row[kind]=path.relative_to(viz).as_posix()
        timeline.append(row)
    # Same 500 ms cadence as the corrected main-compatible renderer.
    from PIL import Image
    from zipfile import ZipFile
    pd.DataFrame(timeline).to_csv(viz/"manifest.csv",index=False)
    for kind,label in zip(VIEWS[:2],("cartesian","polar")):
        frames=[]
        for row in timeline:
            with Image.open(viz/row[kind]) as im:
                frames.append(im.convert("RGB").quantize())
        frames[0].save(viz/f"{label}.gif",save_all=True,append_images=frames[1:],duration=500,loop=0)
        for frame in frames: frame.close()
    with ZipFile(viz/"PNG_frames.zip","w") as zipf:
        for row in timeline:
            for kind in VIEWS[:2]: zipf.write(viz/row[kind],row[kind])
        zipf.write(viz/"manifest.csv","manifest.csv")

    scale=pd.read_csv(folder/"scales.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for key in ("p95","mad"): axes[0].plot(scale.radius,scale[key],label=key)
    for key in ("gain_R1","gain_R2"): axes[1].plot(scale.radius,scale[key],label=key)
    axes[0].set(xlabel="Radius [px]",ylabel="Calibration scale [z units]")
    axes[1].set(xlabel="Radius [px]",ylabel="Fixed gain")
    axes[1].axhline(1,color="gray")
    for a in axes: a.legend()
    save(fig,folder/"radial_scales.png")
    m=pd.read_csv(folder/"metrics.csv")
    focus={"20101212":["outer_reference","trailing_reference","background","outer_fov"],
           "20240503":["streamer","background","outer_fov","scene"],
           "20240510":["ne","background","outer_fov","scene"]}[day]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for name,a in zip(focus,axes.ravel()):
        for k,g in m[(m.region==name)&(m.subset=="target")].groupby("variant"):
            a.plot(g.pair,g.p95,".-",label=k)
        a.set(title=name,xlabel="Pair",ylabel="Positive RET P95")
        a.legend()
    save(fig,folder/"regional_evidence.png")
    count=np.isfinite(maps).sum(axis=2)
    radial=np.divide(np.nansum(maps,axis=2),count,out=np.full_like(count,np.nan,dtype=float),where=count>0)
    rows=[]
    for i,row in enumerate(timeline):
        for k in (range(3) if row["subset"]=="EVALUATION" else range(1)):
            rows.extend(dict(pair=row["pair"],variant=f"R{k}",radius=float(r),pa_mean=float(v),count=int(n))
                        for r,v,n in zip(radius,radial[i,k],count[i,k]))
    pd.DataFrame(rows).to_csv(folder/"radial_evidence.csv.gz",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("day",choices=list(DETECTION))
    render(ap.parse_args().day)
