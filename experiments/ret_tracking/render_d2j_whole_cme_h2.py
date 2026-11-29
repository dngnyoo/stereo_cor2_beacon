"""Render D2-J saved ownership with the corrected D2-I main-compatible artists."""

import argparse
import csv
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cme_pipeline.stages.segmentation.visualization import GIF_DURATION_MS
from experiments.ret_tracking.d2h_curved_gaussian import gaussian
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs, base, detection, save, tracking
from experiments.ret_tracking.run_d2j_whole_cme_h2 import BASE, DETECTION, OUT

VIEWS = ("A_ownership", "B_evidence", "C_tracking")
PANELS = (("J0","residual"), ("J1","residual"), ("J2","normalized"), ("J2","residual"))
LABELS = ("J0 | Component tracks", "J1 | Multi-H2 CME", "J2 | Single H2 normalized", "J2 | Single H2 residual-aware")


def render_cartesian(data, i, owner, track_rows):
    fig, axes = plt.subplots(2,3,figsize=(12,8),layout="constrained")
    ax = axes.ravel()
    frame = data.frame(i)
    im = base(ax[0],frame)
    ax[0].set_title("North-up RD")
    base(ax[1],frame)
    detection(ax[1],data.states[i],data.meta)
    for panel, title, key in zip(ax[2:],LABELS,PANELS):
        base(panel,frame)
        tracking(panel,owner[key],data.geometry,track_rows[key[0]])
        panel.set_title(f"{title} | Owned={np.count_nonzero(owner[key])}")
    fig.colorbar(im,ax=ax.tolist(),label="RD (DN/s)",shrink=.75)
    fig.suptitle(data.header(i))
    return fig


def render_evidence(sequence, valid, radius, vmax, header):
    fig, axes = plt.subplots(2,3,figsize=(12,7),layout="constrained")
    names = ("Positive RET scene evidence", "J0 | Reference components", "J1 | Combined reference model",
             "J2 | Single reference H2", "J2 | Reference explained evidence", "J2 | Unassigned scene residual")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#282f37")
    dr = (radius[1]-radius[0])/2
    for ax, image, name in zip(axes.ravel(),sequence,names):
        artist = ax.imshow(np.where(valid,image,np.nan).T,origin="lower",
                           extent=(-.5,359.5,radius[0]-dr,radius[-1]+dr),aspect="auto",
                           interpolation="nearest",cmap=cmap,vmin=0,vmax=vmax)
        ax.set(title=name,xlabel="PA (deg)",ylabel="Radius (pixel)")
    fig.colorbar(artist,ax=axes.ravel().tolist(),label="RET evidence",shrink=.75)
    fig.suptitle(header)
    return fig


def render_tracking(data, i, owner, records, rows):
    fig, axes = plt.subplots(1,2,figsize=(12,6.5),layout="constrained")
    frame = data.frame(i)
    for ax, method in zip(axes,("normalized","residual")):
        grid = owner["J2",method]
        im = base(ax,frame)
        y,x = np.nonzero((data.states[i]==1) & (grid==0))
        if len(y):
            ax.add_collection(PatchCollection(
                [Rectangle((4*c-.5,4*r-.5),4,4) for r,c in zip(y,x)],
                facecolor="none",edgecolor="#777777",linewidth=.65,alpha=.9))
        tracking(ax,grid,data.geometry,records)
        r = rows.loc[method]
        track = f"T{int(r.track_id)}" if pd.notna(r.track_id) else "No observed reference"
        speed = f"{r.front_step_v_kms:.0f} km/s" if np.isfinite(r.front_step_v_kms) else "N/A"
        ax.set_title(f"J2 {method} | {track}\nOwned leading-front step speed: {speed}")
    fig.suptitle(data.header(i) + "\nGray: detected, unassigned | Star: outermost owned patch center")
    fig.colorbar(im,ax=axes.tolist(),label="RD (DN/s)",shrink=.75)
    return fig


def package(directory, timeline):
    for view in VIEWS:
        paths = [directory / row[view] for row in timeline]
        frames = []
        for i in range(0,len(paths),20):
            page = Image.new("RGB",(1120,225*((len(paths[i:i+20])+3)//4)),"white")
            draw = ImageDraw.Draw(page)
            for j,p in enumerate(paths[i:i+20]):
                with Image.open(p) as image:
                    rgb = image.convert("RGB")
                frames.append(rgb.quantize())
                rgb.thumbnail((280,202))
                x,y = j%4*280,j//4*225
                page.paste(rgb,(x,y))
                draw.text((x+5,y+204),p.stem,fill="black")
                rgb.close()
            page.save(directory / f"{view}_contact_{i//20+1:02d}.png")
        frames[0].save(directory / f"{view}.gif",save_all=True,append_images=frames[1:],
                       duration=GIF_DURATION_MS,loop=0)
        for im in frames:
            im.close()
    with ZipFile(directory / "PNG_frames.zip","w") as archive:
        for row in timeline:
            for view in VIEWS:
                p = row[view]
                archive.write(directory / p,p)
        archive.write(directory/"manifest.csv","manifest.csv")


def render(day):
    d = OUT / day
    directory = d / "visualization"
    directory.mkdir(exist_ok=False)
    data = Inputs(day)
    frames = pd.read_csv(d/"frames.csv.gz")
    tracks = pd.read_csv(d/"tracks.csv.gz")
    h2 = pd.read_csv(d/"h2.csv.gz")
    h2 = h2[h2.reference & h2.margin.eq(str(BASE))]
    with np.load(d/"display.npz") as raw:
        maps, valid, radius, indices = (raw[k] for k in ("maps","valid","radius","indices"))
    pa = np.arange(360)[:,None]
    for j,i in enumerate(indices):
        for number,variant in enumerate(("J0","J1","J2"),1):
            subset = h2[h2.frame.eq(i)&h2.variant.eq(variant)]
            maps[j,number] = 0
            for row in subset.itertuples():
                params = [row.amplitude,row.center_pa,row.center_r_px,row.sigma_pa,row.sigma_r_px,row.b,row.c]
                maps[j,number] += gaussian(pa,radius[None],params)
    vmax = float(maps.max()) or 1.
    owner_data = {key:np.load(d/f"{'_'.join(key)}_patch_owners.npy",mmap_mode="r") for key in PANELS}
    timeline = []
    for j,i in enumerate(indices):
        i = int(i)
        frame = data.frame(i)
        pair = frame["pair_idx"]
        name = f"pair_{pair:03d}_{frame['timestamp']:%Y%m%dT%H%M%SZ}.png"
        owners = {key:val[j] for key,val in owner_data.items()}
        rec = {v:tracks[(tracks.frame==i)&(tracks.variant==v)].set_index("track_id") for v in ("J0","J1","J2")}
        f = frames[(frames.frame==i)&(frames.variant=="J2")].set_index("method")
        images = (render_cartesian(data,i,owners,rec),render_evidence(maps[j],valid[j],radius,vmax,data.header(i)),
                  render_tracking(data,i,owners,rec["J2"],f))
        row = dict(pair=pair,timestamp=str(frame["timestamp"]),qc=frame["observation_status"],subset=data.subset(i))
        for view,fig in zip(VIEWS,images):
            path = directory / "frames" / view / name
            path.parent.mkdir(parents=True,exist_ok=True)
            save(fig,path)
            row[view] = path.relative_to(directory).as_posix()
        timeline.append(row)
    with (directory/"manifest.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=timeline[0].keys())
        writer.writeheader()
        writer.writerows(timeline)
    package(directory,timeline)
    print(day,len(timeline),"rendered",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates",nargs="+",choices=list(DETECTION))
    for day in parser.parse_args().dates:
        render(day)
