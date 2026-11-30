"""Render saved E1 payloads with the D2-I canonical RD renderer."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs, base, detection, tracking, save, GIF_DURATION_MS, track_color
from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT

KINDS = ("tracking", "recovery", "segmentation_OFF", "segmentation_ON", "catalog")


def export(paths, directory, kind):
    with ZipFile(directory/f"{kind}.zip", "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.name)
    frames = []
    for path in paths:
        with Image.open(path) as opened:
            frames.append(opened.convert("RGB").quantize(colors=192))
    frames[0].save(directory/f"{kind}.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=GIF_DURATION_MS, optimize=False)
    for start in range(0, len(paths), 24):
        batch = paths[start:start+24]
        sheet = Image.new("RGB", (1200, 210*((len(batch)+3)//4)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, path in enumerate(batch):
            x, y = index%4*300, index//4*210
            with Image.open(path) as opened:
                sheet.paste(ImageOps.contain(opened.convert("RGB"), (300,190)), (x,y))
            draw.text((x+4,y+192), path.stem, fill="black")
        sheet.save(directory/f"{kind}_contact_{start//24+1:02}.png")


def render(day, attempt, export_id):
    root = OUT/attempt/day
    dest = OUT/"visualizations"/export_id/day
    dest.mkdir(parents=True, exist_ok=False)
    data = Inputs(day)
    owners, records, recovered, segmented, measurements = {}, {}, {}, {}, {}
    for b in METHODS:
        owners[b] = np.load(root/b/"owners.npy", mmap_mode="r")
        states = pd.read_csv(root/b/"track_states.csv")
        states = states.assign(observed=states.state.eq("OBSERVED"), cpa_d2_deg=states.central_pa)
        records[b] = {pair:g.set_index("track_id") for pair,g in states.groupby("pair_index")}
        for r in ("OFF","ON"):
            d = root/b/r
            recovered[b,r] = np.load(d/"recovery_union.npy", mmap_mode="r")
            with np.load(d/"segmentation_families.npz") as z:
                segmented[b,r] = [(key,z[key]) for key in z.files]
            measurements[b,r] = pd.read_csv(d/"cme_frame_measurements.csv")
    sectors = pd.read_csv(OUT/"external"/day/"seeds_observation_aligned.csv")
    sectors["time"] = pd.to_datetime(sectors.seeds_timestamp,utc=True)
    catalogs = {name:pd.read_csv(OUT/"external"/day/file) for name,file in (
        ("CACTus","cactus_events_csv.csv"),("MVCC","mvcc_frames_csv.csv"))
        if (OUT/"external"/day/file).exists()}
    coord = np.arange(64)*4+1.5
    sx, sy = data.geometry.sx, data.geometry.sy
    all_paths = {k:[] for k in KINDS}
    for kind in KINDS:
        (dest/kind).mkdir()
    for i in range(len(data.times)):
        frame = data.frame(i)
        pair = frame["pair_idx"]
        for kind in KINDS:
            rows, cols = {"tracking":(2,3),"recovery":(2,4),"catalog":(2,2)}.get(kind,(2,2))
            fig, axes = plt.subplots(rows, cols, figsize=(3.55*cols,3.6*rows))
            fig.subplots_adjust(top=.91,bottom=.04,left=.02,right=.98,hspace=.23,wspace=.12)
            fig.suptitle(f"{data.header(i)} | {kind.replace('_',' ')}",fontsize=12)
            panels = axes.ravel()
            for ax in panels:
                base(ax,frame)
                ax.set(xlabel=None,ylabel=None,xticks=[],yticks=[])
            if kind == "tracking":
                panels[0].set_title("Canonical RD | DN/s")
                detection(panels[1],data.states[i],data.meta)
                for ax,b in zip(panels[2:],METHODS):
                    tracking(ax, owners[b][i], data.geometry, records[b].get(pair))
                    ax.set_title(f"{b} {METHODS[b]} | {np.count_nonzero(owners[b][i])} patches")
            elif kind == "recovery":
                for j,r in enumerate(("OFF","ON")):
                    for ax,b in zip(panels[j*4:(j+1)*4],METHODS):
                        mask=recovered[b,r][i]
                        added=mask&~recovered[b,"OFF"][i]
                        if mask.any():
                            ax.contour(coord,coord,mask,levels=[.5],colors=["white"],linewidths=.8)
                        if added.any():
                            ax.contour(coord,coord,added,levels=[.5],colors=["yellow"],linewidths=1)
                        ax.set_title(f"{b} {r} | {mask.sum()} (+{added.sum()})")
            else:
                r = kind.split("_")[-1] if kind.startswith("segmentation") else "ON"
                for ax,b in zip(panels,METHODS):
                    pixels=0
                    for key,mask in segmented[b,r]:
                        image=mask[i]
                        if image.any():
                            tid=int(key.rsplit("T",1)[-1])
                            ax.contour(image,levels=[.5],colors=[track_color(tid)],linewidths=1)
                            pixels+=image.sum()
                    ax.set_title(f"{b} {r} | {pixels} family pixels")
                    if kind!="catalog" or frame["observation_status"]!="VALID":
                        continue
                    ticks = list(sectors.loc[(sectors.time-frame["timestamp"]).abs().dt.total_seconds()<=900]
                                 .sort_values("time").drop_duplicates("parent_event_id").itertuples())
                    for rec in ticks:
                        angle=float(rec.seeds_bpa)
                        width=float(rec.seeds_width)
                        for pa in (angle-width/2,angle,angle+width/2):
                            rad=np.deg2rad(pa)
                            ax.plot([sx,sx-110*np.sin(rad)],[sy,sy+110*np.cos(rad)],
                                    color="cyan",ls=":" if pa==angle else "--",lw=.8)
                        ax.text(.02,.97-.06*ticks.index(rec),f"SEEDS {rec.parent_event_id}",transform=ax.transAxes,
                                color="cyan",va="top",fontsize=6)
                    pred=measurements[b,r]
                    for j,rec in enumerate(pred[pred.pair_index.eq(pair)].itertuples()):
                        ax.text(.98,.97-.06*j,rec.event_id,transform=ax.transAxes,
                                color="white",ha="right",va="top",fontsize=7)
            path=dest/kind/f"{i:03}_{pair:04}_{frame['timestamp']:%Y%m%dT%H%M%S}Z.png"
            save(fig,path,dpi=85)
            all_paths[kind].append(path)
    for kind,paths in all_paths.items():
        export(paths,dest,kind)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--attempt",required=True)
    p.add_argument("--export-id",required=True)
    a=p.parse_args()
    render(a.day,a.attempt,a.export_id)
