"""Use the main reference-sector artist for representative E1 frames."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cme_pipeline.external_validation_visualization import draw_sector, xy
from cme_pipeline.family_colors import track_color
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs, base, save
from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT, load_st0_volume


def render(day, attempt, export_id, pairs):
    root=OUT/attempt/day
    dest=OUT/"visualizations"/export_id/day/"reference_cases"
    dest.mkdir(parents=True,exist_ok=True)
    ext=OUT/"external"/day
    data=Inputs(day)
    center=(data.geometry.sx,data.geometry.sy)
    rsun=float(load_st0_volume(day)["rsun_px"])
    source={}
    for name,filename in (("SEEDS","seeds_observation_aligned.csv"),("MVCC","mvcc_frames_csv.csv"),
                          ("CACTus","cactus_events_csv.csv")):
        path=ext/filename
        if not path.exists():
            continue
        d=pd.read_csv(path)
        if name=="SEEDS":
            d=d[d.is_evaluable].rename(columns={"seeds_timestamp":"stamp","parent_event_id":"ref",
                "seeds_bpa":"cpa","seeds_width":"width","seeds_lead":"front"})
        elif name=="MVCC":
            d=d.rename(columns={"timestamp_utc":"stamp","catalog_event_id":"ref","cpa_deg":"cpa",
                                "angular_width_deg":"width","front_rsun":"front"})
        else:
            d=d.rename(columns={"onset_utc":"stamp","catalog_event_id":"ref","cpa_deg":"cpa","angular_width_deg":"width"})
        source[name]=d.assign(stamp=pd.to_datetime(d.stamp,utc=True))
    for pair in pairs:
        idx=np.flatnonzero(data.manifest.pair_index.eq(pair))
        if len(idx)!=1:
            continue
        i=int(idx[0])
        frame=data.frame(i)
        stamp=frame["timestamp"]
        fig,axes=plt.subplots(2,4,figsize=(15,8),layout="constrained")
        for ax in axes.ravel():
            base(ax,frame)
            ax.set(xlabel=None,ylabel=None,xticks=[],yticks=[])
        axes[0,0].set_title("Canonical RD")
        for ax,name,color in zip(axes[0,1:],("SEEDS","MVCC","CACTus"),("cyan","lime","gold")):
            d=source.get(name)
            ax.set_title(name if d is not None else f"{name} unavailable")
            if d is None or frame["observation_status"]!="VALID":
                continue
            if name=="CACTus":
                chosen=d[(d.stamp<=stamp)&(d.stamp+pd.to_timedelta(d.liftoff_duration_hours,unit="h")>=stamp)]
            else:
                tolerance=900 if name=="SEEDS" else 60
                chosen=d.assign(offset=(d.stamp-stamp).abs().dt.total_seconds()).query("offset <= @tolerance")
                chosen=chosen.sort_values("offset").drop_duplicates("ref")
            for j,r in enumerate(chosen.itertuples()):
                front=getattr(r,"front",np.nan)
                radius=front*rsun if np.isfinite(front) else 110
                draw_sector(ax,center,r.cpa,r.width,radius,color=color)
                x,y=xy(center,r.cpa,radius)
                ax.plot([center[0],x],[center[1],y],":",color=color,lw=.8)
                if np.isfinite(front):
                    ax.scatter(x,y,marker="+",color=color)
                speed=getattr(r,"median_speed_km_s",None)
                label=f"{r.ref}"+(f" | {speed:.0f} km/s" if speed is not None else "")
                ax.text(.02,.98-.066*j,label,transform=ax.transAxes,fontsize=5,color=color,va="top")
            if name=="CACTus":
                ax.set_title("CACTus | liftoff PA proxy")
        for ax,b in zip(axes[1],METHODS):
            pred=root/b/"ON"
            measures=pd.read_csv(pred/"cme_frame_measurements.csv").query("pair_index == @pair")
            events=pd.read_csv(pred/"cme_event_catalog.csv").set_index("event_id")
            with np.load(pred/"segmentation_families.npz") as masks:
                for j,m in enumerate(measures.itertuples()):
                    k=m.family_id
                    tid=int(m.family_id.rsplit("T",1)[-1])
                    color=track_color(tid)
                    ax.contour(masks[k][i],levels=[.5],colors=[color])
                    event=events.loc[m.event_id]
                    s=event.plane_of_sky_speed_km_s
                    ax.text(.02,.98-.066*j,f"{m.family_id} | {s:.0f} km/s | {event.speed_quality}",
                            transform=ax.transAxes,fontsize=6,va="top",color=color)
            ax.set_title(f"{b} ON | predicted segmentation")
        fig.suptitle(data.header(i))
        save(fig,dest/f"pair_{pair:04}.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--attempt",required=True)
    p.add_argument("--export-id",required=True)
    p.add_argument("pairs",type=int,nargs="+")
    a=p.parse_intermixed_args()
    render(a.day,a.attempt,a.export_id,a.pairs)
