"""Focused single-Track RD views and optional actual-current Q contours."""
import argparse
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d40_overlay import Overlay,composite
from experiments.ret_tracking.d40_review import C,export
from experiments.ret_tracking.run_d40 import Inputs,D38,OUT


def run(root,day):
    d=Inputs(day)
    trace=[a for a in records(D38/day/"G0/decisions.jsonl.gz") if a["mode"]=="M0"]
    overlay=Overlay(trace,d.utc)
    loc=root/day
    qscale=float(np.quantile(d.ev[d.ev>0],.99))

    @lru_cache(maxsize=30)
    def maps(f,s):
        return d.maps(f,s)[1]

    target=np.flatnonzero(d.target)
    if day=="20101212":
        i=int(np.flatnonzero(d.pair==37)[0])
        tid=5
    else:
        all_confirm=[(i,o["track"],float(d.frame(i).q[o["component"]].sum())) for i in target
                     for o in trace[i]["objects"] if o["track"]]
        i,tid,_=(min if day=="20240503" else max)(all_confirm,key=lambda v:v[2])
    membership=[r for r in overlay.events if r["track"]==tid]
    print(day,tid,int(d.pair[i]),flush=True)
    save=loc/"figures"/"current_q_contour.png"
    fig,ax=plt.subplots(figsize=(6,6),layout="constrained")
    arr=composite(C.rd_image(d,i),i,d.utc,overlay.rows(i,focus=tid),maps,0,qscale)
    ax.imshow(arr)
    o=next((o for o in trace[i]["objects"] if o["track"]==tid),None)
    if o is not None:
        field=maps(i,o["component"])[0][::-1]
        level=.30*qscale
        if level<np.nanmax(field,initial=0):
            ax.contour(field,[level],colors="white",linewidths=.7)
    ax.set(title=f"Pair {d.pair[i]} | T{tid} | 0.30 × sequence Q display scale",xticks=[],yticks=[])
    fig.savefig(save,dpi=120)
    plt.close(fig)
    if day=="20101212":
        return
    folder=loc/"focused"/("weak_candidate" if day=="20240503" else "strong_candidate")
    path=folder/"frames"; path.mkdir(parents=True)
    start=min(r["frame"] for r in membership)
    end=min(len(d.pair)-1,max(r["frame"] for r in membership)+2)
    files=[]; rows=[]
    for i in range(start,end+1):
        tracks=overlay.rows(i,focus=tid)
        img=C.rd_image(d,i)
        v=composite(img,i,d.utc,tracks,maps,0,qscale)
        current=next((z for z in trace[i]["objects"] if z["track"]==tid),None)
        fit=(current or {}).get("fit") or {}
        title=f"Pair {d.pair[i]} | {pd.Timestamp(int(d.utc[i]),unit='ns',tz='UTC')} | T{tid} | {fit.get('velocity','—')} km/s"
        panels=[C.panel(Image.fromarray(img),"Canonical RD"),C.panel(Image.fromarray(v),"Current and past Q evidence")]
        p=path/f"Pair{d.pair[i]:03d}.png"
        C.canvas(panels,title,2).save(p,compress_level=2)
        rows.append(dict(pair=d.pair[i],utc=d.utc[i],target=d.target[i],track=tid,
            state=current["state"] if current else "no_current_association",history=[d.pair[z[0]] for z in tracks.get(tid,[])]))
        files.append(p)
    export(folder,files)
    pd.DataFrame(rows).to_csv(folder/"interval_manifest.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)
