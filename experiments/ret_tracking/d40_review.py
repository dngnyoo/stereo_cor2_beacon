"""Patch-free age-faded RD movies, bridge profiles, and presentation dashboards."""
import argparse
import ast
from functools import lru_cache
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_review import tile
from experiments.ret_tracking.d40_overlay import Overlay,composite,labels,age_factor
from experiments.ret_tracking.run_d40 import Inputs,D38,OUT

TOPICS=("rd_q_temporal_overlay","rd_absolute_temporal_overlay","rd_polarity_temporal_overlay",
    "rd_history_window_comparison","d39_tracking_overlay_comparison","negative_bridge_tracking",
    "bridge_correspondence","overlay_confirmation_backfill","presentation_overlay")

C=ref.fig


def export(folder,files):
    C.export(files,folder,"tracking")
    with Image.open(folder/"tracking.gif") as im,ZipFile(folder/"tracking.zip") as arc:
        assert im.n_frames==len(files) and arc.namelist()==[p.name for p in files] and arc.testzip() is None
        assert all(arc.read(p.name)==p.read_bytes() for p in files)
    assert (folder/"tracking_contact_01.png").is_file()


def run(root,day):
    loc=root/day
    d=Inputs(day)
    archived=records(D38/day/"G0/decisions.jsonl.gz")
    actual=records(loc/"G0/decisions.jsonl.gz")
    cfg={m:Overlay([a for a in source if a["mode"]==m],d.utc) for source,ms in
        ((archived,("M0","M4","M5")),(actual,("B5-A","B5-B","B6-A","B6-B"))) for m in ms}
    candidates=pd.read_csv(loc/"G0/bridge_candidate_evaluation.csv")
    target=np.flatnonzero(d.target)
    assert len(target)==(33 if day=="20101212" else 43)
    assert day!="20240510" or int((~d.available[target]).sum())==12
    qscale=float(np.quantile(d.ev[d.ev>0],.99))
    rdscale=float(np.quantile(abs(d.rd[d.valid]),.99))
    scales=[qscale,rdscale,rdscale,rdscale,rdscale]
    metadata=[]

    @lru_cache(maxsize=120)
    def maps(i,k):
        return d.maps(i,k)[1]

    def overlay(i,rep,mode="M0",hist="H0",online="O1",active=True,tau=60,comp="L0",
                focus=None,current=False,sequence_scale=True,frame_age=False,tag=None):
        rows=cfg[mode].rows(i,hist,online,active,focus)
        if current:
            rows={t:[z for z in x if z[0]==i] for t,x in rows.items() if any(z[0]==i for z in x)}
        bg=C.rd_image(d,i)
        scale=scales[rep]
        if not sequence_scale:
            # Offline fixed complete-track contrast is a display sensitivity only.
            scale=lambda tid:max(scales[rep]*.10,max((float(np.nanmax(maps(r["frame"],r["slot"])[rep],initial=0))
                for r in cfg[mode].events if r["track"]==tid),default=scales[rep]))
        arr=composite(bg,i,d.utc,rows,maps,rep,scale,tau,comp,frame_age)
        states=[(tid,"expired" if cfg[mode].expired.get(tid,10**9)<=i else
                "birth" if any(x["track"]==tid and x["state"]=="confirm" for x in cfg[mode].trace[i]["objects"]) else
                "associated" if any(j==i for j,_ in z) else "unsupported") for tid,z in sorted(rows.items())]
        if tag is not None:
            for tid,z in rows.items():
                metadata.append(dict(topic=tag,pair=int(d.pair[i]),utc=int(d.utc[i]),mode=mode,representation=rep,
                    history=hist,publication=online,composition=comp,tau_min=tau,track=tid,
                    frames=[int(d.pair[j]) for j,_ in z],ages_min=[(d.utc[i]-d.utc[j])/6e10 for j,_ in z],
                    opacity=[age_factor((d.utc[i]-d.utc[j])/1e9,tau) for j,_ in z],
                    current=any(j==i for j,_ in z),expired=cfg[mode].expired.get(tid,10**9)<=i))
        return labels(arr,states)

    def head(i):
        return f"Pair {d.pair[i]:03d} | {pd.Timestamp(int(d.utc[i]),unit='ns',tz='UTC'):%Y-%m-%d %H:%M:%S UTC} | {d.meta.qc.iloc[i]}"

    def panel(im,text):
        return C.panel(im,text)

    def figure(topic,i):
        bg=panel(Image.fromarray(C.rd_image(d,i)),"Canonical signed RD")
        ol=lambda rep,title,**kw:panel(overlay(i,rep,tag=topic,**kw),title)
        if topic=="rd_q_temporal_overlay":
            return [bg,ol(0,"Current Q",current=True),ol(0,"Age-faded Q · 60 min")]
        if topic=="rd_absolute_temporal_overlay":
            return [bg,ol(3,"Current absolute RD",current=True),ol(3,"Age-faded absolute RD · 60 min")]
        if topic=="rd_polarity_temporal_overlay":
            return [bg,ol(1,"Positive RD trail"),ol(2,"Negative magnitude trail"),ol(3,"Absolute RD trail")]
        if topic=="rd_history_window_comparison":
            return [bg,ol(0,"Full available history"),ol(0,"Six accepted observations",hist="H1")]
        if topic=="d39_tracking_overlay_comparison":
            return [bg,*[ol(0,f"{m} · independent numeric IDs",mode=m) for m in ("M0","M4","M5")]]
        if topic=="negative_bridge_tracking":
            return [bg,ol(0,"B0/C2"),ol(0,"B5-A",mode="B5-A"),ol(0,"B5-B",mode="B5-B"),
                    ol(0,"B6-A",mode="B6-A"),ol(0,"B6-B",mode="B6-B")]
        if topic=="overlay_confirmation_backfill":
            return [bg,ol(0,"Strict current-only ledger",online="O0"),
                    ol(0,"Causal backfill",online="O1"),ol(0,"Final delayed · retrospective",online="O2",active=False)]
        if topic=="presentation_overlay":
            return [bg,ol(0,"Age-faded Q"),ol(3,"Age-faded absolute RD")]
        q=candidates[(candidates.frame==i)&(candidates.status=="available")]
        blank=np.full(d.signed.shape[1:],np.nan)
        if q.empty:
            reason=d.meta.status.iloc[i]
            return [bg,tile(blank,"No Track-specific match · "+str(reason),rdscale)]
        r=q.loc[q.raw.idxmax()]
        prev=np.maximum(d.signed[i-1],0)*d.weights[i-1][int(r.previous_slot),:,None]
        neg=np.maximum(-d.signed[i],0)
        w=d.weights[i-1][int(r.previous_slot),:,None]
        b=w*np.minimum(np.maximum(d.signed[i-1],0),neg)
        pos=np.maximum(d.signed[i],0)*d.weights[i][int(r.slot),:,None]
        return [bg,tile(prev,"Previous owned positive",rdscale),tile(neg,"Current negative",rdscale),
                tile(b,f"C1 bridge T{int(r.track)}",rdscale),tile(pos,f"Candidate G{int(r.slot)} positive",rdscale),
                tile(d.frame(i).q[int(r.slot)],f"Out/stat/in {r.best_outward:.1f}/{r.stationary:.1f}/{r.inward:.1f}",
                    qscale)]

    for topic in TOPICS:
        folder=loc/"animations"/topic
        frames=folder/"frames"; frames.mkdir(parents=True)
        files=[]
        for i in target:
            art=figure(topic,i)
            f=frames/f"Pair{d.pair[i]:03d}.png"
            C.canvas(art,head(i),2 if len(art)==4 else 3).save(f,compress_level=2)
            files.append(f)
        export(folder,files)
        pd.DataFrame(dict(pair=d.pair[target],utc=d.utc[target],qc=d.meta.qc.iloc[target].to_numpy(),
            filename=[p.name for p in files])).to_csv(folder/"target_manifest.csv",index=False)
        print(day,topic,flush=True)
    out=loc/"figures"; out.mkdir()
    sample=(38 if day=="20101212" else 112 if day=="20240503" else 114)
    i=int(np.flatnonzero(d.pair==sample)[0])
    background=panel(Image.fromarray(C.rd_image(d,i)),"Canonical signed RD")
    controls=[background]
    for title,kwargs in (("τ 30 min",dict(tau=30)),("τ 60 min",{}),("τ 120 min",dict(tau=120)),
            ("Frame-age factors",dict(frame_age=True)),("Chronological alpha",dict(comp="L1")),
            ("Expired trails retained",dict(active=False)),("Offline Track-wide scaling",dict(sequence_scale=False))):
        controls.append(panel(overlay(i,0,**kwargs),title))
    C.canvas(controls,head(i)+" | display-only sensitivity",4).save(out/"opacity_controls.png")
    panels=[background]
    for index,name in ((0,"Q"),(3,"Absolute RD"),(1,"Positive RD"),(2,"Negative magnitude")):
        panels.extend([panel(overlay(i,index,current=True),name+" current"),
                       panel(overlay(i,index),name+" age-faded")])
    C.canvas(panels,head(i)+" | shared canonical background",3).save(out/"overlay_dashboard.png")
    if day=="20101212":
        focusdir=loc/"focused"; focusdir.mkdir()
        for name,tid,low,high in (("main",5,33,42),("upper_left",6,33,44),("upper_left_replacement",7,40,50)):
            folder=focusdir/name; frames=folder/"frames"; frames.mkdir(parents=True)
            files=[]
            for i in np.flatnonzero((d.pair>=low)&(d.pair<=high)):
                panels=[panel(Image.fromarray(C.rd_image(d,i)),"Canonical signed RD"),
                    panel(overlay(i,0,focus=tid,current=True),f"T{tid} current Q"),
                    panel(overlay(i,0,focus=tid),f"T{tid} causal age-faded Q")]
                path=frames/f"Pair{d.pair[i]:03d}.png"
                C.canvas(panels,head(i),3).save(path,compress_level=2)
                files.append(path)
            export(folder,files)
        with np.load(loc/"G0/displacement_profiles.npz") as curves:
            for pair in (38,42,43):
                a=candidates[(candidates.pair==pair)&(candidates.status=="available")]
                if not len(a):
                    continue
                fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
                for r in a.itertuples():
                    key=f"p{pair}_old{r.previous_slot}_g{r.slot}"
                    v=curves["velocity"]
                    j=np.argsort(v)
                    ax.plot(v[j],curves[key][j,0],label=f"T{r.track}/G{r.slot}")
                ax.axvline(0,c="grey",ls=":")
                ax.set(title=f"Pair {pair} · matched bridge displacement",xlabel="Hypothesis velocity (km/s)",ylabel="DN/s polar-sample sum")
                ax.legend(fontsize=7)
                fig.savefig(out/f"Pair{pair:03d}_displacement_curve.png",dpi=120)
                plt.close(fig)
    pd.DataFrame(metadata).to_csv(loc/"overlay_frame_metadata.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)
