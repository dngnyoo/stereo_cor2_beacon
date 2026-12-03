"""Focused PA profiles, exact G=B intersections and stage outcomes."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d33_inputs import load, records
from experiments.ret_tracking.d36_fit import support


def draw(root):
    loc = root/"20101212"
    out = loc/"figures"
    out.mkdir()
    d,*_ = load("20101212","B2-100")
    history = records(loc/"fitting/search.jsonl.gz")
    t = pd.read_csv(loc/"diagnostics/upper_left_stage_audit.csv")
    for pair in (36,37,42,43):
        fig, axes = plt.subplots(3,2,figsize=(13,10),layout="constrained")
        for ax,mode in zip(axes.flat,("E0","F3-0","E2","E3","E5","E7")):
            h = next(a for a in history if a["pair"]==pair and a["mode"]==mode)
            y = d.projection[h["frame"]]
            b = h["b"]
            g = profiles(np.asarray(h["p"]).reshape(-1,3),d.pa)
            ax.plot(d.pa,y,color="black",label="Observed")
            ax.plot(d.pa,y-b-g.sum(axis=0),color="grey",lw=.8,label="Signed residual")
            ax.axhline(b,color="black",ls=":",label=f"B={b:.2f}")
            ax.axvspan(20,80,color="gold",alpha=.11)
            for j,(p,v) in enumerate(zip(h["p"],g)):
                c = f"C{j}"
                ax.plot(d.pa,v,c=c,lw=1.1,label=f"G{j} · M={h['mass'][j]:.0f}")
                ax.axvline(p[0],c=c,lw=.7)
                for mult,style in ((1,"--"),(2,":"),(np.sqrt(2*np.log(2)),"-.")):
                    for sign in (-1,1):
                        ax.axvline((p[0]+sign*mult*p[1])%360,c=c,ls=style,lw=.55)
                if b>0 and p[2]>b:
                    w = p[1]*np.sqrt(2*np.log(p[2]/b))
                    if w<180:
                        ax.scatter((np.array([-w,w])+p[0])%360,[b,b],c=c,s=16,zorder=5)
                if mode in ("E3","E5","E7"):
                    mask = support(p,b,d.pa,"background")
                    ax.fill_between(d.pa,0,1,where=mask,transform=ax.get_xaxis_transform(),color=c,alpha=.08)
            ax.set(title=f"{mode} · K={h['k']} · R={h['r']:.5f}",xlim=(0,360),xlabel="PA (deg)")
            ax.legend(ncol=3,fontsize=7)
        fig.suptitle(f"Pair {pair:03d} · G=B markers · ±σ dashed · ±2σ dotted · FWHM dash-dot")
        fig.savefig(out/f"Pair{pair:03d}_dashboard.png",dpi=110)
        plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for label in ("O0","E2","E3","E5","E7","F3-0"):
        a = t[(t["mode"]==label)&(t.region=="upper_left")]
        for ax,key in zip(axes.flat,("k","q","science","pending")):
            ax.plot(a.pair,a[key],marker=".",label=label.replace("O0","E0"))
            ax.set(xlabel="Pair",title=key)
            ax.legend(fontsize=8)
    fig.savefig(out/"upper_left_timeline.png",dpi=110)
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]))
