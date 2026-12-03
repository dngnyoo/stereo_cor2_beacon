"""Focus dashboards using archived candidate scores and published P04."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


def run(root):
    loc=root/"20101212"
    folder=loc/"focused"
    folder.mkdir()
    tables=[]
    for g in ("G0","G1","G2"):
        fit=pd.read_csv(loc/g/"frames.csv")
        a=pd.read_csv(loc/g/"candidate_raw_vs_s2.csv")
        a.insert(0,"input",g)
        tables.append(a[a.pair.between(33,50)])
        fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
        for m,v in fit[fit.pair.between(33,50)].groupby("mode"):
            for tile,key in zip(ax,("main_science","upper_left_science","birth")):
                tile.plot(v.pair,v[key],marker=".",label=m)
                tile.set_ylabel(key.replace("_"," "))
                tile.legend(fontsize=7)
        ax[-1].set_xlabel("RET Pair")
        fig.suptitle(f"{g} · chronological continuation and birth outcomes")
        fig.savefig(folder/f"{g}_continuation_birth_timeline.png",dpi=120)
        plt.close(fig)
    pd.concat(tables).to_csv(folder/"pairs033_050_candidates.csv",index=False)
    a=tables[2]
    a=a[a.pair==39]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,(m,v) in zip(axes.flat,a.groupby("mode")):
        for r in v.itertuples():
            win=r.reason in ("fixed","refined")
            ax.scatter(r.s2,r.absolute,c="green" if win else "black",marker="o" if r.eligible else "x")
            ax.annotate(f"T{r.track}/G{r.component}",(r.s2,r.absolute),fontsize=7)
        ax.axvline(.025,ls="--",color="red",lw=.7)
        ax.set(title=m,xlabel="S2",ylabel="Raw corridor Q")
    fig.suptitle("20101212 Pair 039 · G2/E7 · green accepted, x ineligible")
    fig.savefig(folder/"Pair039_G2_competition.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    run(Path(sys.argv[1]))
