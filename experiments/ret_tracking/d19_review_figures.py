"""Supplementary D19 views of saved fits and model selection diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import run_d18_pa_time_fitting as d18
from experiments.ret_tracking.run_d19_loss_selection import LOSSES, MODELS, KINDS, FOCUS, source


def focus_comparisons(root):
    out=root/"diagnostics"
    z,_,times,_,projection,_,status=source("20101212")
    use=np.flatnonzero(status.segment==status.loc[status.pair==36,"segment"].iloc[0])
    data=d18.Inputs("20101212")
    with np.load(d18.OUT/"v01/20101212/M1/sum_O2_ownership.npz") as f:
        baseline=f["patch_owners"]
    primary=root/"focus"
    for loss in LOSSES:
        g,axes=plt.subplots(2,4,figsize=(16,6),layout="constrained")
        for j,kind in enumerate(KINDS):
            with np.load(primary/kind/"M1"/loss/"fit_and_ownership.npz") as f:
                pred=f["reconstruction"][3,use]
            obs=projection[kind][use]
            diff=obs-pred
            boundary=np.nanmax(abs(diff)) or 1
            scale=raw.norm(np.r_[obs.ravel(),pred.ravel()])
            for k,(x,title) in enumerate(((obs,"Raw"),(pred,"Reconstruction"),(diff,"Signed residual"),
                                         (np.maximum(diff,0),"Positive residual"))):
                ax=axes[j,k]
                m=raw.time_plot(ax,times[use],z["pa_deg"],x,scale,f"{kind} | {title}","PA [deg]")
                if k==2:
                    m.set_norm(TwoSlopeNorm(vmin=-boundary,vcenter=0,vmax=boundary))
                    m.set_cmap(plt.cm.RdBu_r.with_extremes(bad="#8b96a2"))
                g.colorbar(m,ax=ax,label="RET projection score")
        g.suptitle(f"M1 {loss}, K3 | Shared absolute scale per projection | No saturation")
        g.savefig(out/f"{loss}_sum_max_comparison.png",dpi=115)
        plt.close(g)
    g,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for j,loss in enumerate(("L0","L3")):
        with np.load(primary/"sum"/"M1"/loss/"fit_and_ownership.npz") as f:
            predicted=f["reconstruction"][4,use]
        obs=projection["sum"][use]
        scale=raw.norm(np.r_[obs.ravel(),predicted.ravel()],True)
        for k,(mat,title) in enumerate(((obs,"Raw"),(predicted,"Fit"),(np.maximum(obs-predicted,0),"Positive residual"))):
            ax=axes[j,k]
            m=raw.time_plot(ax,times[use],z["pa_deg"],mat,scale,f"{loss} | {title}","PA [deg]")
            g.colorbar(m,ax=ax,label="Original RET score")
    g.suptitle("Sum M1 K4 | Supplementary log display | Original values retained")
    g.savefig(out/"weak_structure_log_display.png",dpi=125)
    plt.close(g)
    owner={}
    for loss in LOSSES:
        with np.load(primary/"sum"/"M1"/loss/"fit_and_ownership.npz") as f:
            owner[loss]=f["patch_owners"][3]
    panels=[]
    for pair in FOCUS:
        i=np.flatnonzero(z["pair_index"]==pair)[0]
        rd=fig.rd_image(data,i)
        det=data.states[i]==1
        panels.extend([fig.panel(Image.fromarray(rd),f"Pair {pair:03d} | RD"),
                       fig.panel(fig.patch_overlay(rd,det),"Original P04"),
                       d18.view_patch(rd,det,baseline[i],0,"D18 M1 sum O2 K3")])
        panels.extend(d18.view_patch(rd,det,owner[loss][i],3,f"D19 M1 sum O2 K3 | {loss}") for loss in LOSSES)
    fig.canvas(panels,"Representative 2010 observations | Retrospective | Independent IDs between panels",7).save(out/"event_comparisons.png")


    # These are the three isolated detections visible on the archived Pair036 RD.
    patch_ids=[8*64+48,8*64+49,9*64+48]
    rows=[]
    for kind in KINDS:
        for model in MODELS:
            for loss in LOSSES:
                table=pd.read_csv(primary/kind/model/loss/"patches.csv.gz")
                table=table[(table.pair==36)&table.patch_id.isin(patch_ids)]
                assert len(table)==9*len(patch_ids)
                rows.append(table.assign(projection=kind,model=model,loss=loss))
    pd.concat(rows,ignore_index=True).to_csv(out/"Pair036_isolated_detection_ownership.csv",index=False)
    synthetic=pd.read_csv(root/"synthetic/synthetic.csv")
    keep=synthetic[(synthetic.k==2)&(synthetic.model=="M1")&
                   synthetic.case.str.startswith("internal_weak_")].copy()
    keep["ratio"]=keep.case.str.rsplit("_",n=1).str[-1].astype(float)
    g,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for loss,values in keep.groupby("loss"):
        values=values.sort_values("ratio")
        for ax,key,title in zip(axes,("secondary_capture","main_cross_capture"),
                                ("Weak component evidence captured","Main CME mass in the same candidate")):
            ax.plot(values.ratio,values[key],"o-",label=loss)
            ax.set(xlabel="Weak-to-strong amplitude ratio",ylabel="Evidence fraction",title=title)
    axes[0].legend()
    g.savefig(out/"synthetic_weak_ratio.png",dpi=130)
    plt.close(g)


def all_segments(root):
    for day in raw.DAYS:
        for kind in KINDS:
            for model in MODELS:
                folders=root/day/kind/model
                tables={name:pd.read_csv(folders/name/"loss_curve.csv") for name in LOSSES}
                segments=sorted(tables["L0"].segment.unique())
                g,axes=plt.subplots(len(segments),2,figsize=(10,2.3*len(segments)),squeeze=False,layout="constrained")
                for row,s in enumerate(segments):
                    for name,table in tables.items():
                        tab=table[table.segment==s]
                        axes[row,0].plot(tab.k,tab.relative,"o-",label=name)
                        axes[row,1].plot(tab.k,tab.zero_normalized_improvement,"o-",label=name)
                    axes[row,0].set(ylabel=f"Segment {s}",xticks=range(9))
                    axes[row,1].set(xticks=range(9))
                axes[0,0].set_title("Relative improvement")
                axes[0,1].set_title("Zero-model-normalized improvement")
                axes[0,1].legend(ncol=4)
                g.suptitle(f"{day} {kind} {model} | Nested improvement by observation segment")
                g.savefig(folders/"segment_improvements.png",dpi=120)
                plt.close(g)


if __name__=="__main__":
    import argparse
    from experiments.ret_tracking.run_d19_loss_selection import OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("focus","segments"))
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    (focus_comparisons if args.stage=="focus" else all_segments)(OUT/args.run_id)
