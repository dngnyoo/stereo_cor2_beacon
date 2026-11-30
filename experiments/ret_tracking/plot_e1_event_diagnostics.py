"""Create event diagnostics from saved E1 measurements and validation tables."""
import argparse
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT

COLORS = dict(zip(METHODS,("tab:blue","tab:orange","tab:green","tab:red")))


def make(day,attempt,tag):
    root=OUT/attempt/day
    out=OUT/"visualizations"/tag/day/"event_diagnostics"
    out.mkdir(parents=True,exist_ok=False)
    table=pd.read_csv(root/"external_catalog_metrics.csv")
    geometry=pd.read_csv(root/"geometry_errors.csv")
    edges=pd.read_csv(root/"potential_many_to_many_matches.csv")
    kinematics=pd.read_csv(root/"aligned_front_kinematics.csv")
    daily=pd.read_csv(root/"daily_pipeline_summary.csv")
    times=pd.read_json(root/"runtime.json",typ="series")["stages"]
    fig,axes=plt.subplots(3,3,figsize=(16,12),layout="constrained")
    fig.suptitle(f"{day} | RET E1 event diagnostics")
    ax=axes.ravel()
    timelines=[]
    for b in METHODS:
        for recovery,style in (("OFF","--"),("ON","-")):
            dest=root/b/recovery
            evt=pd.read_csv(dest/"cme_event_catalog.csv")
            frames=pd.read_csv(dest/"cme_frame_measurements.csv")
            for row in evt.itertuples():
                y=len(timelines)
                timespan=pd.to_datetime([row.first_observed_time,row.last_observed_time],utc=True)
                ax[0].plot(timespan,[y,y],style,marker=".",color=COLORS[b])
                timelines.append(f"{b} {recovery} {row.family_id}")
            for _,g in frames.groupby("event_id"):
                ax[1].plot(pd.to_datetime(g.timestamp,utc=True),g.front_rsun,style,color=COLORS[b],alpha=.48)
    ax[0].set(title="Catalog event timelines",ylabel="Generated rows by B0–B3 / OFF–ON")
    ax[1].set(title="Segmented front height",ylabel="Solar radii")
    for b in METHODS:
        all_b=geometry[geometry.configuration.eq(b)]
        ax[2].hist(all_b.angular_iou,bins=np.linspace(0,1,11),histtype="step",label=b,color=COLORS[b])
        use=kinematics[kinematics.configuration.eq(b)]
        if "same_window_reference_kms" in use:
            ax[3].scatter(use.same_window_reference_kms,use.same_window_predicted_kms,s=14,color=COLORS[b],label=b)
    ax[2].set(title="Matched angular IoU",xlabel="Catalog-specific overlap metric")
    ax[2].legend()
    ax[3].set(title="Time-aligned front speed",xlabel="Reference slope (km/s)",ylabel="Predicted slope (km/s)")
    low,high=ax[3].get_xlim()
    ax[3].plot([low,high],[low,high],color="gray",ls=":")
    for j,b in enumerate(METHODS):
        data=table[table.configuration.eq(b)&table.recovery.eq("ON")&table.status.eq("COMPLETED")]
        ax[4].scatter(data.catalog,data.f1,color=COLORS[b],label=b)
        for k,r in enumerate(("OFF","ON")):
            row=daily[daily.configuration.eq(b)&daily.recovery.eq(r)].iloc[0]
            p=j+(k-.5)*.34
            ax[5].bar(p,row.segmented_pixels,width=.32,color=COLORS[b],alpha=.45+.55*k)
            elapsed=sum(v["wall"] for v in times[b][r].values())
            ax[6].bar(p,elapsed,width=.32,color=COLORS[b],alpha=.45+.55*k)
        group=data.set_index("catalog")
        ax[7].scatter(group.index,group.fragmented,color=COLORS[b],marker="o")
        ax[7].scatter(group.index,group.merged,color=COLORS[b],marker="x")
    ax[4].set(title="Catalog-relative F1 | recovery ON",ylim=(0,1.05))
    ax[4].legend()
    ax[5].set(title="Segmented family-pixels | OFF / ON",xticks=range(4),xticklabels=METHODS)
    ax[6].set(title="Saved-input downstream time | OFF / ON",ylabel="Seconds",xticks=range(4),xticklabels=METHODS)
    ax[7].set(title="Multiple edges | ON",ylabel="Reference fragments (o), prediction merges (x)")
    selected=edges[edges.configuration.eq("B2")&edges.recovery.eq("ON")]
    if len(selected):
        ref={s:i for i,s in enumerate(selected.reference_id.unique())}
        pred={s:i for i,s in enumerate(selected.event_id.unique())}
        for line in selected.itertuples():
            ax[8].plot([0,1],[ref[line.reference_id],pred[line.event_id]],color=COLORS["B2"],alpha=max(.15,line.iou))
        ax[8].set(xticks=[0,1],xticklabels=["Reference","Prediction"])
    ax[8].set(title="B2 ON | eligible candidate edges")
    for a in (ax[0],ax[1]):
        a.tick_params(axis="x",rotation=20)
    fig.savefig(out/"event_diagnostics.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--attempt",required=True)
    p.add_argument("--export-id",required=True)
    a=p.parse_args()
    make(a.day,a.attempt,a.export_id)
