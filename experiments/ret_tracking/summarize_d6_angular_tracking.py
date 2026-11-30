"""Summarize diagnostic identity changes using archived B2 masks after tracking."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d6_angular_gaussian_tracking import DAYS, D2I, OUT
from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume


def summarize(root):
    daily=[]
    for d in DAYS:
        table=pd.read_csv(root/d/"daily_tracking_summary.csv")
        patches=pd.read_csv(root/d/"patch_ownership_summary.csv")
        target=patches.loc[patches.subset.eq("EVALUATION"),"frame"].unique()
        events=pd.read_csv(D2I/"tables"/f"{d}_events.csv.gz")
        counts=events.loc[events.t_idx.isin(target),"event"].value_counts()
        table.loc[table.method.eq("B2"),"target_births"]=counts.get("BIRTH",0)
        table.loc[table.method.eq("B2"),"terminations"]=counts.get("TERMINATED",0)
        daily.append(table.assign(date=d))
    pd.concat(daily,ignore_index=True).to_csv(root/"daily_tracking_summary.csv",index=False)
    day=root/"20101212"
    rows=pd.read_csv(day/"reference_fragmentation_diagnostics.csv")
    measurements=pd.read_csv(day/"leading_front_measurements.csv")
    rsun=load_st0_volume("20101212")["rsun_px"]
    all_frames,summary,kinematics=[],[],[]
    for (method,rule),group in rows.groupby(["method","rule"]):
        for part in ("outer","trailing","combined"):
            g=group.copy()
            g["retained"]=g[f"{part}_retained"] if part!="combined" else g.outer_retained+g.trailing_retained
            g=g[g.retained>0]
            if g.empty:
                continue
            dominant=(g.sort_values(["pair","retained","track_id"],ascending=[True,False,True])
                        .drop_duplicates("pair").sort_values("pair"))
            all_frames.extend(dominant.assign(part=part).to_dict("records"))
            ids=dominant.track_id.to_numpy()
            summary.append(dict(method=method,rule=rule,part=part,
                any_overlap_tracks=g.track_id.nunique(),dominant_tracks=dominant.track_id.nunique(),
                dominant_switches=np.count_nonzero(ids[1:]!=ids[:-1]),dominant_frames=len(dominant),
                retained=g.retained.sum(),dominant_retained=dominant.retained.sum(),
                competitor_absorbed_dominant=dominant.competitor_absorbed.sum()))
            if part=="outer":
                for tid,t in dominant.groupby("track_id"):
                    r=compute_track_kinematics(t.time_unix.tolist(),t.outer_leading_r_px.tolist(),[True]*len(t),rsun)
                    r.pop("v_front_kms_series")
                    kinematics.append(dict(method=method,rule=rule,track_id=tid,**r))
    pd.DataFrame(all_frames).to_csv(root/"reference_dominant_tracks_by_frame.csv",index=False)
    pd.DataFrame(summary).to_csv(root/"reference_identity_summary.csv",index=False)
    pd.DataFrame(kinematics).to_csv(root/"reference_dominant_outer_kinematics.csv",index=False)
    stability=[]
    for d in DAYS:
        h=pd.read_csv(root/d/"angular_tracking_history.csv")
        for (m,tid),g in h[h.observed].groupby(["method","track_id"]):
            delta=np.abs(circular_pa_diff_deg(g.center.to_numpy()[1:],g.center.to_numpy()[:-1]))
            stability.append(dict(date=d,method=m,track_id=tid,n=len(g),median_deg=np.median(delta) if len(delta) else np.nan,
                                 peak_deg=delta.max(initial=0.)))
    pd.DataFrame(stability).to_csv(root/"angular_stability_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    summarize(OUT/p.parse_args().run_id)
