"""Summarize motion, current-frame support, and path overlap diagnostics."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d9_spatiotemporal_ridges import OUT,BASE,VIEWS
from experiments.ret_tracking.d9_outward_ridges import radial_peaks


def summarize(root):
    paths=pd.read_csv(root/"path_summary.csv")
    subset=paths.query("outward_over_one_bin and n>=3").copy()
    for key in ("st0_positive","patch_supported"):
        subset[key+"_fraction"]=subset[key]/subset.n
    summary=[]
    for (day,method,setting,stage),g in subset.groupby(["date","method","setting","pass_id"]):
        summary.append(dict(date=day,method=method,setting=setting,pass_id=stage,paths=len(g),
            median_duration_sec=g.duration_s.median(),median_speed_kms=g.speed_kms.median(),
            median_mean=g["mean"].median(),median_n=g.n.median(),
            median_st0_fraction=g.st0_positive_fraction.median(),patch_point_fraction=g.patch_supported.sum()/g.n.sum(),
            no_patch_fraction=g.patch_supported.eq(0).mean(),cumulative_duration_corr=g.duration_s.corr(g.cumulative),
            mean_duration_corr=g.duration_s.corr(g["mean"])))
    pd.DataFrame(summary).to_csv(root/"path_quality_summary.csv",index=False)
    pd.read_csv(root/"path_score_diagnostics.csv").groupby(["date","window","pass_id"])[
        ["cumulative","mean","duration_s","net_px"]].median().to_csv(root/"duration_sensitivity.csv")
    # Score whether matched reference masks are intersected, without assigning CME membership.
    matched=pd.read_csv(root/"reference_path_comparison.csv").merge(paths[["path_id","pass_id","outward_over_one_bin","n"]],
                                                                 on="path_id",validate="many_to_one")
    matched["structure"]=np.where(matched.reference_owner==9,"T9 trailing","T7/T8 outer")
    matched=matched.query("outward_over_one_bin and n>=3")
    grouped=matched.groupby(["method","setting","pass_id","structure"])
    grouped.agg(paths=("path_id","nunique"),frames=("pair","nunique"),point_intersections=("pair","size")).to_csv(
        root/"reference_path_overlap_summary.csv")
    all_max=[]
    for day in VIEWS:
        with np.load(BASE/day/"evidence_volume.npz") as z:
            evidence,valid=z["evidence"],z["spatial_valid"]
            usable=z["observation_available"]&~z["qc_excluded"]
            pairs,radii=z["pair_index"],z["radius_px"]
            for pa in range(evidence.shape[1]):
                for i,p in enumerate(evidence[:,pa]):
                    if not usable[i]:
                        continue
                    for j in radial_peaks(p,valid[i,pa]):
                        if p[j]<1.5:
                            bins=slice(max(0,j-1),j+2)
                            all_max.append((day,i,pairs[i],pa,j,radii[j],p[j],
                                            np.where(valid[i,pa,bins],p[bins],0).sum()))
    header=["date","frame","pair","pa","radial_bin","radius_px","height","local_three_bin_mass"]
    pd.DataFrame(all_max,columns=header).to_csv(root/"positive_radial_maxima_below_1_5.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    summarize(OUT/p.parse_args().run_id)
