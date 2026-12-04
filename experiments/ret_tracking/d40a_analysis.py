"""Spatial diagnostics using only compatible support comparisons."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.d39_accumulate import radial,circular
from experiments.ret_tracking.d40a_audit import Audit,DAY,D40,OUT

PATHS={
 "D29":"ret_d29_mass_constrained_gaussian/v01/20101212/animations/profiles/frames/Pair038.png",
 "D36":"ret_d36_sequential_angular_exclusion/v01/20101212/animations/gaussian_rd/frames/Pair038.png",
 "D36-A":"ret_d36a_lifecycle_ownership_audit/v01/figures/Pair038_dashboard.png",
 "D38":"ret_d38_maximum_relative_continuation/v01/20101212/figures/Pair038_polarity_bridge.png",
 "D39":"ret_d39_patch_free_accumulation/v01/20101212/focused/main_m4/frames/Pair038.png",
 "D40":"ret_d40_negative_bridge_tracking/v01/20101212/animations/presentation_overlay/frames/Pair038.png",
}


def run(root):
    a=Audit()
    d=a.d
    loc=root/DAY
    counts=[]; per_pa=[]
    for pair in (38,39,40):
        i=int(np.flatnonzero(d.pair==pair)[0])
        z=a.frame(i); data=z["fields"]
        mask=a.roi
        target_slot=z["slot"]
        m=z["model"]; w=m["w"][target_slot]
        yc=d.projection[i]
        for angle in range(len(d.pa)):
            per_pa.append(dict(pair=pair,pa=d.pa[angle],within_roi=bool(mask[angle].any()),
                y=yc[angle],denominator=max(yc[angle],float(m["g"][:,angle].sum()+m["b"])) if np.isfinite(yc[angle]) else None,
                target_q_weight=w[angle],other_q_weight=m["w"][:,angle].sum()-w[angle],
                background=m["bg"][angle],unexplained=m["un"][angle],fit_residual=yc[angle]-m["b"]-m["g"][:,angle].sum()))
        neg=np.nansum(data["negative_rd"][mask])
        pos=np.nansum(data["positive_rd"][mask])
        usable=mask&np.isfinite(data["ret"])
        static_loss=usable&(data["signed_ret"]<=0)&(data["outward"]>0)
        support=np.where(mask,data["ret"],np.nan)
        target=np.where(mask,data["target_q"],np.nan)
        c=z["params"][target_slot,0]
        sigma=z["params"][target_slot,1]
        x=abs((d.pa-c+180)%360-180)
        counts.append(dict(pair=pair,negative_share=neg/(neg+pos),
            positive_rd_at_static_zero=float(np.nansum(data["positive_rd"][static_loss])/pos),
            positive_rd_where_preprocessed_zero=float(np.nansum(data["positive_rd"][mask&(data["preprocessing"]<=0)])/pos),
            roi_ret_outside_target_1sigma=float(np.nansum(support[x>sigma])/np.nansum(support)),
            roi_ret_beyond_target_2sigma=float(np.nansum(support[x>2*sigma])/np.nansum(support)),
            target_q_mass_beyond_sigma=float(np.nansum(target[x>sigma])/np.nansum(target)),
            ret_arc80=circular(np.nansum(support,axis=1),d.pa)["w80"],target_q_arc80=circular(np.nansum(target,axis=1),d.pa)["w80"]))
        for name,f in data.items():
            if name in ("signed_rd","signed_ret"):
                continue
            di=radial(np.nansum(np.where(mask,f,np.nan),axis=0),d.rad)
            peak=di["peak"]
            idx=np.unravel_index(np.nanargmax(np.where(mask,f,np.nan)),f.shape) if np.isfinite(f[mask]).any() else None
            counts[-1].update({f"{name}_radial_peak":peak,f"{name}_radial_centroid":di["centroid"],
                f"{name}_peak_pa":d.pa[idx[0]] if idx else None,f"{name}_peak_radius":d.rad[idx[1]] if idx else None})
        for key,q in z["cart"].items():
            if key=="signed":
                continue
            value=q[a.cart_roi]
            above=value>=.25*np.nanmax(q)
            counts[-1][f"direct_{key}_roi_pixels_ge_25pct"]=int(above.sum())
            counts[-1][f"direct_{key}_roi_mass"]=float(np.nansum(value))
    pd.DataFrame(counts).to_csv(loc/"focus_spatial_distribution.csv",index=False)
    pd.DataFrame(per_pa).to_csv(loc/"angular_original_ownership.csv",index=False)
    rows=[]
    for source,path in PATHS.items():
        v=D40.parent.parent/path
        assert v.is_file(),v
        rows.append(dict(experiment=source,absolute_path=str(v.resolve())))
    pd.DataFrame(rows).to_csv(loc/"prior_visualization_inventory.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id)
