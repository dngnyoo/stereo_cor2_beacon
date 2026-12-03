"""Quantitative summaries and local-peak measurements for D38."""
import argparse
import ast
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import find_peaks, peak_widths

from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.d38_review import TOPICS
from experiments.ret_tracking.run_d38 import OUT,WEDGES


def peaks(radius,y):
    if not np.any(y>0):
        return []
    padded=np.r_[0.,y,0.]
    idx,pr=find_peaks(padded,prominence=0,plateau_size=True)
    width,_,_,_=peak_widths(padded,idx,rel_height=.5,
        prominence_data=(pr["prominences"],pr["left_bases"],pr["right_bases"]))
    rows=[]
    for j,k in enumerate(idx):
        rows.append(dict(peak_radius=radius[k-1],peak=float(y[k-1]),relative_peak=float(y[k-1]/y.max()),
            prominence=pr["prominences"][j],width_px=width[j]*np.diff(radius).mean(),
            base_inner=padded[pr["left_bases"][j]],base_outer=padded[pr["right_bases"][j]],
            plateau_bins=pr["plateau_sizes"][j]))
    return rows


def summarize(root):
    overview=[]
    bridge=[]
    for day in d29.DAYS:
        obs=pd.read_csv(root/day/"bridge/shared_rd_observations.csv")
        for kind,a in (("all",obs[obs.frame>0]),("target",obs[(obs.frame>0)&obs.target])):
            bridge.append(dict(date=day,subset=kind,adjacent=len(a),shared=int(a.exact_shared.sum()),
                available=int((a.status=="available").sum()),same_utc_different=int((a.status=="same_utc_different_original").sum()),
                transitions=int(a.transition.sum()),resets=int(a.reset.sum())))
        for group in ("G0","G1","G2") if day=="20101212" else ("G0","G1"):
            loc=root/day/group
            frame=pd.read_csv(loc/"frames.csv")
            a=pd.read_csv(loc/"maximum_relative_candidates.csv")
            target=frame[frame.target&frame.valid]
            table=target.groupby("mode",as_index=False).agg(frames=("pair","size"),birth=("birth","sum"),
                continuation=("continuation","sum"),expiry=("expiry","sum"),science=("science","sum"),
                pending=("pending","sum"),delayed=("delayed","sum"),main=("main_science","sum"),
                upper_left=("upper_left_science","sum"),median_update_ms=("seconds",lambda x:x.median()*1000),
                p95_update_ms=("seconds",lambda x:x.quantile(.95)*1000),max_update_ms=("seconds",lambda x:x.max()*1000))
            overview.extend(table.assign(date=day,input=group).to_dict("records"))
            table.to_csv(loc/"tracking_summary.csv",index=False)
            with np.load(loc/"radial_profiles.npz") as arc:
                rr=arc["radius"]
                plist=[]
                for row in a.itertuples(index=False):
                    key=f"p{row.pair}_{row.mode}_t{row.track}_g{row.component}"
                    if key not in arc:
                        continue
                    for peak in peaks(rr,arc[key]):
                        plist.append(dict(mode=row.mode,pair=row.pair,track=row.track,slot=row.component,
                            predicted=row.predicted_px,nearest_max=row.nearest_max,**peak))
                pd.DataFrame(plist).to_csv(loc/"radial_maxima_audit.csv",index=False)
            a[a.reason.isin(["fixed","refined","adaptive"])].to_csv(loc/"continuation_comparison.csv",index=False)
            original=a[a["mode"]=="M0"].copy()
            original["denominator_positive"]=original.e_max>1e-12
            original["relative_over_one"]=original.relative>1
            original["relative_over_one_significant"]=original.relative>1+1e-10
            original["maximizing_bins"]=original.maxima.apply(lambda s:len(ast.literal_eval(s)))
            original.to_csv(loc/"original_history_relative_audit.csv",index=False)
    pd.DataFrame(bridge).to_csv(root/"shared_rd_summary.csv",index=False)
    pd.DataFrame(overview).to_csv(root/"tracking_summary.csv",index=False)


def verify(root):
    result=[]
    for day,n in (("20101212",33),("20240503",43),("20240510",43)):
        for topic in TOPICS if day=="20101212" else TOPICS[:5]:
            loc=root/day/"animations"/topic
            timeline=pd.read_csv(loc/"target_manifest.csv")
            names=timeline.filename.tolist()
            assert len(names)==n and timeline.pair.is_monotonic_increasing and timeline.pair.is_unique
            assert pd.to_datetime(timeline.utc,utc=True).is_monotonic_increasing
            assert pd.to_datetime(timeline.utc,utc=True).dt.strftime("%Y%m%d").eq(day).all()
            qc=int(timeline.qc.isin(["GLOBAL_ACTIVATION","SPATIAL_QC"]).sum())
            assert day!="20240510" or qc==12
            assert sorted(f.name for f in (loc/"frames").glob("*.png"))==sorted(names)
            with Image.open(loc/"tracking.gif") as im,ZipFile(loc/"tracking.zip") as archive:
                assert im.n_frames==n and archive.namelist()==names and archive.testzip() is None
                assert all(archive.read(p)==(loc/"frames"/p).read_bytes() for p in names)
            assert (loc/"contact_sheet.png").is_file()
            result.append(dict(date=day,topic=topic,frames=n,qc_excluded=qc,exact=True))
        causal=pd.read_csv(root/day/"G0/causality.csv")
        assert len(causal)==26 and causal.exact.all()
    pd.DataFrame(result).to_csv(root/"verified_exports.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    (verify if args.verify else summarize)(OUT/args.run_id)
