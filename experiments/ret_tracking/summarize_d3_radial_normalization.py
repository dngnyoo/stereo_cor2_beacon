"""Compare archived R0 and summarize positive projection changes without refitting."""
import argparse
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.run_d3_radial_normalization import D2I, DETECTION, OUT


def summarize(day):
    folder=OUT/day
    with np.load(folder/"projections.npz") as f, np.load(D2I/"arrays"/f"{day}_diagnostic_evidence.npz") as old:
        maps,radius=f["maps"],f["radius"]
        np.testing.assert_array_equal(np.isfinite(maps[:,0]),old["valid"])
        np.testing.assert_array_equal(np.nan_to_num(maps[:,0]),old["maps"][:,0])
    meta=json.loads((folder/"run.json").read_text())
    scales=pd.read_csv(folder/"scales.csv")
    meta["references"]=[float(scales.loc[scales[f"supported_R{k}"],c].median()) for k,c in ((1,"p95"),(2,"mad"))]
    meta["r0_projection_exact_frames"]=len(maps)
    (folder/"run.json").write_text(json.dumps(meta,indent=2)+"\n")

    obs=pd.read_csv(folder/"observations.csv")
    m=pd.read_csv(folder/"metrics.csv")
    targets=m[m.subset.eq("target")]
    keys=["positive_mean","p95","peak","out_mean","static_mean","diff_mean","velocity","peak_r","above_legacy_raw_1_5"]
    targets.groupby(["region","variant"])[keys].median().to_csv(folder/"regional_medians.csv")
    rows=[]
    for i in np.flatnonzero(obs.warmup_or_eval.eq("EVALUATION")):
        for k,mapped in enumerate(maps[i]):
            hot=mapped>=1.5
            padded=np.pad(hot,((0,0),(1,1)),constant_values=False)
            neighbors=np.zeros_like(hot)
            for pa,rad in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
                neighbors |= np.roll(padded,(pa,rad),axis=(0,1))[:,1:-1]
            rows.append(dict(pair=obs.pair_index.iloc[i],variant=f"R{k}",qc=obs.observation_status.iloc[i],
                             isolated_bins=int((hot&~neighbors).sum()), bins=int(hot.sum())))
    pd.DataFrame(rows).to_csv(folder/"isolated_bins.csv",index=False)
    if day=="20101212":
        # Check two raw-RD features independently of the saved RET seed radii.
        checks=[]
        for pair,lo,hi in ((37,72,84),(41,107,122.5)):
            i=int(np.flatnonzero(obs.pair_index.eq(pair))[0])
            mask=(radius >= lo)&(radius <= hi)
            for k in range(3):
                values=maps[i,k,85:116][:,mask]
                finite=values[np.isfinite(values)]
                checks.append(dict(pair=pair,pa_min=85,pa_max=115,r_min=lo,r_max=hi,variant=f"R{k}",
                                   valid=len(finite),mean=float(finite.mean()),p95=float(np.percentile(finite,95)),
                                   peak=float(finite.max())))
        pd.DataFrame(checks).to_csv(folder/"rd_front_checks.csv",index=False)
        plot_relative_contrast(folder, m)
    print(day,"archived R0 projection exact for",len(maps),"observations",flush=True)


def plot_relative_contrast(folder, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = ["outer_reference", "trailing_reference", "background"]
    selected = metrics[metrics.pair.between(36,43) & metrics.region.isin(regions)]
    scores = selected.pivot(index=["pair","variant"],columns="region",values="p95")
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,other in zip(axes,regions[1:]):
        ratio = (scores.outer_reference/scores[other]).unstack("variant")
        for variant in ratio:
            ax.plot(ratio.index,ratio[variant],".-",label=variant)
        ax.axhline(1.,color="gray",ls="--",lw=1)
        ax.set(xlabel="Pair",ylabel="Ratio of regional positive RET P95",
               title=f"Outer / {other.replace('_',' ')}")
        ax.legend()
    fig.suptitle("2010-12-12 | Relative contrast (independent of fixed display scale)")
    fig.savefig(folder/"relative_contrast.png",dpi=125)
    plt.close(fig)


def verify_exports(day):
    folder=OUT/day/"visualization"
    manifest=pd.read_csv(folder/"manifest.csv")
    assert pd.to_datetime(manifest.timestamp,utc=True).is_monotonic_increasing
    n=len(manifest)
    files=[str(getattr(row,key)) for row in manifest.itertuples() for key in ("cartesian","polar")]
    for name in files:
        with Image.open(folder/name) as png:
            png.verify()
    for name in ("cartesian","polar"):
        with Image.open(folder/f"{name}.gif") as gif:
            assert gif.n_frames==n
            for i in range(n):
                gif.seek(i)
                gif.load()
    with ZipFile(folder/"PNG_frames.zip") as archive:
        assert archive.namelist()==[*files,"manifest.csv"]
        assert archive.testzip() is None
    print(day,"validated",n,"GIF frames/view and",2*n,"archived PNGs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=list(DETECTION))
    p.add_argument("--exports",action="store_true")
    args=p.parse_args()
    (verify_exports if args.exports else summarize)(args.day)
