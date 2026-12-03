"""Within-observation displacement sweep at the motivating Pair 038."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d39_review import tile
from experiments.ret_tracking.d40_review import C,export
from experiments.ret_tracking.run_d40 import Inputs


def run(root):
    day="20101212"
    pair=38
    loc=root/day
    d=Inputs(day)
    i=int(np.flatnonzero(d.pair==pair)[0])
    base=loc/"G0"
    out=loc/"focused"/"Pair038_displacement_scan"
    path=out/"frames"; path.mkdir(parents=True)
    with np.load(base/"direct_bridge_arrays.npz") as f:
        b=f["p38_old1_c1"]
        current=f["p38_g0_positive"]
    with np.load(base/"displacement_profiles.npz") as f:
        v=f["velocity"]; data=f["p38_old1_g0"]
    a,r=np.indices(b.shape,dtype=float)
    scale=float(np.nanpercentile(current[current>0],99.)) or 1.
    frames=[]; rows=[]
    for j,k in enumerate(np.argsort(v)):
        speed=v[k]
        shift=kms_to_px_per_sec(float(speed),d.rsun)*d.meta.current_rd_seconds.iloc[i]/np.diff(d.rad).mean()
        z=map_coordinates(b,[a,r-shift],order=1,mode="constant",cval=np.nan,prefilter=False)
        match=np.minimum(z,current)
        views=[tile(b,"Actual C1 bridge",scale),tile(z,"Radially displaced bridge",scale),
            tile(current,"Current G0 positive RD",scale),tile(match,"Matched current polarity",scale)]
        p=path/f"Hypothesis{j:03d}.png"
        C.canvas(views,f"Pair 038 / T5–G0 | {speed:.0f} km/s | raw overlap {data[k,0]:.2f} DN/s sample-sum",2).save(p,compress_level=2)
        frames.append(p)
        rows.append(dict(order=j,velocity=speed,shift_bins=shift,overlap=data[k,0],filename=p.name))
    export(out,frames)
    pd.DataFrame(rows).to_csv(out/"hypothesis_manifest.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
