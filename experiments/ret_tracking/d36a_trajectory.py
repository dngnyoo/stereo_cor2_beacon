"""Explain one archived Pair 038 winner using the original D1-F interpolation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d32_initial import STATIC
from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.run_d36a import DAY, utc


def run(root):
    with np.load(d29.base.D22/DAY/"inputs.npz") as raw, np.load(STATIC/"v01"/DAY/"S0-P/evidence.npz") as static:
        i=int(np.flatnonzero(raw["pair"]==38)[0])
        k=124
        radius=raw["radius_px"]
        j=int(np.argmin(abs(radius-79.285)))
        ts=raw["ts"]
        win,_=get_trailing_window_indices(ts,i,6.)
        dt=ts[win]-ts[i]
        velocity=static["velocity"][i,k,j]
        rt=radius[j]+kms_to_px_per_sec(float(velocity),float(raw["rsun"]))*dt
        rho=static["rho_opt"][i,k,j]
        rad=np.full_like(rt,rho)

        def samples(position, values):
            idx=(position-radius[0])/(radius[1]-radius[0])
            lo=np.clip(np.floor(idx).astype(int),0,len(radius)-2)
            frac=np.clip((idx-lo).astype(np.float32),0,1)
            return (1-frac)*values[win,lo,k]+frac*values[win,lo+1,k]

        positive=raw["polar"][0]
        support=(rt>=radius[0])&(rt<=radius[-1])&(samples(rt,raw["polar_valid"].astype(np.float32))>=.5)
        weight=np.where(support,np.exp(dt/(3*3600)),0.)
        ne=weight.sum()**2/(weight@weight)
        moving=samples(rt,positive)
        stationary=samples(rad,positive)
        contribution=moving*weight/np.sqrt(ne)
        static_contribution=stationary*weight/np.sqrt(ne)
        np.testing.assert_allclose(contribution.sum(),static["outward"][i,k,j],rtol=1e-5)
        np.testing.assert_allclose(static_contribution.sum(),static["static"][i,k,j],rtol=1e-5)
        pd.DataFrame(dict(pair=raw["pair"][win],utc=[utc(t) for t in raw["timestamp_ns"][win]],
            dt_seconds=dt,path_radius=rt,static_radius=rho,velocity=velocity,supported=support,
            temporal_weight=weight,path_positive=moving,static_positive=stationary,
            outward_contribution=contribution,static_contribution=static_contribution)).to_csv(
            root/"Pair038_winning_trajectory.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
