"""Compare the standalone outward-only path with the original S0 path."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking.run_d23_static_ablation import OUT, base
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=("S0","S1"),required=True)
    cli.add_argument("--run-id",default="v01")
    args=cli.parse_args()
    root=OUT/args.run_id
    rows=[]
    for day, pair in (("20101212",36),("20240503",121),("20240510",134)):
        with np.load(base.OUT/"v01"/day/"inputs.npz") as f:
            i=int(np.flatnonzero(f["pair"]==pair)[0])
            p,v,r,t,rs=f["polar"][0],f["polar_valid"],f["radius_px"],f["ts"],float(f["rsun"])
        win,seg=get_trailing_window_indices(t,i,6.)
        tick=perf_counter()
        result=compute_d1f_volumes_at_t(p,v,r,t,i,win,base.VELOCITY,rs,3.,
                                      outward_only=args.mode=="S1")
        runtime=perf_counter()-tick
        proj=np.nanmax(result["d_neff"],axis=-1,initial=-np.inf)
        rows.append(dict(date=day,pair=pair,support=len(win),seconds=runtime,
                         mass=float(np.maximum(proj[v[i].T],0).sum(dtype=np.float64)),
                         rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    with (root/f"benchmark_{args.mode}.json").open("x") as f:
        json.dump(rows,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
