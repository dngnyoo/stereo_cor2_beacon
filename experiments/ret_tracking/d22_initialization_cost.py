"""Measure initial state allocation and matched replay scaling apart from export."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import resource

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d22_online_ret import OUT, VELOCITY
from experiments.ret_tracking.d22_online_evidence import OutwardState
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.render_raw_evidence_projections import sha, ROOT


def run(root):
    path=root/"20101212/inputs.npz"
    begin=perf_counter()
    with np.load(path) as a:
        p=a["polar"][0]
        valid=a["polar_valid"]
        t=a["ts"]
        r=a["radius_px"]
        rs=float(a["rsun"])
    load=perf_counter()-begin
    idx=48
    win,_=get_trailing_window_indices(t,idx,None)
    rows=[]
    for method in ("six_hour_direct","unlimited_direct","recursive_outward"):
        start=perf_counter()
        state=OutwardState(r,VELOCITY,rs,p.shape[-1],3.) if method=="recursive_outward" else None
        init=perf_counter()-start
        start=perf_counter()
        if state is not None:
            state.step(t[win[0]],p[win[0]].T,valid[win[0]].T)
        else:
            compute_d1f_volumes_at_t(p,valid,r,t,win[0],win[:1],VELOCITY,rs,tau_hours=3.)
        rows.append(dict(method=method,loaded_input_seconds=load,state_initialization_seconds=init,
            first_update_seconds=perf_counter()-start,
            persistent_bytes=state.states.nbytes if state is not None else 0,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    pd.DataFrame(rows).to_csv(root/"initialization_cost.csv",index=False)
    rows=[]
    for count in sorted({1,4,8,12,len(win)}):
        prefix=win[-count:]
        t0=perf_counter()
        sol=compute_d1f_volumes_at_t(p,valid,r,t,idx,prefix,VELOCITY,rs,tau_hours=3.)
        rows.append(dict(history_frames=len(prefix),direct_seconds=perf_counter()-t0,
                         raw_history_bytes=p[prefix].nbytes+valid[prefix].nbytes))
        del sol
    pd.DataFrame(rows).to_csv(root/"history_scaling_pair049.csv",index=False)
    files=[Path(__file__),ROOT/"cme_pipeline/live_tracking_input.py"]
    (root/"initialization_source_hashes.json").write_text(json.dumps({str(p):sha(p) for p in files},indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run-id",default="v01")
    run(OUT/a.parse_args().run_id)
