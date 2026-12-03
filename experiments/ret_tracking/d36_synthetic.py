"""D35 ideal-Q and synthetic-RD inputs with frozen C2 and D36 fitting."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d33_synthetic import new_fixture, VEL
from experiments.ret_tracking.d30_synthetic import RADIUS, RSUN, PA
from experiments.ret_tracking.d32_synthetic import actual, GRID, SUN
from experiments.ret_tracking.d36_fit import METHODS, sequential
from experiments.ret_tracking.d29_gaussian import candidates, choose
from experiments.ret_tracking.run_d31 import write
from experiments.ret_tracking.run_d34 import Replay
from experiments.ret_tracking.run_d36 import d29

MODES = ("E0","E2","E3","E5","E7")


def estimate(y, pa, mode):
    fit = choose(candidates(y,pa,True),100)[0] if mode=="E0" else sequential(y,pa,*METHODS[mode])
    return d29.model(fit["p"],fit["b"],y,pa)


def run(root):
    ideal = []
    for name in ("outward","broad_splits","front_trailing_flip","similar_velocity","same_pa_different_radial",
                 "narrow_drift","wrap","stationary","slow_outward","initial_after_reset","competing","qc_missing"):
        machines = {m:Replay(PA,RADIUS,VEL,RSUN,("C2",)) for m in MODES}
        trials = defaultdict(list)
        for f,truth,valid in new_fixture(name):
            q = 8*f.q
            y = q.sum((0,2))
            total = q.sum(0)
            for m in MODES:
                w = estimate(y,PA,m)
                measured = Frame(f.idx,f.utc,w["p"],w["w"][:,:,None]*total,f.valid)
                ids = next(machines[m].step(measured,valid))[1]["ids"]
                for k,v in enumerate(measured.q):
                    both = np.minimum(v,q).sum((1,2))
                    label = int(truth[both.argmax()]) if both.max(initial=0)>0 else 0
                    trials[m].append((f.utc,label,ids[k]))
        ideal.extend(truth_metrics(name,"ideal_Q_C2",m,trials[m]) for m in MODES)
    write(root/"spatial_metrics.csv",ideal)
    rd = []
    for name in ("outward","mixed","weak","ongoing_gap","stationary","two_events"):
        machines = {m:Replay(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,("C2",)) for m in MODES}
        trials = defaultdict(list)
        for i,utc,_,truth,ar in actual(name):
            a = ar["B2"]
            valid = a["valid"]
            y = d29.raw.project(a["evidence"][None],valid[None],2)[0][0]
            e = np.where(valid,a["evidence"],0.)
            for m in MODES:
                w = estimate(y,GRID.pa_bins,m)
                f = Frame(i,int(utc),w["p"],w["w"][:,:,None]*e,valid)
                ids = next(machines[m].step(f,True))[1]["ids"]
                for j,q in enumerate(f.q):
                    value,tid = max(((float(q[mask].sum()/max(q.sum(),1e-12)),k)
                                     for k,mask in truth.items()),default=(0.,0))
                    trials[m].append((int(utc),tid if value>=.15 else 0,ids[j]))
        rd.extend(truth_metrics(name,"synthetic_RD",m,trials[m]) for m in MODES)
    write(root/"rd_metrics.csv",rd)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
