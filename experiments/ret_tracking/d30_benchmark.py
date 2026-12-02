"""Single-configuration warm-kernel runtime for G1/T4."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking.run_d30_ridge import OUT,SOURCE,INPUTS,d29,records,frame_at,patch,write
from experiments.ret_tracking.d30_ridge import RidgeTracker


def run(root,day):
    data,_,rad,rsun,*_=d29.prior.load(day)
    model=[a for a in records(SOURCE/day/"models.jsonl.gz") if a["method"]==INPUTS["G1"]]
    track=RidgeTracker(data.pa,rad,d29.prior.V,rsun)
    with np.load(root/day/"G1_ownership.npz") as f:
        reference=f["online"][list(f["methods"]).index("T4")]
    timings=[]
    for i,row in enumerate(model):
        t=perf_counter()
        x,keep,_,f=frame_at(data,i,row)
        u=perf_counter()
        accepted=bool(data.accepted[i] and np.isfinite(data.projection[i]).any())
        phase=dict.fromkeys(("hypothesis_s","score_s","association_s","state_s","confirmation_s"),0.)
        ids,_,_,fit=track.update(f,accepted,timing=phase)
        v=perf_counter()
        owner=patch(data,i,x,keep,ids)[0]
        w=perf_counter()
        np.testing.assert_array_equal(owner,reference[i])
        timings.append(dict(frame=i,pair=int(data.pairs[i]),target=bool(data.target[i]),available=accepted,
                            hypotheses=len(fit),reconstruct_s=u-t,ridge_state_s=v-u,ownership_s=w-v,total_s=w-t,**phase))
    write(root/day/"single_g1_t4_runtime.csv",timings)
    (root/day/"single_g1_t4_memory.json").write_text(
        json.dumps(dict(peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True,choices=d29.DAYS)
    p.add_argument("--run-id",default="v02")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
