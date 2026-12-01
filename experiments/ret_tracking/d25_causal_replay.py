"""Independent D25 replay checks, parallelized across fresh-prefix experiments."""
import argparse
import json
import resource
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d25_causal_gaussian import (
    OUT,DAYS,load,sequence,resume,checkpoints_for,
)

CONTEXT=None


def one_test(job):
    data,mode,full,loc=CONTEXT
    test,k=job
    if test=="independent_truncation":
        _,_,_,seen=sequence(data.slice(k+1),mode,collect=False)
        assert seen==full[:k+1]
        compared=len(seen)
    elif test=="checkpoint_resume":
        state,owner=resume(loc/f"checkpoint_{k:03d}.json")
        _,_,_,seen=sequence(data,mode,start=k+1,state=state,restored_owner=owner,collect=False)
        assert seen==full[k+1:]
        compared=len(seen)
    else:
        slim=data.slice(min(k+5,len(data.times)))
        changed=replace(slim,projection=slim.projection.copy(),times=slim.times.copy(),
                        accepted=slim.accepted.copy(),evidence=slim.evidence.copy())
        # Change available future measurements, then withhold the final future row.
        changed.projection[k+1:]=np.where(np.isfinite(changed.projection[k+1:]),
                                         9+10*changed.projection[k+1:],np.nan)
        changed.times[k+1:]+=2*3_600_000_000_000
        changed.evidence[k+1:]*=10
        changed.accepted[-1]=False
        _,_,_,seen=sequence(changed,mode,collect=False)
        assert seen[:k+1]==full[:k+1] and seen[k+1:]!=full[k+1:len(seen)]
        compared=k+1
    return dict(mode=mode,cutoff=k,pair=int(data.pairs[k]),test=test,compared=compared,
                scientific_state_identical=True)


def finish(root,day,mode,workers):
    global CONTEXT
    start=perf_counter()
    data=load(day)
    loc=root/day/mode
    with np.load(loc/"online.npz") as f:
        full=f["digests"].tolist()
    cutoffs=checkpoints_for(data)
    CONTEXT=data,mode,full,loc
    tasks=[("independent_truncation",k) for k in cutoffs]+[
        ("future_value_qc_and_timing_mutation",cutoffs[1]),("checkpoint_resume",cutoffs[1])]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        rows=list(pool.map(one_test,tasks))
    pd.DataFrame(rows).to_csv(loc/"independent_replay.csv",index=False)
    (loc/"independent_replay_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)/1024))+"\n")


def assemble(root,day):
    loc=root/day
    if (loc/"causality.csv").exists():
        return
    g1=pd.read_csv(loc/"G1"/"independent_replay.csv")
    g2=pd.read_csv(loc/"G2"/"causality.csv")
    assert len(g1)==len(g2)==5
    assert g1.scientific_state_identical.all() and g2.scientific_state_identical.all()
    pd.concat([g1,g2],ignore_index=True).to_csv(loc/"causality.csv",index=False)
    g1_frames=pd.read_csv(loc/"G1"/"frames.csv")
    g2_runtime=json.loads((loc/"G2"/"runtime.json").read_text())
    info=dict(seconds=float(g1_frames.update_seconds.sum())+g2_runtime["seconds"],
              peak_rss_mib=g2_runtime["peak_rss_mib"],
              scope="G1 update sum plus standalone G2 wall incl G2 verification; RSS is G2")
    (loc/"runtime.json").write_text(json.dumps(info,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",choices=DAYS,required=True)
    p.add_argument("--run-id",default="v01")
    p.add_argument("--mode",choices=("G1","G2"),default="G1")
    p.add_argument("--assemble",action="store_true")
    p.add_argument("--workers",default=4,type=int)
    a=p.parse_args()
    root=OUT/a.run_id
    if a.assemble:
        assemble(root,a.date)
    else:
        finish(root,a.date,a.mode,a.workers)


if __name__=="__main__":
    main()
