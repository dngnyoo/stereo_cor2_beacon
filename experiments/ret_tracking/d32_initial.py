"""Splice only published appearance frames from verified D23 archives."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d29_gaussian import candidates,choose
from experiments.ret_tracking.run_d23_static_ablation import OUT as STATIC
from experiments.ret_tracking.run_d31 import OUT as D31_ROOT,SOURCE,d29,records

OUT=D31_ROOT.parent/"ret_d32_initial_evidence_preservation"
D31=D31_ROOT/"v01"
POLICIES=dict(B0="S0-P",B1="S1-P",B2="S3-P")
FIELDS=("evidence","valid","signed","velocity","outward","static","n_valid","trajectory_n_valid",
        "n_eff","pa_time_sum","publication_valid","pair","utc_ns","radius_px","radius_rsun","channels_kms")


def segments(utc,eligible):
    """Causal publisher flag. QC observations remain in RET scoring history."""
    utc=np.asarray(utc,dtype=np.int64)
    if np.any(np.diff(utc)<=0):
        raise ValueError("UTC must increase")
    ts=utc.astype(float)/1e9
    starts=np.zeros(len(ts),bool)
    sids=np.empty(len(ts),int)
    histories=np.empty(len(ts),int)
    scoring_first=np.zeros(len(ts),bool)
    seen=set()
    for i in range(len(ts)):
        window,sid=get_trailing_window_indices(ts[:i+1],i,6.)
        sids[i]=sid
        histories[i]=len(window)
        scoring_first[i]=(i==0 or sids[i-1]!=sid)
        if eligible[i] and sid not in seen:
            seen.add(sid)
            starts[i]=True
    return starts,sids,histories,scoring_first


def fit_row(profile,pa,cut):
    c,_,why=choose(list(candidates(profile,pa,True)),cut)
    return dict(parameters=c["p"],background=c["b"],keep=[True]*c["k"],r=c["r"],j=c["j"],
                requested=c["k"],accepted=c["k"],mass=c["mass"],stop=why)


def splice(data,base,alt,flag):
    np.testing.assert_array_equal(base["publication_valid"],alt["publication_valid"])
    for k in ("valid","pair","utc_ns","radius_px","radius_rsun","channels_kms"):
        np.testing.assert_array_equal(base[k],alt[k])
    raw=base["evidence"].copy()
    raw[flag]=alt["evidence"][flag]
    mask=base["publication_valid"]
    y=d29.raw.project(raw,mask,2)[0]
    np.testing.assert_array_equal(y[flag],alt["pa_time_sum"][flag])
    np.testing.assert_array_equal(y[~flag],data.projection[~flag])
    masked=np.where(mask,raw,0.)
    np.testing.assert_array_equal(masked[~flag],data.evidence[~flag])
    return replace(data,evidence=masked,projection=y)


def load(day):
    p=STATIC/"v01"/day
    paths={m:p/name/"evidence.npz" for m,name in POLICIES.items()}
    data,_,rad,rsun,_,source,legacy,_=d29.prior.load(day)
    with np.load(source) as f:
        baseline={k:f[k] for k in FIELDS}
    base=baseline
    np.testing.assert_array_equal(data.times,base["utc_ns"])
    np.testing.assert_array_equal(data.pairs,base["pair"])
    np.testing.assert_array_equal(rad,base["radius_px"])
    np.testing.assert_array_equal(data.valid,base["publication_valid"])
    np.testing.assert_array_equal(data.projection,base["pa_time_sum"])
    np.testing.assert_array_equal(data.evidence,np.where(data.valid,base["evidence"],0.))
    for i in (0,len(data.times)-1):
        assert int(data.times[i])==int(base["utc_ns"][i])
    start=perf_counter()
    flag,seg,history,actual=segments(data.times,data.accepted&data.valid.any((1,2)))
    segmentation=perf_counter()-start
    import pandas as pd
    original=pd.read_csv(p/"timing_P.csv")
    np.testing.assert_array_equal(original.pair,data.pairs)
    np.testing.assert_array_equal(original.segment,seg)
    np.testing.assert_array_equal(original.history,history)
    if np.any(flag & ~actual):
        raise ValueError("Published segment starts after an unpublished history observation")
    archive={"B0":baseline}
    alternatives={"B0":data}
    start=perf_counter()
    for name in ("B1","B2"):
        with np.load(paths[name]) as f:
            archive[name]={k:f[k] for k in FIELDS}
        alternatives[name]=splice(data,base,archive[name],flag)
    substitution=perf_counter()-start
    pri=records(SOURCE/day/"models.jsonl.gz")
    fits={}
    timings=[]
    modified={}
    for cut in (100,200):
        src=[x for x in pri if x["method"]==f"F3-{cut}"]
        for name,x in alternatives.items():
            rows=src.copy()
            changed=np.flatnonzero(flag & np.any(x.evidence!=data.evidence,axis=(1,2)))
            modified[name]=changed
            start=perf_counter()
            for i in changed:
                f=fit_row(x.projection[i],x.pa,cut)
                f.update(frame=int(i),pair=int(x.pairs[i]),method=f"{name}-F3-{cut}")
                rows[i]=f
                # Audit the independent start and exact refit on the changed frame.
                assert fit_row(x.projection[i],x.pa,cut)=={k:v for k,v in f.items() if k not in {"frame","pair","method"}}
            timings.append(dict(policy=name,cutoff=cut,refit_observations=len(changed),
                                refit_and_exact_recheck_s=perf_counter()-start))
            assert all(a is b for i,(a,b) in enumerate(zip(rows,src)) if i not in changed)
            fits[name,cut]=rows
    return alternatives,archive,fits,modified,flag,seg,history,rad,rsun,timings,paths,dict(
        segment_s=segmentation,splice_io_s=substitution)
