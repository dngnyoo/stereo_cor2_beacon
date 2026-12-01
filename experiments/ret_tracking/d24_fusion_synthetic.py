"""Known motion footprints and threshold-free fusion controls."""
import json
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import d23_static_synthetic as prior
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_polarity_pair, compute_d1f_volumes_at_t,
)
from experiments.ret_tracking.d22_online_evidence import project
from experiments.ret_tracking.run_d24_polarity_fusion import independent, combine_channels, verify_bounds
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def controls():
    selected = {
        "speed_500_visible","negative","signed_rd","broad","mixed_2","crossing_4",
        "streamer","varying_brightness_rd","stationary_negative","inward","noise",
        "alternating","flash","missing","irregular","exit",
    }
    for args in prior.cases():
        name,speed,t,end,width,ratio,kind=args
        if name not in selected:
            continue
        signal,valid,move,stat,_=prior.sample(*args)
        moving = move if speed>0 else np.zeros_like(move)
        if name=="signed_rd":
            old = end + kms_to_px_per_sec(speed,prior.RSUN)*(t[-2]-t[-1])
            moving = moving | (abs(prior.RADIUS-old)<=2*width)
        if speed==0 and name in ("streamer","varying_brightness_rd","stationary_negative"):
            stationary=move
        else:
            stationary=stat if ratio else np.zeros_like(stat)
        truth = np.where(moving, speed, 0).reshape(1,-1)
        yield name,signal,valid,t,truth,stationary.reshape(1,-1)
    custom = {
        "weak_negative_trailing": ((500,105,3.,1.,1),(360,92,2.,-.25,1)),
        "weak_positive_trailing": ((500,105,3.,-1.,1),(360,92,2.,.25,1)),
        "broad_internal": ((520,110,5.,1.,1),(400,92,3.,-.5,1),(280,77,3.,.4,1)),
        "independent_adjacent": ((420,105,2.,1.,0),(780,104,2.,-.8,2)),
        "overlapping_velocities": ((320,103,3.,1.,1),(840,105,3.,-.85,1)),
    }
    for name,components in custom.items():
        shape=(len(prior.UTC),len(prior.RADIUS),3)
        signed=np.zeros(shape)
        valid=np.ones(shape,bool)
        truth=np.zeros(shape[1:][::-1])
        for velocity,end,width,amplitude,pa in components:
            center=end+kms_to_px_per_sec(velocity,prior.RSUN)*(prior.UTC-prior.UTC[-1])
            g=np.exp(-.5*((prior.RADIUS[None,:]-center[:,None])/width)**2)
            signed[:,:,pa]+=amplitude*g
            roi=abs(prior.RADIUS-end)<=2*width
            overlap=roi & (truth[pa]!=0)
            truth[pa,roi]=velocity
            truth[pa,overlap]=-1
        yield name,signed,valid,prior.UTC,truth,np.zeros(truth.shape,bool)


def precision_recall(score, truth):
    """Score ties enter together; the initial point assigns no cells."""
    order=np.argsort(-score,kind="stable")
    score,truth=score[order],truth[order]
    last=np.r_[np.flatnonzero(np.diff(score)!=0),len(score)-1]
    tp=np.cumsum(truth)[last]
    recall=tp/truth.sum()
    precision=tp/(last+1)
    ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
    return score[last],precision,recall,ap,float(recall[precision>=.9].max(initial=0))


def run(root):
    tick=perf_counter()
    root.mkdir()
    rows,curves=[],[]
    pool={f"F{i}":[[],[]] for i in range(6)}
    for name,z,valid,utc,truth,stationary in controls():
        args=(valid,prior.RADIUS,utc,len(utc)-1,np.arange(len(utc)),prior.V,prior.RSUN,3.)
        p,n=compute_d1f_polarity_pair(np.maximum(z,0),np.maximum(-z,0),*args)
        a=compute_d1f_volumes_at_t(abs(z),*args)
        P,N,A=(project(x,valid[-1].T,prior.V) for x in (p,n,a))
        f3,f4=independent(P,N)
        f5,vp,vn,_=combine_channels(p,n,valid[-1].T,prior.V)
        np.testing.assert_array_equal(vp,vn)
        verify_bounds(P,N,f3,f4,f5)
        for j,x in enumerate((P,N,A,f3,f4,f5)):
            mode=f"F{j}"
            ok=x["valid"]
            e=np.where(ok,x["evidence"],0.)
            moving=truth!=0
            speed=x.get("velocity",np.full_like(e,np.nan))
            tested=ok&(truth>0)&(e>0)&np.isfinite(speed)
            error=np.average(abs(speed[tested]-truth[tested]),weights=e[tested]) if tested.any() else np.nan
            rad=e.sum(0)
            centroid=np.average(prior.RADIUS,weights=rad) if rad.sum()>0 else np.nan
            radial_width=np.sqrt(np.average((prior.RADIUS-centroid)**2,weights=rad)) if rad.sum()>0 else np.nan
            if moving.any():
                front_cols=np.any(moving,axis=0)
                distance=np.min(abs(prior.RADIUS[:,None]-prior.RADIUS[front_cols][None,:]),axis=1)
                localization=np.average(distance,weights=rad) if rad.sum() else np.nan
            else:
                localization=np.nan
            ap,high=np.nan,np.nan
            if moving[ok].any():
                _,_,_,ap,high=precision_recall(e[ok],moving[ok])
            pool[mode][0].append(e[ok])
            pool[mode][1].append(moving[ok])
            rows.append(dict(case=name,mode=mode,moving_mass=e[moving].sum(),stationary_mass=e[stationary&~moving].sum(),
                outside_mass=e[~(moving|stationary)].sum(),inward_mass=e.sum() if name=="inward" else np.nan,
                total=e.sum(),velocity_mae=error,radial_error_px=localization,radial_width_px=radial_width,
                average_precision=ap,recall_at_precision_90=high))
    pooled=[]
    for mode,(score, y) in pool.items():
        thresholds,p,r,ap,high=precision_recall(np.concatenate(score),np.concatenate(y))
        pooled.append(dict(mode=mode,average_precision=ap,recall_at_precision_90=high))
        curves.extend(dict(mode=mode,score=t,precision=precision,recall=recall)
                      for t,precision,recall in zip(thresholds,p,r))
    pd.DataFrame(rows).to_csv(root/"case_metrics.csv",index=False)
    pd.DataFrame(curves).to_csv(root/"precision_recall.csv",index=False)
    pd.DataFrame(pooled).to_csv(root/"pooled_metrics.csv",index=False)
    (root/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")
