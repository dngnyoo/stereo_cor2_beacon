"""Adjacent-frame radial paths with explicit time bounds and missing-state breaks."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def segments(seconds,available,excluded,long_gap):
    current=[]
    for i in range(len(seconds)):
        if long_gap[i] or not available[i] or excluded[i]:
            if current:
                yield current
                current=[]
        if available[i] and not excluded[i]:
            current.append(i)
    if current:
        yield current


def max_step(radius,dt,rsun,vmax):
    dr=float(np.median(np.diff(radius)))
    return min(len(radius)-1,int(np.floor(kms_to_px_per_sec(vmax,rsun)*dt/dr+.5)))


def radial_peaks(y,valid):
    clean=np.where(valid,y,-np.inf)
    # Radius has physical endpoints. A valid edge maximum is a diagnostic candidate.
    idx=find_peaks(np.r_[-np.inf,clean,-np.inf])[0]-1
    return idx[(clean[idx]>0)&np.isfinite(clean[idx])]


def sequential(candidates,frames,radius,seconds,rsun,vmax):
    """Link by minimum outward displacement, preferring brighter exact ties."""
    live=[]
    finished=[]
    for k,i in enumerate(frames):
        ranked=sorted(candidates[i],key=lambda row:(-row[1],row[0]))
        new=[row[0] for row in ranked]
        cost=np.full((len(live),len(new)),1e6)
        if live:
            delta=np.asarray(new,int)[None,:]-np.asarray([idxs[-1][1] for idxs in live])[:,None]
            good=(delta>=0)&(delta<=max_step(radius,seconds[i]-seconds[frames[k-1]],rsun,vmax))
            cost[good]=np.broadcast_to(delta+.1*np.arange(len(new))/max(1,len(new)),cost.shape)[good]
        a,b=linear_sum_assignment(cost)
        chosen={int(x):int(y) for x,y in zip(a,b) if cost[x,y]<1e6}
        finished.extend((track,"unmatched ridge") for j,track in enumerate(live) if j not in chosen)
        live=[live[a]+[(i,new[b])] for a,b in chosen.items()]
        live.extend([(i,r)] for b,r in enumerate(new) if b not in chosen.values())
    return finished+[(track,"segment boundary") for track in live]


def dynamic(y,valid,frames,seconds,radius,rsun,vmax):
    """Return strongest fixed-window path per PA and the score/predecessor grid."""
    n,pa,nr=y.shape
    score=np.full(y.shape,-np.inf)
    parent=np.full(y.shape,-1,dtype=np.int16)
    score[0]=np.where(valid[0],y[0],-np.inf)
    for k in range(1,n):
        step=max_step(radius,seconds[frames[k]]-seconds[frames[k-1]],rsun,vmax)
        prev=np.pad(score[k-1],((0,0),(step,0)),constant_values=-np.inf)
        windows=np.lib.stride_tricks.sliding_window_view(prev,step+1,axis=-1)
        # Reverse predecessors so an exact tie takes the smallest displacement.
        rev=windows[...,::-1]
        best=rev.argmax(axis=2)
        q=np.take_along_axis(rev,best[...,None],axis=2)[...,0]
        np.add(q,y[k],out=score[k],where=valid[k]&np.isfinite(q))
        parent[k]=np.where(np.isfinite(score[k]),np.arange(nr)[None,:]-best,-1)
    end=score[-1].argmax(axis=1)
    good=np.isfinite(score[-1,np.arange(pa),end])&(score[-1,np.arange(pa),end]>0)
    paths=np.full((pa,n),-1,dtype=int)
    paths[good,-1]=end[good]
    ids=np.flatnonzero(good)
    for k in range(n-1,0,-1):
        paths[ids,k-1]=parent[k,ids,paths[ids,k]]
    return paths,score


def exclude(valid,paths,width):
    out=valid.copy()
    idx=np.arange(out.shape[2])
    for k,row in enumerate(paths.T):
        out[k]&=(row[:,None]<0)|(np.abs(idx-row[:,None])>width)
    return out


def path_statistics(frames,bins,radius,seconds,values):
    r=radius[bins]
    t=seconds[frames]
    net=r[-1]-r[0]
    dt=t[-1]-t[0]
    step=np.diff(r)
    rate=step/np.diff(t)*3600
    return dict(cumulative=float(values.sum()),mean=float(values.mean()),minimum=float(values.min()),
                duration_s=float(dt),net_px=float(net),speed_px_hr=float(net/dt*3600) if dt else np.nan,
                speed_step_sd_px_hr=float(rate.std()) if len(rate) else np.nan,
                positive_steps=int((step>0).sum()),stationary_steps=int((step==0).sum()),
                n=len(r),n_supported=int((values>0).sum()),n_at_least_1_5=int((values>=1.5).sum()),
                n_unsupported=int((values==0).sum()),max_interval_sec=float(np.diff(t).max(initial=0)),
                outward_over_one_bin=bool(net>np.median(np.diff(radius))+1e-8))
