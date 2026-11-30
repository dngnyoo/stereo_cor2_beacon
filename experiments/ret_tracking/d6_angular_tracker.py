"""Angular candidate extraction, one-to-one lifecycle and patch scoring."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.signal import find_peaks

from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2i_patch_assignment import assign, patch_scores
from experiments.ret_tracking.run_d5_angular_profile_fitting import FWHM, PA, circular_pa_diff_deg, components

SMOOTH_SIGMA = 2.
MIN_PROMINENCE = .10
MIN_SEPARATION = 15
MAX_MISSES = 2


def angular_fit(profile):
    valid = np.isfinite(profile)
    peak = np.max(profile[valid], initial=0.)
    if peak <= 0:
        return np.empty((0,3)), [], True
    smoothed = gaussian_filter1d(np.where(valid,profile/peak,0.),SMOOTH_SIGMA,mode="wrap")
    norm = gaussian_filter1d(valid.astype(float),SMOOTH_SIGMA,mode="wrap")
    smoothed = np.divide(smoothed,norm,out=np.zeros_like(smoothed),where=norm>0)
    padded = np.tile(np.where(valid,smoothed,-np.inf),3)
    candidates = find_peaks(padded,prominence=MIN_PROMINENCE,distance=MIN_SEPARATION)[0]-360
    candidates = candidates[(candidates>=0)&(candidates<360)]
    candidates = candidates[(profile[candidates]>0)&valid[(candidates-1)%360]&valid[(candidates+1)%360]]
    if not len(candidates):
        return np.empty((0,3)), [], True
    x,y=PA[valid],profile[valid]/peak
    n=len(candidates)
    init=np.column_stack([y[np.searchsorted(x,candidates)],candidates,np.full(n,22.)]).ravel()
    result=least_squares(lambda z:components(x,z).sum(axis=0)-y,init,
                         bounds=(np.tile([0,-180,1.5],n),np.tile([2,540,120],n)),
                         x_scale="jac",max_nfev=250,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    params=result.x.reshape(n,3)
    params[:,0]*=peak
    params[:,1]%=360
    return params,candidates,bool(result.success)


@dataclass
class Track:
    tid:int
    params:np.ndarray
    last_observed:float
    nobs:int=1
    misses:int=0


class Tracker:
    def __init__(self):
        self.live={}
        self.next_tid=1
        self.diagnostics=[]
        self.last_timestamp=-np.inf

    def step(self,params,timestamp):
        if timestamp<=self.last_timestamp:
            raise ValueError("Angular tracking requires increasing timestamps")
        self.last_timestamp=timestamp
        live=list(self.live.values())
        new=components(PA,params)
        cost=np.full((len(live),len(params)),1e6)
        edges=[]
        for i,t in enumerate(live):
            old=components(PA,[t.params])[0]
            for j,z in enumerate(params):
                dpa=abs(float(circular_pa_diff_deg(z[1],t.params[1])))
                similarity=D2ContinuousTracker._bhattacharyya_pa_sim(old,new[j])
                gated=dpa>45 and similarity<.35
                raw=(dpa/25.)**2+2*(1-similarity)
                if not gated:
                    cost[i,j]=raw
                edges.append((i,j,dict(track_id=t.tid,candidate=j,dpa=dpa,similarity=similarity,
                                        elapsed_since_observed_sec=timestamp-t.last_observed,cost=raw,eligible=not gated)))
        row,col=linear_sum_assignment(cost)
        pairs={(i,j) for i,j in zip(row,col) if cost[i,j]<1e6}
        self.diagnostics=[dict(d,matched=(i,j) in pairs) for i,j,d in edges]
        ids=np.zeros(len(params),int)
        records=[]
        matched={i:j for i,j in pairs}
        for i,t in enumerate(live):
            if i in matched:
                j=matched[i]
                t.params=params[j].copy()
                t.last_observed=timestamp
                t.nobs+=1
                t.misses=0
                ids[j]=t.tid
                records.append((t,"ACTIVE",""))
            else:
                t.misses+=1
                expired=t.misses>MAX_MISSES
                records.append((t,"TERMINATED" if expired else "PREDICTED","third missed frame" if expired else ""))
                if expired:
                    del self.live[t.tid]
        for j in np.flatnonzero(ids==0):
            t=Track(self.next_tid,params[j].copy(),timestamp)
            self.live[t.tid]=t
            ids[j]=t.tid
            self.next_tid+=1
            records.append((t,"TENTATIVE","birth"))
        return ids,records


def owners(p,valid,rd_valid,detected,sampler,params,ids):
    support=sampler.support(valid,rd_valid)
    positive=(sampler.sample(np.where(valid,p,0.))>0)&support
    rows,cols=np.where(detected)
    _,count=patch_scores(np.zeros_like(positive,float),positive,rows,cols)
    angle=sampler.pa
    ax=angle[None]-params[:,1,None,None]
    shape=np.exp(-.5*(circular_pa_diff_deg(ax,0)/params[:,2,None,None])**2)
    inside=np.abs(circular_pa_diff_deg(ax,0))<=FWHM*params[:,2,None,None]/2
    result={}
    for label,unit in (("O1",shape*params[:,0,None,None]),("O2",shape)):
        for region in ("full","fwhm"):
            scores,_=patch_scores(unit if region=="full" else unit*inside,positive,rows,cols)
            denom=scores.sum(axis=0)
            scores=np.divide(scores,denom,out=np.zeros_like(scores),where=denom>0)
            assigned,*_=assign(scores,np.zeros_like(count),count,ids,False)
            grid=np.zeros_like(detected,dtype=np.int32)
            grid[rows,cols]=assigned
            result[label+"_"+region]=grid
    return result,positive,int(np.count_nonzero(count==0))
