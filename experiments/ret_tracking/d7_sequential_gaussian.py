"""Causal Gaussian continuation and separately audited birth proposals."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d6_angular_tracker import MAX_MISSES
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA,FWHM,components,circular_pa_diff_deg
from experiments.ret_tracking.run_d6h_height_gaussian import height_peaks,n
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def angular(old,new):
    delta=float(circular_pa_diff_deg(new[1],old[1]))
    p=components(PA,[[1,old[1],old[2]],[1,new[1],new[2]]])
    s=D2ContinuousTracker._bhattacharyya_pa_sim(*p)
    return delta,s,(delta/25.)**2+2*(1-s)


def peak_list(p,threshold):
    return n.eligible(p,height_peaks(p,n.smooth_profile(p),threshold,True))


def fit(profile,initial,previous,strength):
    if not len(initial):
        return np.empty((0,3))
    valid=np.isfinite(profile)
    y=profile[valid]
    scale=y.max(initial=0.)
    if not scale:
        return initial.copy()
    y=y/scale
    power=np.sqrt(y@y)
    x=PA[valid]
    initial=initial.copy()
    initial[:,0]/=scale
    k=len(initial)
    supports=components(PA,np.column_stack([np.ones(len(previous)),previous[:,1:]]))
    supports=np.sqrt(supports/supports.sum(axis=1,keepdims=True))

    def residual(flat):
        z=flat.reshape(k,3)
        base=(components(x,z).sum(axis=0)-y)/power
        if not strength or not len(previous):
            return base
        curr=z[:len(previous)]
        shape=components(PA,np.column_stack([np.ones(len(previous)),curr[:,1:]]))
        shape=np.sqrt(shape/shape.sum(axis=1,keepdims=True))
        shift=circular_pa_diff_deg(curr[:,1],previous[:,1])/25.
        return np.r_[base,np.sqrt(strength)*shift,np.sqrt(strength)*(shape-supports).ravel()]

    lo=np.tile([0.,-180.,1.5],k)
    hi=np.tile([2.,540.,120.],k)
    start=np.clip(initial.ravel(),lo,hi)
    result=least_squares(residual,start,bounds=(lo,hi),x_scale="jac",max_nfev=250,
                         ftol=1e-8,xtol=1e-8,gtol=1e-8)
    z=result.x.reshape(k,3)
    z[:,0]*=scale
    z[:,1]%=360
    return z


def nsse(profile,z):
    valid=np.isfinite(profile)
    y=profile[valid]
    denom=y@y
    d=y-components(PA[valid],z).sum(axis=0)
    return float(d@d/denom) if denom else np.nan


@dataclass
class State:
    tid:int
    z:np.ndarray
    birth:int
    last:int
    timestamp:float
    misses:int=0


class Sequential:
    def __init__(self,threshold,strength,admit=True):
        self.threshold=threshold
        self.strength=strength
        self.admit=admit
        self.states={}
        self.pending=[]
        self.next_id=1

    def step(self,p,frame,timestamp,enabled=True):
        h=self.threshold
        ids=list(self.states)
        previous=np.asarray([self.states[i].z for i in ids]).reshape(-1,3)
        observed_peaks=peak_list(p,h) if enabled else []
        fitted=fit(p,previous,previous,self.strength) if len(observed_peaks) else previous.copy()
        kept=[]
        supported=[]
        motion=[]
        for tid,old,z in zip(ids,previous,fitted):
            track=self.states[tid]
            hit=bool(z[0]>0 and np.any(np.abs(circular_pa_diff_deg(np.asarray(observed_peaks),z[1]))<=FWHM*z[2]/2))
            shift,s,cost=angular(old,z)
            dt=timestamp-track.timestamp
            record=dict(track_id=tid,previous=old.copy(),updated=z.copy(),shift=shift,similarity=s,cost=cost,
                        elapsed_sec=dt,misses_before=track.misses,previous_observed_frame=track.last,supported=hit)
            if hit:
                track.z=z.copy()
                track.misses=0
                track.timestamp=timestamp
                track.last=frame
                kept.append(z)
                supported.append(tid)
                record["state"]="OBSERVED"
            else:
                track.misses+=1
                record["state"]="TERMINATED" if track.misses>MAX_MISSES else "PREDICTED"
                if record["state"]=="TERMINATED":
                    del self.states[tid]
            motion.append(record)
        kept=np.asarray(kept).reshape(-1,3)
        anchors=np.asarray([previous[ids.index(tid)] for tid in supported]).reshape(-1,3)
        raw_model=components(PA,kept).sum(axis=0)
        delta=np.where(np.isfinite(p),np.maximum(p-raw_model,0),np.nan)
        options=[]
        seeds=peak_list(delta,h) if enabled else []
        for pa in seeds:
            ext=fit(p,np.vstack([kept,[delta[pa],pa,22.]]),anchors,self.strength)
            additional=ext[-1]
            overlap=max((angular(z,additional)[1] for z in kept),default=np.nan)
            outside=bool(np.all(np.abs(circular_pa_diff_deg(pa,kept[:,1]))>FWHM*kept[:,2]/2))
            final_outside=bool(np.all(np.abs(circular_pa_diff_deg(additional[1],kept[:,1]))>FWHM*kept[:,2]/2))
            valid=np.isfinite(p)
            current=np.minimum(p[valid],raw_model[valid]).sum()
            new=np.minimum(p[valid],components(PA[valid],ext).sum(axis=0)).sum()
            options.append(dict(seed=int(pa),height=float(delta[pa]),z=additional.copy(),expanded=ext.copy(),
                                existing_nsse=nsse(p,kept),expanded_nsse=nsse(p,ext),added_mass=float(new-current),
                                overlap=overlap,outside=outside and final_outside,confirmation=False,accepted=False,
                                delay_sec=np.nan,reason="inside existing FWHM" if not(outside and final_outside) else "first proposal"))
        eligible=[i for i,r in enumerate(options) if r["outside"] and r["z"][0]>0]
        costs=np.full((len(self.pending),len(eligible)),1e6)
        for i,(prior,_) in enumerate(self.pending):
            for j,k in enumerate(eligible):
                d,s,c=angular(prior,options[k]["z"])
                if not(abs(d)>45 and s<.35):
                    costs[i,j]=c
        rows,cols=linear_sum_assignment(costs)
        for i,j in zip(rows,cols):
            if costs[i,j]<1e6:
                r=options[eligible[j]]
                r.update(confirmation=True,delay_sec=timestamp-self.pending[i][1],reason="confirmed diagnostic")
        confirmed=[r for r in options if r["confirmation"]]
        final=kept
        if confirmed and self.admit:
            pick=max(confirmed,key=lambda q:q["height"])
            pick.update(accepted=True,reason="accepted proxy")
            # Keep the observed continuation fitted alone. Expanded refitting is an audited
            # counterfactual; accepting it would move existing tracks without a new support check.
            final=np.vstack([kept,pick["z"]])
            tid=self.next_id
            self.next_id+=1
            self.states[tid]=State(tid,pick["z"].copy(),frame,frame,timestamp)
            supported.append(tid)
        self.pending=[(r["z"].copy(),timestamp) for r in options if r["outside"] and not r["accepted"] and r["z"][0]>0]
        return dict(previous=previous,continued=kept,final=final,ids=supported,motion=motion,
                    proposals=options,peaks=observed_peaks,residual=delta)


def advect(p,valid,q,velocities,radius,rsun,dt):
    """Outward cell-wise RET mode; linear radial splat, no angular shift."""
    supported=valid&(q.max(axis=2)>0)
    y,j=np.nonzero(supported)
    speed=velocities[q[y,j].argmax(axis=1)]
    moved=radius[j]+kms_to_px_per_sec(speed,rsun)*dt
    place=np.interp(moved,radius,np.arange(len(radius)),left=-1,right=len(radius))
    use=(place>=0)&(place<=len(radius)-1)
    shape=np.zeros_like(p,float)
    lo=place[use].astype(int)
    frac=place[use]-lo
    py=y[use]
    weight=p[y[use],j[use]]
    np.add.at(shape,(py,lo),weight*(1-frac))
    np.add.at(shape,(py,np.minimum(lo+1,len(radius)-1)),weight*frac)
    return shape,np.where(supported,p,0.)
