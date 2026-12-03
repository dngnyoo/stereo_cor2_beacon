"""Synthetic intensity sequences with truth masks and exact signed differences."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ret_tracking.d39_accumulate import Summary,circular,radial,owned
from experiments.ret_tracking.d38_bridge import bridge


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    pa=np.arange(360.)
    radius=np.arange(22.,123.)
    ang=lambda center,width:np.exp(-.5*((pa-center+180)%360-180)**2/width**2)
    radial_shape=lambda center,width:np.exp(-.5*((radius-center)/width)**2)
    cases=("outward","expanding","front_trailing","two_directional","broad_weak","missing","zero_p04",
           "bright_artifact","stationary_streamer","unrelated_same_pa","changing_cpa","signed_cancel",
           "unequal_intervals","unequal_validity","shared_chain","nonshared","delayed_birth")
    tables=[]; summary=[]; arrays={}
    for case in cases:
        snapshots=[]; truth_masks=[]; centers=[]; weights=[]
        times=np.array([0,480,1500,2100,3000,4300]) if case=="unequal_intervals" else np.arange(6)*600
        for i,t in enumerate(times):
            center=110+2*i if case=="changing_cpa" else 110
            r0=40+.01*t
            a=ang(center,28 if case=="broad_weak" else 13)
            q=a[:,None]*radial_shape(r0,3+i*.6 if case=="expanding" else 3)[None]
            genuine=q.copy()
            if case=="front_trailing":
                genuine+=.7*a[:,None]*radial_shape(r0-8,4)[None]
            strength=np.ones(6)
            if case=="bright_artifact":
                strength=np.array([0,0,1,0,0,0])
                genuine=np.zeros_like(q)
            raw=genuine if case!="bright_artifact" else strength[i]*a[:,None]*radial_shape(58,3)[None]
            if case=="broad_weak":
                raw=.1*raw
            if case=="two_directional":
                raw+=ang(65,10)[:,None]*radial_shape(r0-5,3)[None]
            if case=="stationary_streamer":
                raw+=.25*(1+.2*i)*ang(105,8)[:,None]*radial_shape(47,16)[None]
            if case=="unrelated_same_pa":
                raw+=.4*i*a[:,None]*radial_shape(88,5)[None]
            snapshots.append(raw)
            truth_masks.append(genuine>.20)
            weights.append(.9*a)
            centers.append(r0)
        accum=Summary.create((5,len(pa),len(radius)))
        swept=np.logical_or.reduce(truth_masks)
        signed=[]; bounds=[]; velocity=[]
        for i in range(1,len(times)):
            prev=i-2 if case=="nonshared" and i==3 else i-1
            step=times[i]-times[prev]
            rd=(snapshots[i]-snapshots[prev])/step
            if case=="unequal_validity" and i%2:
                rd[:,radius>63]=np.nan
            q=np.where(np.isfinite(rd), np.maximum(rd,0)*weights[i][:,None],np.nan)
            x=owned(q,rd,weights[i][:,None])
            if not (case=="missing" and i==3):
                accum.add(x,int(times[i])*10**9,step)
            fields={}
            for k,name in enumerate(("q","positive","negative","absolute","signed")):
                value=abs(x[k]) if k==4 else x[k]
                mass=np.nansum(value)
                peak=radial(np.nansum(value,axis=0),radius)
                # Applied to the observation intensity truth, not a threshold on predicted evidence.
                c=circular(np.nansum(value,axis=1),pa)
                fields.update({name+"_truth_fraction":float(np.nansum(value[truth_masks[i]])/mass) if mass else None,
                    name+"_centroid_error_px":peak["centroid"]-centers[i] if peak["centroid"] is not None else None,
                    name+"_peak_error_px":peak["peak"]-centers[i] if peak["peak"] is not None else None,
                    name+"_cpa_error":(c["cpa"]-110+180)%360-180 if c["cpa"] is not None else None})
                if name=="positive" and peak["peak"] is not None:
                    velocity.append((times[i],peak["peak"]))
            tables.append(dict(case=case,frame=i,rd_seconds=step,shared_to_previous=prev==i-1,
                first_published_at=3 if case=="delayed_birth" and i<3 else i,**fields))
            signed.append(rd)
            bounds.append((prev,i))
        a=accum.arrays()
        total=a["sum"]
        telescope=np.sum([v*(times[j]-times[k]) for v,(k,j) in zip(signed,bounds)],axis=0)-(snapshots[-1]-snapshots[0])
        c=total[3]-abs(total[4])
        slope=np.polyfit(*np.asarray(velocity).T,1)[0] if len(velocity)>1 else np.nan
        summary.append(dict(case=case,swept_absolute_fraction=float(np.nansum(total[3][swept])/np.nansum(total[3])) if np.nansum(total[3]) else None,
            cancelled=float(np.nansum(c)),absolute_mass=float(np.nansum(total[3])),
            unweighted_telescoping_error=float(np.nanmax(abs(telescope))),
            positive_peak_slope_px_s=slope,truth_slope_px_s=.01))
        arrays[case+"_observation_truth"]=truth_masks
        arrays[case+"_intensity"]=snapshots
        arrays[case+"_signed_rates"]=signed
        arrays[case+"_accumulation"]=total
        if case!="nonshared":
            arrays[case+"_bridge"]=bridge(signed[0],signed[1],weights[1][:,None])[0]
    pd.DataFrame(tables).to_csv(root/"representation_truth_metrics.csv",index=False)
    pd.DataFrame(summary).to_csv(root/"synthetic_lifetime_summary.csv",index=False)
    np.savez_compressed(root/"synthetic_intensity_representation.npz",pa=pa,radius=radius,**arrays)


if __name__=="__main__":
    run(Path(sys.argv[1]))
