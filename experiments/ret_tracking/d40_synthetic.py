"""Canonical signed differences and controlled ideal-Q association truth."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d39_accumulate import events
from experiments.ret_tracking.d40_bridge import MODES,BridgeContext,scan_bridge
from experiments.ret_tracking.run_d40 import Replay,d29

CASES=("outward","expanding","trailing","weak","brightness","accelerating","decelerating","stationary",
       "brightening","fading","bright_artifact","dark_artifact","streamer","inward","unrelated_exterior",
       "same_geometry_unrelated","adjacent_directional","same_pa_two_radial","weak_tail","flat_diffuse",
       "weak_concentrated","missing_previous","nonshared","qc","reset","fov","repeated_pattern","two_candidates")


class Synthetic:
    def __init__(self,case):
        self.pa=np.arange(360.)
        self.rad=np.arange(22.,123.)
        self.rsun=8.163
        dt=1800.
        times=np.arange(8)*dt
        if case=="reset":
            times[4:]+=7200.
        self.times=(times*1e9).astype(np.int64)
        coords=35+kms_to_px_per_sec(400.,self.rsun)*times
        if case=="accelerating":
            coords+=.15*np.arange(8)**2
        if case=="decelerating":
            coords-=.12*np.arange(8)**2
        if case in ("stationary","brightening","fading","streamer"):
            coords[:]=52
        if case=="inward":
            coords=99-kms_to_px_per_sec(400.,self.rsun)*times
        if case=="fov":
            coords+=45
        angular=np.exp(-.5*((self.pa-110+180)%360-180)**2/14**2)
        other=np.exp(-.5*((self.pa-70+180)%360-180)**2/11**2)
        rg=lambda r,w=2:np.exp(-.5*((self.rad-r)/w)**2)
        image=[]
        for i,r in enumerate(coords):
            y=angular[:,None]*rg(r,2+i*.4 if case=="expanding" else 2)
            if case=="trailing":
                y+=.55*angular[:,None]*rg(r-10,3)
            if case=="weak":
                y*=.1
            if case=="brightness":
                y*=1+.5*np.sin(i)
            if case in ("brightening","fading","streamer"):
                y*=1+i/8 if case=="brightening" else 2-i/8 if case=="fading" else 1+.1*np.cos(i)
            if case=="bright_artifact" and i>=4:
                y*=0
            if case=="dark_artifact":
                y=1-y if i==3 else np.ones_like(y)
            if case in ("unrelated_exterior","weak_tail","flat_diffuse") and i>=4:
                pos=r+(15 if case=="unrelated_exterior" else 8)
                y=angular[:,None]*rg(pos,2)
            if case=="adjacent_directional":
                y+=.8*other[:,None]*rg(r-4,2)
            if case in ("same_pa_two_radial","two_candidates","repeated_pattern"):
                y+=.8*angular[:,None]*rg(r-12,2)
            image.append(y)
        image=np.stack(image)
        self.signed=np.diff(np.concatenate((np.zeros_like(image[:1]),image)),axis=0)
        if case=="nonshared":
            self.signed[4]=image[4]-image[2]
        self.frames=[]; self.truth=[]; self.weights=[]
        available=np.ones(8,bool)
        if case=="qc":
            available[4]=False
        status=np.full(8,"available",object)
        status[0]="first_observation"
        if case=="nonshared":
            status[4]="different_original"
        if case=="qc":
            status[4:6]="qc_excluded"
        if case=="reset":
            status[4]="temporal_reset"
        for i,r in enumerate(coords):
            widths=2.5
            if i>=4 and case in ("same_geometry_unrelated","unrelated_exterior","flat_diffuse","weak_concentrated"):
                widths=18.
            q=angular[:,None]*rg(r,widths)
            if case=="weak_tail" and i>=4:
                q=1e-5*q+angular[:,None]*rg(r+25,2)
            if case=="flat_diffuse" and i>=4:
                q=1e-5*angular[:,None]*np.ones(len(self.rad))
            if case=="weak_concentrated" and i>=4:
                q*=1e-8
            label=0 if case in ("stationary","brightening","fading","streamer","inward","bright_artifact","dark_artifact") else 1
            if i>=4 and case in ("same_geometry_unrelated","unrelated_exterior","weak_tail","flat_diffuse","weak_concentrated"):
                label=2
            specs=[([110.,14.,1.],q,.7*angular,label)]
            if case in ("adjacent_directional","same_pa_two_radial","two_candidates") and i>=3:
                a=other if case=="adjacent_directional" else angular
                specs.append(([70. if case=="adjacent_directional" else 110.,12.,.8],
                              .8*a[:,None]*rg(r-12,2),.25*a,2))
            if case=="missing_previous" and i==3:
                specs=[]
            pars,q,w,labels=zip(*specs) if specs else ([],[],[],[])
            valid=np.ones((len(self.pa),len(self.rad)),bool)
            self.frames.append(Frame(i,int(self.times[i]),np.asarray(pars).reshape(-1,3),np.asarray(q).reshape(-1,*valid.shape),valid))
            self.weights.append(np.asarray(w).reshape(-1,len(self.pa)))
            self.truth.append(labels)
        self.available=available
        self.meta=pd.DataFrame(dict(status=status,current_rd_seconds=np.r_[dt,np.diff(times)]))
        self.originals=image
        self.coords=coords

    def context(self):
        return BridgeContext(self.signed,self.weights,self.meta,self.rad,d29.prior.V,self.rsun)


def run(root):
    loc=root/"synthetic"; loc.mkdir(parents=True)
    summary=[]; obs=[]; diag=[]; arrays={}
    for case in CASES:
        d=Synthetic(case)
        engine=Replay(d)
        by=defaultdict(list)
        birth_label={}
        for i,f in enumerate(d.frames):
            expected=d.truth[i]
            for m,a,_ in engine.step(f,bool(d.available[i])):
                by[m].extend((f.utc,int(t),int(k)) for t,k in zip(expected,a["ids"]))
                for o in a["objects"]:
                    track=o["track"]
                    slot=o["component"]
                    label=expected[slot]
                    if track:
                        birth_label.setdefault((m,track),label)
                    obs.append(dict(case=case,mode=m,frame=i,slot=slot,true_identity=label,
                        track=track,state=o["state"],wrong_continuation=bool(o["state"]=="continue" and
                            birth_label[m,track]!=label)))
                for row in a["trials"]:
                    b=row.get("bridge")
                    if b:
                        diag.append(dict(case=case,mode=m,frame=i,slot=row["component"],state=row["reason"],
                            fallback=bool(row.get("bridge_association")),**b))
        summary.extend(truth_metrics(case,"canonical_signed_RD_ideal_Q",m,by[m]) for m in MODES)
        # Controlled correspondence at a known physical image position, independent of birth eligibility.
        c=d.context()
        for i in (3,4,5):
            if not len(d.weights[i-1]) or not len(d.weights[i]):
                continue
            true_delta=float(d.coords[i]-d.coords[i-1])
            v=float(true_delta/(d.meta.current_rd_seconds.iloc[i]*kms_to_px_per_sec(1.,d.rsun)))
            b=c.evaluate(i,(i-1,0),0,400.)
            diag.append(dict(case=case,mode="oracle_geometry_only",frame=i,slot=0,
                truth_velocity=v,truth_shift=true_delta,**b))
        if case in ("outward","bright_artifact","same_geometry_unrelated","unrelated_exterior","nonshared","fov"):
            arrays[case+"_J"]=d.originals
            arrays[case+"_signed"]=d.signed
    pd.DataFrame(summary).to_csv(loc/"synthetic_truth_metrics.csv",index=False)
    pd.DataFrame(obs).to_csv(loc/"synthetic_identity_observations.csv",index=False)
    pd.DataFrame(diag).to_csv(loc/"artifact_false_bridge_controls.csv",index=False)
    np.savez_compressed(loc/"synthetic_original_images.npz",**arrays)


if __name__=="__main__":
    run(Path(sys.argv[1]))
