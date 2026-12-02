"""Independent truth evaluation for exclusive competition and residual separation."""
import argparse
from collections import defaultdict

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN,generate
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d32_synthetic import actual,GRID,SUN
from experiments.ret_tracking.d33_synthetic import VEL,new_fixture
from experiments.ret_tracking.d34_audits import ROOT
from experiments.ret_tracking.run_d34 import Replay,PRIMARY,d29,write

CUSTOM=("weak_competitor","strong_competitor","small_concentrated","large_true","similar_scores","exact_tie",
        "radial_expansion","angular_expansion","two_tracks_one_object","loser_independent","duplicate_birth",
        "background_zero_p04")
REUSE=("outward","broad_splits","acceleration","deceleration","angular_drift","abrupt_unrelated",
       "same_pa_different_radial","front_trailing_flip","valid_missing","multiple_missing","competing",
       "wrap","out_of_FOV","stationary","slow_outward","single","initial_after_reset","shared_history")
CASES=(*REUSE,*CUSTOM)


def fixture(case):
    if case not in CUSTOM:
        yield from new_fixture(case)
        return
    for f,t,available in generate("independent_PA" if case=="two_tracks_one_object" else "outward"):
        q=f.q.copy()
        p=f.params.copy()
        if f.idx>=3:
            if case=="two_tracks_one_object":
                q=q.sum(0)[None]
                p=np.array([[150.,35.,1.]])
                t=np.array([0])  # Merged observation, no known single correct owner.
            elif case in ("radial_expansion","angular_expansion"):
                angular=q[0].sum(1)
                radial=q[0].sum(0)
                if case=="radial_expansion":
                    center=np.dot(radial,RADIUS)/radial.sum()
                    radial=np.exp(-.5*((RADIUS-center)/(1.3+f.idx))**2)
                else:
                    diff=(PA-p[0,0]+180)%360-180
                    p[0,1]=14+3*f.idx
                    angular=np.exp(-.5*(diff/p[0,1])**2)
                q=(angular[:,None]*radial)[None]/max(angular.sum()*radial.sum(),1e-12)*f.q.sum()
            elif case!="background_zero_p04":
                original=q[0]
                rival=original.copy()
                stretch=None
                amount={"weak_competitor":.20,"strong_competitor":4.,"small_concentrated":.12,"large_true":.80,
                        "similar_scores":1.,"exact_tie":1.,"loser_independent":.75,"duplicate_birth":.65}[case]
                if case in ("weak_competitor","strong_competitor"):
                    rival=np.roll(original,1,axis=1)
                    rival[:,:1]=0
                elif case=="small_concentrated":
                    rival=original**2
                elif case=="large_true":
                    rival=original**3
                    q[0]*=2
                elif case=="similar_scores":
                    rival=.9999*original+.0001*np.roll(original,1,axis=1)
                elif case=="loser_independent":
                    shift=min(f.idx-2,4)
                    rival=np.roll(original,shift,axis=1)
                    rival[:,:shift]=0
                    if f.idx>=4:
                        rival=np.roll(rival,2*(f.idx-3),axis=0)
                elif case=="duplicate_birth":
                    rival=np.roll(original,1,axis=0)
                q=np.concatenate((q,(amount*rival)[None]))
                p=np.vstack((p,p[0]))
                p[-1,2]=amount
                t=np.r_[t,2 if case=="loser_independent" else 0]
        yield Frame(f.idx,f.utc,p,q,f.valid),t,available


def evaluate(root):
    result=[]; objects=[]; competition=[]; residual=[]
    for name in CASES:
        tr=Replay(PA,RADIUS,VEL,RSUN,PRIMARY,1.)
        by=defaultdict(list)
        for f,truth,available in fixture(name):
            # Threshold test with complete Q and residual using independent signs, no main allocator rewrite.
            for mode,r,_ in tr.step(f,available):
                by[mode].extend((f.utc,int(y),int(k)) for y,k in zip(truth,r["ids"]))
                for obj,y,k in zip(r["objects"],truth,r["ids"]):
                    objects.append(dict(case=name,mode=mode,frame=f.idx,component=obj["component"],truth=int(y),
                                        track=k,state=obj["state"]))
                for z in r["trials"]:
                    if "s2" in z:
                        competition.append(dict(case=name,mode=mode,frame=f.idx,**{k:z.get(k) for k in (
                            "track","component","eligible","s2","absolute","aligned","reason","margin")}))
                if name=="background_zero_p04":
                    for j,k in enumerate(r["ids"]):
                        if k:
                            q=f.q[j]
                            total=q+2*q
                            science=int((q>total-q).sum())
                            residual.append(dict(case=name,mode=mode,frame=f.idx,confirmed=k,total=float(total.sum()),
                                        residual_mass=float((2*q).sum()),science_pixels=science))
        result.extend(truth_metrics(name,"ideal",m,by[m]) for m in tr.modes)
    write(root/"ideal_metrics.csv",result)
    write(root/"ideal_objects.csv",objects)
    write(root/"ideal_competitions.csv",competition)
    write(root/"ideal_background_allocation.csv",residual)


def synthetic_rd(root):
    result=[]; objects=[]
    for name in ("outward","mixed","ongoing_gap","stationary","gain_change","partial_first"):
        tr=Replay(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,PRIMARY,1.)
        by=defaultdict(list)
        for i,utc,first,truth,frames in actual(name):
            z=frames["B2"]
            v=z["valid"]
            e=np.where(v,z["evidence"],0)
            y=d29.raw.project(z["evidence"][None],v[None],2)[0][0]
            fit=fit_row(y,GRID.pa_bins,100)
            x=d29.model(fit["parameters"],fit["background"],y,GRID.pa_bins)
            f=Frame(i,int(utc),x["p"],x["w"][:,:,None]*e,v)
            labels=[]
            for q in f.q:
                found=[(float(q[mask].sum())/max(float(q.sum()),1e-15),j) for j,mask in truth.items()]
                best,j=max(found,default=(0.,0))
                labels.append(j if best>=.15 else 0)
            for mode,r,_ in tr.step(f,True):
                by[mode].extend((int(utc),j,int(k)) for j,k in zip(labels,r["ids"]))
                objects.extend(dict(case=name,mode=mode,frame=i,component=j,truth=y,track=k)
                              for j,(y,k) in enumerate(zip(labels,r["ids"])))
        result.extend(truth_metrics(name,"synthetic_RD",m,by[m]) for m in tr.modes)
    write(root/"rd_metrics.csv",result)
    write(root/"rd_objects.csv",objects)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--run-id",default="v01")
    a=cli.parse_args()
    root=ROOT/a.run_id/"synthetic"
    root.mkdir(parents=True)
    evaluate(root)
    synthetic_rd(root)


if __name__=="__main__":
    main()
