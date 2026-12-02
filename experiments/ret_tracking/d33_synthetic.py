"""Ideal motion identity controls and unchanged synthetic RD reruns."""
import argparse
from collections import defaultdict

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN,SPEEDS,generate
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d32_synthetic import actual,GRID,SUN
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d33_model import Model,frames_witness,matched_null
from experiments.ret_tracking.run_d33 import OUT,Pipeline,PRIMARY,d29,write

CASES=("outward","initial_after_reset","angular_drift","abrupt_unrelated","acceleration","deceleration",
       "same_pa_different_radial","independent_PA","similar_velocity","broad_splits","narrow_broad",
       "front_trailing_flip","front_trailing","valid_missing","multiple_missing","qc_missing",
       "actual_reset","wrap","broad_drift","narrow_drift","competing","shared_history",
       "single","stationary","slow_outward","inward","appearance_without_motion","out_of_FOV")
VEL=np.unique(np.r_[SPEEDS,60.,120.])


def new_fixture(case):
    cases={"initial_after_reset","abrupt_unrelated","deceleration","same_pa_different_radial","similar_velocity",
           "broad_splits","narrow_broad","multiple_missing","actual_reset","broad_drift","narrow_drift",
           "competing","shared_history","slow_outward","appearance_without_motion"}
    if case not in cases:
        yield from generate(case)
        return
    radial=RADIUS
    pa=PA
    times=np.arange(9)*1800.
    if case in ("actual_reset","initial_after_reset"):
        times[4:]+=7200.
    for i,seconds in enumerate(times):
        t=seconds
        event=1
        ang=110.
        width=14.
        v=400.
        radius=38+kms_to_px_per_sec(v,RSUN)*t
        if case in ("actual_reset","initial_after_reset") and i>=4:
            event=2
            radius=47+kms_to_px_per_sec(v,RSUN)*(t-times[4])
        if case=="slow_outward":
            radius=38+kms_to_px_per_sec(60.,RSUN)*t
        if case=="deceleration":
            radius=38+13*i-.65*i*i
        if case in ("abrupt_unrelated","same_pa_different_radial","appearance_without_motion") and i>=4:
            event=2 if case!="appearance_without_motion" else 0
            radius=48+(i-4)*2 if event==2 else 75
            ang=198. if case=="abrupt_unrelated" else 110.
        if case=="appearance_without_motion":
            event=0
            radius=75
        if case in ("broad_drift","narrow_drift"):
            ang=110.+3*i
            width=32. if case=="broad_drift" else 7.
        if case=="narrow_broad":
            width=8. if i<4 else 32.
        if case=="broad_splits" and i<4:
            width=34.
        specs=[(event,ang,radius,width)]
        if case in ("similar_velocity","competing","shared_history","broad_splits") and (
                case not in ("shared_history","broad_splits") or i>=4):
            angle=118. if case=="competing" else (55. if case=="shared_history" else 150.)
            dist=28+kms_to_px_per_sec(400. if case=="similar_velocity" else 200.,RSUN)*t
            specs.append((2,angle,dist,14.))
        if case=="multiple_missing" and i in (3,4):
            specs=[]
        if case=="appearance_without_motion" and i>0:
            specs=[]
        fields=[];pars=[];truth=[]
        for event,ang,rad,width in specs:
            if rad>radial[-1]:
                continue
            ap=np.exp(-.5*((((pa-ang+180)%360)-180)/width)**2)
            rp=np.exp(-.5*((radial-rad)/1.3)**2)
            fields.append(ap[:,None]*rp[None])
            pars.append([ang,width,1.])
            truth.append(event)
        f=Frame(i,int(seconds*1e9),np.array(pars).reshape(-1,3),np.array(fields).reshape(-1,len(pa),len(radial)),
                np.ones((len(pa),len(radial)),bool))
        yield f,np.asarray(truth),True


def ideal(root):
    score=[]; objects=[]; motion=[]; null=[]
    for case in CASES:
        tr=Pipeline(PA,RADIUS,VEL,RSUN,(*PRIMARY,"P1-null"))
        per=defaultdict(list)
        witnessed={}
        for f,truth,available in new_fixture(case):
            witnessed.update({w.key:w for w in frames_witness(f,PA)})
            for m,r,*_ in tr.step(f,available):
                ids=r["ids"]
                per[m].extend((f.utc,int(y),int(k)) for y,k in zip(truth,ids))
                for j,(y,k,o) in enumerate(zip(truth,ids,r["objects"])):
                    objects.append(dict(case=case,mode=m,frame=f.idx,component=j,truth=int(y),track=k,state=o["state"]))
                    if o["state"]=="confirm" and case in ("stationary","slow_outward","inward"):
                        h=o["fit"]
                        fit=Model.from_ridge(h,f.utc)
                        detail=matched_null(fit,[witnessed[tuple(k)] for k in h["members"]],PA,RADIUS,RSUN,VEL)
                        null.append(dict(case=case,mode=m,frame=f.idx,velocity=fit.velocity,pa=fit.pa,**detail))
                if m!="P0":
                    for q in r["trials"]:
                        motion.append(dict(case=case,mode=m,frame=f.idx,**{k:v for k,v in q.items() if
                                      k not in ("old","proposed","accepted","old_support","new_support","pa_score")}))
        score.extend(truth_metrics(case,"ideal",m,per[m]) for m in tr.modes)
    write(root/"ideal_summary.csv",score)
    write(root/"ideal_objects.csv",objects)
    write(root/"motion_updates.csv",motion)
    write(root/"stationary_slow_diagnostic.csv",null)


def from_rd(root):
    stats=[]; groups=[]
    for case in ("outward","ongoing_gap","partial_first","stationary","mixed","weak"):
        engine=Pipeline(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,("P0","P1","P2","P4-1","P5-1","P1-null"))
        by=defaultdict(list)
        for i,utc,first,truth,rows in actual(case):
            a=rows["B2"]
            mask=a["valid"]
            evidence=np.where(mask,a["evidence"],0)
            y=d29.raw.project(a["evidence"][None],mask[None],2)[0][0]
            obj=fit_row(y,GRID.pa_bins,100)
            q=d29.model(obj["parameters"],obj["background"],y,GRID.pa_bins)
            frame=Frame(i,int(utc),q["p"],q["w"][:,:,None]*evidence,mask)
            labels=[]
            for x in frame.q:
                lab=0
                if truth and x.sum()>0:
                    label,strong=max(((t,x[h].sum()/x.sum()) for t,h in truth.items()),key=lambda z:z[1])
                    lab=label if strong>=.15 else 0
                labels.append(lab)
            for m,row,*_ in engine.step(frame,True):
                by[m].extend((int(utc),l,k) for l,k in zip(labels,row["ids"]))
                groups.extend(dict(case=case,mode=m,frame=i,initial=first,component=j,truth=y,track=k)
                              for j,(y,k) in enumerate(zip(labels,row["ids"])))
        stats.extend(truth_metrics(case,"synthetic_RD",m,by[m]) for m in engine.modes)
    write(root/"ret_summary.csv",stats)
    write(root/"ret_objects.csv",groups)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id/"synthetic"
    root.mkdir(parents=True)
    ideal(root)
    from_rd(root)


if __name__=="__main__":
    main()
