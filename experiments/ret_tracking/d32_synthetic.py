"""Reset controls with actual D1-F1 estimation, plus ideal tracker fixtures."""
import argparse

import numpy as np
from scipy.ndimage import gaussian_filter

from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry,polarities
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.run_d23_static_ablation import select
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN,SPEEDS,generate
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d31_global import GlobalTracker
from experiments.ret_tracking.d32_initial import OUT,fit_row,segments,d29
from experiments.ret_tracking.run_d32 import write

CASES=("outward","weak","stationary","slow_streamer","transient","initial_noise","mixed","inward",
       "two_events","partial_first","partial_history","background","ongoing_gap","gain_change")
GRID=PolarGridGeometry(127.5,127.5)
SUN=12.


def image_fixture(case):
    yy,xx=np.indices((256,256),dtype=float)
    r=np.hypot(xx-127.5,yy-127.5)
    pa=np.degrees(np.arctan2(127.5-xx,yy-127.5))%360
    times=np.arange(5)*1800.
    truth_ids=[1]*len(times)
    if case in ("two_events","ongoing_gap","gain_change"):
        times=np.r_[np.arange(4)*1800.,12600.+np.arange(4)*1800.]
        truth_ids=[1]*len(times)
        if case=="two_events":
            truth_ids[4:]=[2]*4
    rng=np.random.default_rng(32)
    fields=[]; valid=[]; atomic=[]
    base=(r>=22)&(r<=122.5)
    pp=GRID.pa_bins[:,None]
    rr=GRID.r_bins[None]
    for i,t in enumerate(times):
        truth=truth_ids[i]
        ang=105. if truth==1 else 190.
        drift=kms_to_px_per_sec(450.,SUN)*(t if truth==1 else t-12600.)
        center=42.+drift
        template=np.exp(-.5*((((pa-ang+180)%360)-180)/14.)**2-.5*((r-center)/2.5)**2)
        support=(np.abs(((pp-ang+180)%360)-180)<=28)&(abs(rr-center)<=5)
        image=rng.normal(0,.07,r.shape)
        mask=base.copy()
        if case in ("stationary","slow_streamer","mixed"):
            a=105. if case!="mixed" else 120.
            stat=np.exp(-.5*((((pa-a+180)%360)-180)/13.)**2-.5*((r-47)/3.)**2)
            image+=2.8*stat*(1+.12*i if case=="slow_streamer" else 1.)
        true=case in ("outward","weak","mixed","two_events","partial_first","partial_history","ongoing_gap","gain_change")
        if true:
            image+=(.09 if case=="weak" else 2.0)*template
        if case=="inward":
            image+=2.2*np.exp(-.5*((((pa-105+180)%360)-180)/14.)**2-.5*((r-(85-drift))/2.5)**2)
        if case=="transient" and i==0:
            image+=5*template
        if case=="initial_noise" and i==0:
            image+=rng.normal(0,6,r.shape)*np.exp(-.5*((((pa-90+180)%360)-180)/12.)**2)
        if case=="partial_first" and i==0 or case=="partial_history" and i>0:
            mask &= ~((pa>103)&(pa<117)&(r>49))
        if case=="gain_change" and i>=4:
            image*=3.5
            image+=.45*(r/122.5)
        fields.append(image.astype(np.float32))
        valid.append(mask)
        atomic.append({truth:support} if true else {})
    return times,np.asarray(fields),np.asarray(valid),atomic


def prep(images,masks):
    p=[];v=[]
    for rd,valid in zip(images,masks):
        num=gaussian_filter(np.where(valid,rd,0),1.,mode="constant",cval=0)
        den=gaussian_filter(valid.astype(float),1.,mode="constant",cval=0)
        ok=valid&(den>0)
        s=np.full(rd.shape,np.nan,np.float32)
        s[ok]=num[ok]/den[ok]
        z=np.zeros_like(rd)
        z[ok]=(s[ok]-float(s[ok].mean()))/float(s[ok].std())
        x,m=polarities(z,valid,GRID)
        p.append(x[0]);v.append(m)
    return np.asarray(p),np.asarray(v)


def actual(case):
    time,img,mask,truth=image_fixture(case)
    p,v=prep(img,mask)
    ns=(time*1e9).astype(np.int64)
    first,_,_,_=segments(ns,np.ones(len(ns),bool))
    for i,t in enumerate(time):
        win,_=get_trailing_window_indices(time[:i+1],i,6.)
        volumes=compute_d1f_volumes_at_t(p,v,GRID.r_bins,time,i,win,d29.prior.V,SUN,3.,static_ablation=True)
        base=select(volumes,v[i].T,d29.prior.V,0)
        rows={"B0":base}
        for policy,m in (("B1",1),("B2",3)):
            rows[policy]=select(volumes,v[i].T,d29.prior.V,m) if first[i] else base
        yield i,ns[i],bool(first[i]),truth[i],rows


def run(root,case_filter=None):
    root.mkdir(parents=True,exist_ok=True)
    details=[]; summary=[]; truth_rows=[]
    for case in (case_filter or CASES):
        machines={(b,m):GlobalTracker(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,score=s,width=w)
                  for b in ("B0","B1","B2") for m,s,w in (("M3","S0",1),("M4","S2",2))}
        groups={k:[] for k in machines}
        seen_truth=set()
        for i,utc,first,truth,rows in actual(case):
            seen_truth.update(truth)
            truth_rows.append(dict(case=case,frame=i,utc=utc,source_truth=";".join(map(str,truth)),first=first))
            for b,a in rows.items():
                valid=a["valid"]
                e=np.where(valid,a["evidence"],0)
                y=d29.raw.project(a["evidence"][None],valid[None],2)[0][0]
                f=fit_row(y,GRID.pa_bins,100)
                x=d29.model(f["parameters"],f["background"],y,GRID.pa_bins)
                frame=Frame(i,int(utc),x["p"],x["w"][:,:,None]*e,valid)
                labels=[]
                for q in frame.q:
                    label=0
                    if truth and q.sum()>0:
                        label,density=max(((k,q[s].sum()/q.sum()) for k,s in truth.items()),key=lambda v:v[1])
                        if density<.15:
                            label=0
                    labels.append(label)
                for m in ("M3","M4"):
                    ids,obj,*_=machines[b,m].update(frame,True)
                    groups[b,m].extend((utc,j,int(k)) for j,k in zip(labels,ids))
                    details.append(dict(case=case,frame=i,first=first,policy=b,method=m,gaussians=len(ids),
                                        mass=e.sum(),public=int((ids>0).sum()),truth=";".join(map(str,labels)),
                                        ids=";".join(map(str,ids)),max_support=np.nanmax(a["trajectory_n_valid"])))
        for (b,m),objects in groups.items():
            summary.append(dict(**truth_metrics(case,"synthetic_RD",m,objects),policy=b,source_truth=len(seen_truth)))
        print(case,flush=True)
    qualifier="-"+case_filter[0] if case_filter else ""
    write(root/f"synthetic_frames{qualifier}.csv",details)
    write(root/f"synthetic_metrics{qualifier}.csv",summary)
    write(root/f"synthetic_truth{qualifier}.csv",truth_rows)


def ideal(root):
    rows=[]
    for case in ("outward","stationary","single","inward","valid_missing"):
        for b in ("B0","B1","B2"):
            for m,s,w in (("M3","S0",1),("M4","S2",2)):
                tracker=GlobalTracker(PA,RADIUS,SPEEDS,RSUN,score=s,width=w)
                logs=[]
                for f,truth,available in generate(case):
                    if f.idx==0:
                        if b=="B0":
                            f=Frame(f.idx,f.utc,f.params[:0],f.q[:0],f.valid)
                            truth=truth[:0]
                        elif b=="B2":
                            f.q*=.5
                    ids,*_=tracker.update(f,available)
                    logs.extend((f.utc,t,int(k)) for t,k in zip(truth,ids))
                rows.append(dict(**truth_metrics(case,"ideal",m,logs),policy=b))
    write(root/"ideal.csv",rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    p.add_argument("--case",choices=CASES)
    p.add_argument("--ideal-only",action="store_true")
    a=p.parse_args()
    root=OUT/a.run_id/"synthetic"
    if not a.ideal_only:
        run(root,[a.case] if a.case else None)
    if not a.case:
        root.mkdir(parents=True,exist_ok=True)
        ideal(root)


if __name__=="__main__":
    main()
