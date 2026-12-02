"""Mass calibration and independent ideal/RET-estimated velocity controls."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d27_synthetic import controls,PA,R,RSUN,SPEED
from experiments.ret_tracking.d27_volume import HOUR
from experiments.ret_tracking.d28_tracker import observe,Tracker,MODES
from experiments.ret_tracking.d26_angular import start_state,step,profiles
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d22_online_evidence import project
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

GRID=(.001,.01,.1,1.)
SPEED_UNIT=1/(3600*kms_to_px_per_sec(1.,RSUN))


def examples():
    for name,t,a,valid,e,truth in controls():
        v=np.full(e.shape,7*SPEED_UNIT)
        if name in ("two_velocities","outer_trailing","same_pa_simultaneous"):
            v[:,:,R>=63]=10*SPEED_UNIT
            v[:,:,R<63]=5*SPEED_UNIT
        yield name,t,a,valid,e,truth,v
    for name in ("uniform","weak_outward","strong_weak","growth","decay","differential","accidental",
                 "fast","slow","accelerating","biased","noisy_velocity","partial_velocity","exit"):
        t=np.arange(8)*.5
        truth=np.zeros((2,len(t),len(PA),len(R)))
        v=np.zeros(truth.shape[1:])
        rng=np.random.default_rng(28)
        for i,h in enumerate(t):
            rate={"fast":18.,"slow":2.}.get(name,7.)
            r=45+rate*h
            if name=="exit":
                r=104+rate*h
            if name=="accelerating":
                r+=1.5*h*h
            if name=="accidental" and i>=4:
                r+=19
            scale={"weak_outward":.006,"growth":.7+2*h,"decay":3/(1+h)}.get(name,1.)
            def object(c,rr,amp):
                radial=np.exp(-.5*((R-rr)/2.)**2)
                return profiles([[c,12.,amp]],PA)[0,:,None]*radial[None]/radial.sum()
            truth[0,i]=object(105.,r,10*scale)
            if name=="accidental" and i>=4:
                truth[1,i]=truth[0,i];truth[0,i]=0.
            if name=="strong_weak":
                truth[1,i]=object(212.,54+4*h,.18)
            if name=="differential":
                truth[0,i]+=object(105.,34+3*h,6.)
            v[i]=SPEED_UNIT*(rate+(3*h if name=="accelerating" else 0.))
            if name=="differential":
                v[i,:,R<(r+34+3*h)/2]=3*SPEED_UNIT
            if name=="biased":
                v[i]*=1.9
            if name=="noisy_velocity":
                v[i]*=rng.uniform(.25,1.8,v[i].shape)
            if name=="partial_velocity":
                v[i,::2]=np.nan
        e=truth.sum(0)
        yield name,(t*HOUR).astype(np.int64),np.ones(len(t),bool),np.ones(e.shape,bool),e,truth,v


def estimator_cases():
    for case,t,a,valid,e,truth,v in examples():
        if case not in ("uniform","differential","weak_outward","accidental","fast","slow","accelerating","biased"):
            continue
        ut=t/1e9
        polar=e.transpose(0,2,1)
        masks=valid.transpose(0,2,1)
        ev,vv,fov=[],[],[]
        for i in range(len(t)):
            win,_=get_trailing_window_indices(ut,i,6.)
            f=compute_d1f_volumes_at_t(polar,masks,R,ut,i,win,SPEED,RSUN,3.)
            r=project(f,valid[i],SPEED)
            ev.append(np.nan_to_num(r["evidence"]))
            vv.append(r["velocity"])
            fov.append(r["valid"])
        yield case,t,a,np.asarray(fov),np.asarray(ev),truth,np.asarray(vv)


def fit_case(name,t,a,valid,e,truth,v,kind):
    state=start_state()
    fitted=[]
    for i in range(len(t)):
        proj=np.where(valid[i].any(1),np.where(valid[i],e[i],0).sum(1),np.nan)
        h=step(state,"G1",i,int(t[i]),proj,bool(a[i]),PA)
        p=np.asarray(h["parameters"] if h else [],float).reshape(-1,3)
        fitted.append(observe(i,t[i],p,PA,e[i],valid[i],proj,v[i],0.)[0])
    return name,t,a,truth,fitted,kind


def audit(cases):
    rows=[]
    for name,t,a,truth,fs,kind in cases:
        for o in fs:
            i=o.frame.idx
            for k,(p,m,q) in enumerate(zip(o.frame.params,o.mass,o.frame.q)):
                overlap=np.minimum(q[None],truth[:,i]).sum((1,2))
                j=int(overlap.argmax()) if overlap.max()>0 else -1
                rows.append(dict(case=name,kind=kind,frame=i,utc_ns=int(t[i]),component=k,
                    amplitude=p[2],mass=m,effective_support=m*m/max((q*q).sum(),1e-300),
                    maximum=q.max(),reference=j))
    return pd.DataFrame(rows)


def evaluate(cases,cut):
    metrics,edges=[] ,[]
    for name,t,a,truth,fs,kind in cases:
        for score_cut in (.15,.25,.35):
            tr=Tracker(cut,score_cut)
            h={m:[[],[]] for m in MODES}
            labels={}
            result={m:dict(correct=0,false=0,missed=0,ambiguous=0,rejected=0) for m in MODES}
            for o in fs:
                i=o.frame.idx
                o.selected=o.mass>=cut
                es,log,_,_=tr.update(o,bool(a[i]),PA,R,SPEED,RSUN)
                for j,q in enumerate(o.frame.q):
                    rr=np.minimum(q[None],truth[:,i]).sum((1,2))
                    labels[i,j]=int(rr.argmax()) if rr.max()>0 else -1
                if score_cut==.25:
                    edges.extend(dict(case=name,kind=kind,**x) for x in es if x["current"]-x["previous"]==1)
                for x in log:
                    m=x["mode"]
                    flag=x["reason"]
                    if flag=="continue":
                        e=x["link"]
                        ref1=labels[e["previous"],e["old"]]
                        ref2=labels[i,x["component"]]
                        result[m]["correct" if ref1==ref2 and ref1>=0 else "false"]+=1
                    elif flag=="birth" and i and labels.get((i,x["component"]),-1)>=0:
                        lab=labels[i,x["component"]]
                        if truth[lab,i-1].sum()>0:
                            result[m]["missed"]+=1
                    elif flag.startswith("ambiguous"):
                        result[m]["ambiguous"]+=1
                    elif flag=="mass_rejected":
                        result[m]["rejected"]+=1
                for m in MODES:
                    for j in range(2):
                        rr=np.minimum(o.frame.q,truth[j,i][None]).sum((1,2))
                        h[m][j].append(int(o.frame.ids[m][rr.argmax()]) if rr.max(initial=0)>0 else 0)
            for m in MODES:
                x=[np.flatnonzero(x.sum((1,2))>0).tolist() for x in truth]
                hh=h[m]
                seq=[[x for x in hist if x] for hist in hh]
                lag=[]
                for j in range(2):
                    hits=np.flatnonzero(np.array(hh[j])>0)
                    lag.append((t[hits[0]]-t[x[j][0]])/HOUR if len(hits) and x[j] else np.nan)
                metrics.append(dict(case=name,kind=kind,cut=score_cut,mode=m,births=tr.counters[m]-1,
                    id_switches=sum(sum(a!=b for a,b in zip(s,s[1:])) for s in seq),
                    shared_reference_ids=len(set(seq[0])&set(seq[1])),first_latency_h=lag[0],second_latency_h=lag[1],
                    **result[m]))
    return metrics,edges


def run(root):
    start=perf_counter()
    root.mkdir(parents=True)
    c=[fit_case(*q,"ideal") for q in examples()]
    c += [fit_case(*q,"RET") for q in estimator_cases()]
    tab=audit(c)
    tab.to_csv(root/"mass_audit.csv",index=False)
    near=tab.query("case=='numerical_background' and kind=='ideal'").mass
    weak=tab.query("case=='weak_outward' and kind=='ideal' and reference>=0").mass
    # Logarithmic scale bracket. Protect every fitted weak-motion object in this control.
    cut=max(x for x in GRID if x>near.max() and x<=weak.min())
    pd.DataFrame([dict(cut=x,near_rejected=int((near<x).sum()),near_total=len(near),
                       weak_remaining=int((weak>=x).sum()),weak_total=len(weak),
                       background_remaining=int((tab.query("reference<0").mass>=x).sum())) for x in GRID]).to_csv(
                           root/"mass_sensitivity.csv",index=False)
    m,e=evaluate(c,cut)
    pd.DataFrame(m).to_csv(root/"tracking.csv",index=False)
    pd.DataFrame(e).to_csv(root/"scores.csv.gz",index=False)
    (root/"frozen.json").write_text(json.dumps(dict(mass_cut=cut,association=.25,sensitivity=GRID,
        graph_guidance="V2",rule="largest audited log candidate rejecting numerical objects and retaining every ideal weak fitted object",
        seconds=perf_counter()-start),indent=2)+"\n")
