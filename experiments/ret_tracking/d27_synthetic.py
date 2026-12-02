"""Known motion controls and a fixed-grid connectivity sensitivity audit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking.d26_angular import profiles, start_state, step
from experiments.ret_tracking.d27_volume import Frame,Tracker,HOUR,CUTS,METHODS, guided

PA=np.arange(0.,360.,5.)
R=np.arange(22.,123.)
SPEED=np.arange(20.,2001.,20.)
RSUN=9.


def controls():
    names=("outward","growing","expanding","irregular_amplitude","pa_drift","pa_wrap","two_angular",
           "adjacent","partial_overlap","same_pa_sequential","same_pa_simultaneous","two_velocities",
           "outer_trailing","two_angular_peaks","fragment_gap","missing","irregular_cadence",
           "numerical_background","noise","transient","stationary_inward")
    rng=np.random.default_rng(27)
    for name in names:
        t=np.arange(10)/2
        if name=="irregular_cadence":
            t=np.r_[0,np.cumsum(rng.uniform(.27,.68,9))]
        valid=np.ones((len(t),len(PA),len(R)),bool)
        available=np.ones(len(t),bool)
        truth=np.zeros((2,*valid.shape),float)
        for i,x in enumerate(t):
            center=100.
            width=13.
            mass=9.
            r=45+7*x
            if name=="growing":
                mass*=.5+x/2
            if name=="expanding":
                width+=4*x
            if name=="irregular_amplitude":
                mass*=rng.uniform(.75,1.25)
            if name=="pa_drift":
                center+=5*x
            if name=="pa_wrap":
                center=(350+5*x)%360
            if name=="stationary_inward":
                r=79-6*x
            if name=="fragment_gap" and i==5 or name=="transient" and i!=4:
                mass=0.
            def component(c,w,rad,s,a):
                rr=np.exp(-.5*((R-rad)/s)**2)
                return profiles([[c,w,a]],PA)[0,:,None]*rr[None]/rr.sum()
            truth[0,i]=component(center,width,r,2.1,mass)
            if name in ("two_angular","adjacent","partial_overlap","same_pa_simultaneous","two_velocities"):
                second={"two_angular":230,"adjacent":134,"partial_overlap":119,
                        "same_pa_simultaneous":100,"two_velocities":126}[name]
                radial=65+(10 if name=="two_velocities" else 3)*x
                truth[1,i]=component(second,10.,radial,2.1,8.)
            elif name=="outer_trailing":
                truth[0,i]+=component(104.,12.,r-13,2.2,5.)
            elif name=="two_angular_peaks":
                truth[0,i]+=component(140.,10.,r-3,2.2,6.)
            elif name=="same_pa_sequential" and i>=5:
                truth[0,i]=0.
                truth[1,i]=component(center,width,43+7*(x-t[5]),2.1,mass)
        e=truth.sum(0)
        if name in ("numerical_background","noise"):
            e=(1e-10*e if name=="numerical_background" else rng.uniform(0,.002,e.shape))
            truth[:]=0.
        if name in ("transient","stationary_inward"):
            truth[:]=0.
        if name=="missing":
            e[5]=0.
            truth[:,5]=0.
            available[5]=False
            valid[5]=False
        yield name,np.rint(t*HOUR).astype(np.int64),available,valid,e,truth


def run(dest):
    dest.mkdir()
    metrics,rows,demonstrations=[],[],[]
    sample_scores=[]
    for name,t,available,valid,e,truth in controls():
        cold=start_state()
        nodes=[]
        for i,utc in enumerate(t):
            y=np.where(valid[i].any(-1),e[i].sum(-1),np.nan)
            out=step(cold,"G1",i,int(utc),y,available[i],PA)
            p=np.asarray(out["parameters"] if out else [],float).reshape(-1,3)
            q,*_=guided(p,PA,y,e[i],valid[i])
            nodes.append(Frame(i,int(utc),p,q,valid[i]))
        for cut in CUTS:
            tr=Tracker(cut=cut)
            dominant={m:[[],[]] for m in METHODS}
            assigned={m:[] for m in METHODS}
            archive={m:[] for m in METHODS}
            for i,f0 in enumerate(nodes):
                f=Frame(i,f0.utc,f0.params,f0.q,f0.valid)
                edges,log,_,_=tr.update(f,available[i],PA,R,SPEED,RSUN)
                for a in log:
                    rows.append(dict(case=name,cut=cut,**a))
                if cut==CUTS[1]:
                    for ed in edges:
                        if ed["current"]-ed["previous"]==1:
                            def label(frame,j):
                                r=(nodes[frame].q[j][None]*truth[:,frame]).sum((1,2))
                                return int(r.argmax()) if r.max()>0 else -1
                            k,l=label(ed["previous"],ed["old"]),label(ed["current"],ed["new"])
                            sample_scores.append(dict(case=name,same_reference=k==l and k>=0,**ed))
                for m in METHODS:
                    ids=f.ids[m]
                    archive[m].append(ids.tolist())
                    assigned[m].append(len(set(ids)-{0}))
                    for j in range(2):
                        r=(f.q*truth[j,i][None]).sum((1,2))
                        # Evaluation only: footprint's greatest positive-evidence contributor.
                        jx=int(r.argmax()) if len(r) else 0
                        dominant[m][j].append(int(ids[jx]) if len(r) and r[jx]>0 else 0)
            for m in METHODS:
                dom=dominant[m]
                dom0=[a for a in dom[0] if a]
                active_truth=(truth.sum((2,3))>0)
                visible_both=[i for i in range(len(t)) if active_truth[:,i].all()]
                first=[next((i for i,x in enumerate(a) if x>0),None) for a in dom]
                onset=[next((i for i,x in enumerate(a) if x),None) for a in active_truth]
                lag=[(t[a]-t[b])/HOUR if a is not None and b is not None else np.nan for a,b in zip(first,onset)]
                metrics.append(dict(case=name,cut=cut,mode=m,components=sum(len(f.params) for f in nodes),
                    births=tr.counters[m]-1,truth0_ids=len(set(dom0)),truth0_switches=sum(a!=b for a,b in zip(dom0,dom0[1:])),
                    same_id_simultaneous=sum(dom[0][i]==dom[1][i] and dom[0][i]>0 for i in visible_both),
                    first_latency_h=lag[0],second_latency_h=lag[1],
                    same_id_sequential=bool(set(dom0)&(set(dom[1])-{0}))))
                if cut==CUTS[1]:
                    demonstrations.append(dict(case=name,mode=m,dominant=dom,all_ids=archive[m]))
        if name in ("fragment_gap","outer_trailing","same_pa_sequential","same_pa_simultaneous"):
            np.savez_compressed(dest/f"{name}.npz",evidence=e,truth=truth,utc=t,pa=PA,radius=R)
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)
    pd.DataFrame(sample_scores).to_csv(dest/"score_calibration.csv",index=False)
    for name,a in (("decisions.jsonl",rows),("examples.jsonl",demonstrations)):
        with (dest/name).open("x") as f:
            for x in a:
                f.write(json.dumps(x)+"\n")
