"""D30 truth fixtures, broad-object controls, and unchanged RET/F3 replay."""
import argparse

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_synthetic import CASES,PA,RADIUS,RSUN,SPEEDS,generate
from experiments.ret_tracking.d29_gaussian import candidates,choose
from experiments.ret_tracking.d28_synthetic import estimator_cases
from experiments.ret_tracking import d28_synthetic as ret
from experiments.ret_tracking.run_d31 import OUT,machines,step,write,d29
from experiments.ret_tracking.d31_global import GlobalTracker,discovery,scan


def augment(case):
    for f,truth,available in generate("front_trailing"):
        f.q*=1.
        r=45 + (f.idx*1800)*400*RSUN/696000.
        x=(RADIUS-r+15)/(4+f.idx)
        tail=np.exp(-.5*x*x)
        angular=np.exp(-.5*((PA-110)/14.)**2)
        amp={"broad_bright_trailing":5.,"broad_weak_trailing":.2,"changing_tail":.2+3*(f.idx%2)}[case]
        f.q[0]+=amp*angular[:,None]*tail
        yield f,truth,available


def truth_metrics(name,kind,method,observations):
    live=[(f,t,i) for f,t,i in observations if i]
    memberships={}
    for _,t,i in live:
        memberships.setdefault(i,set()).add(t)
    ids=np.unique([t for _,t,_ in observations if t])
    covered=set(t for _,t,_ in live)-{0}
    fragments=sum(max(0,len({i for _,lab,i in live if t==lab})-1) for t in ids)
    switches=sum(sum(x!=y for x,y in zip(seq[:-1],seq[1:])) for t in ids
                 for seq in [[i for _,lab,i in live if lab==t]])
    latencies=[(min(f for f,l,i in live if l==t)-min(f for f,l,i in observations if l==t))/6e10 for t in covered]
    return dict(case=name,kind=kind,method=method,truth=len(ids),covered=len(covered),
                wrong=sum(0 in x for x in memberships.values()),merges=sum(len(x-{0})>1 for x in memberships.values()),
                fragments=fragments,id_switches=switches,median_latency=np.median(latencies) if latencies else "")


def ideal(root):
    controls=(*CASES,"broad_bright_trailing","broad_weak_trailing","changing_tail")
    summary=[]; sensitivity=[]; observations=[]
    for case in controls:
        tr=machines(PA,RADIUS,SPEEDS,RSUN)
        variants={f"{score}-w{w}":GlobalTracker(PA,RADIUS,SPEEDS,RSUN,score,w)
                  for score in ("S0","S2") for w in (0,1,2,4,8)}
        recent={m:[] for m in (*tr,*variants)}
        source=generate(case) if case in CASES else augment(case)
        for f,truth,avail in source:
            for m,state in {**tr,**variants}.items():
                ids,rows,hyp,*_=step(m,state,f,avail)
                recent[m].extend((f.utc,int(y),int(i)) for y,i in zip(truth,ids))
                if m in tr:
                    observations.extend(dict(case=case,method=m,frame=f.idx,component=j,truth=int(y),track=int(i),
                                             state=rows[j]["state"]) for j,(y,i) in enumerate(zip(truth,ids)))
        for m,r in recent.items():
            (summary if m in tr else sensitivity).append(truth_metrics(case,"ideal",m,r))
    write(root/"ideal.csv",summary)
    write(root/"ideal_objects.csv",observations)
    write(root/"corridor.csv",sensitivity)


def estimated(root, source=estimator_cases, suffix=""):
    results=[]; qualification=[]
    for name,t,a,valid,e,truth,_ in source():
        tr=machines(ret.PA,ret.R,ret.SPEED,ret.RSUN)
        recent={m:[] for m in tr}
        for i in range(len(t)):
            evidence=np.where(valid[i],e[i],0.)
            p=np.where(valid[i].any(1),evidence.sum(1),np.nan)
            best,_,_=choose(list(candidates(p,ret.PA,True)),100.)
            x=d29.model(best["p"],best["b"],p,ret.PA)
            f=Frame(i,int(t[i]),x["p"],x["w"][:,:,None]*evidence,valid[i])
            labels=[]
            for j,q in enumerate(f.q):
                overlap=np.minimum(q[None],truth[:,i]).sum((1,2))
                label=int(overlap.argmax()+1) if overlap.max()>0 else 0
                labels.append(label)
                qualification.append(dict(case=name,frame=i,component=j,mass=x["m"][j],truth=label))
            for m,state in tr.items():
                ids,*_=step(m,state,f,bool(a[i]))
                recent[m].extend((f.utc,y,int(k)) for y,k in zip(labels,ids))
        for m,r in recent.items():
            results.append(dict(**truth_metrics(name,"RET_polar_image",m,r),source_truth=int(
                (truth.sum(tuple(range(1,truth.ndim)))>0).sum())))
    write(root/f"ret{suffix}.csv",results)
    write(root/f"ret_qualification{suffix}.csv",qualification)


def additional_estimator_cases():
    """New polar-image sequences at the D28 control grid and native elapsed time."""
    from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec

    elapsed=np.arange(10)*1800.
    utc=np.asarray(elapsed*1e9,np.int64)
    a=np.ones(len(utc),bool)
    pa,r=ret.PA,ret.R
    for name in ("new_broad_trailing","new_distinct_pa"):
        truths=[]
        centers=(108.,215.) if name=="new_distinct_pa" else (108.,)
        for i,center in enumerate(centers):
            dr=kms_to_px_per_sec(320.+80*i,ret.RSUN)*elapsed
            az=np.exp(-.5*((((pa-center+180)%360)-180)/16)**2)
            front=np.exp(-.5*((r[None]-(34+dr[:,None]))/1.8)**2)
            if name=="new_broad_trailing":
                front+=np.where(np.arange(len(utc))%2,3.,.75)[:,None]*np.exp(
                    -.5*((r[None]-(23+dr[:,None]))/5)**2)
            truths.append(front[:,None,:]*az[None,:,None])
        truth=np.asarray(truths)
        image=truth.sum(0)
        valid=np.ones(image.shape,bool)
        evidence=[]; velocity=[]; coverage=[]
        for i in range(len(utc)):
            win,_=ret.get_trailing_window_indices(elapsed,i,6.)
            volumes=ret.compute_d1f_volumes_at_t(image.transpose(0,2,1),valid.transpose(0,2,1),
                r,elapsed,i,win,ret.SPEED,ret.RSUN,3.)
            item=ret.project(volumes,valid[i],ret.SPEED)
            evidence.append(np.nan_to_num(item["evidence"]))
            velocity.append(item["velocity"])
            coverage.append(item["valid"])
        yield name,utc,a,np.asarray(coverage),np.asarray(evidence),truth,np.asarray(velocity)


def native_check(root):
    """Check the compiled full grid against a Python exhaustive run on a compact grid."""
    _,_,rad,pa=np.indices((3,1,17,12))
    rad=rad[0,0,:,0].astype(float)
    pa=pa[0,0,0].astype(float)*30
    mask=np.ones((len(pa),len(rad)),bool)
    history=[]
    for i in range(3):
        p=np.array([[0.,14.,1.]])
        q=(np.exp(-.5*((((pa+180)%360)-180)/14)**2)[:,None]*
           np.exp(-.5*((rad-4-i*2)/1.2)**2))[None]
        history.append(Frame(i,int(i*1800e9),p,q,mask))
    kw=dict(width=1,score="S0",save=True)
    a,v,s=discovery(history,pa,rad,np.array([20.,50.,100.]),16.,**kw)
    b,w,t=discovery(history,pa,rad,np.array([20.,50.,100.]),16.,implementation=scan.py_func,**kw)
    assert a==b
    np.testing.assert_array_equal(v,w)
    np.testing.assert_array_equal(s,t)
    write(root/"native_parity.csv",[dict(angles=len(pa),radial=len(rad),speeds=3,exact=True)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id/"synthetic"
    root.mkdir(parents=True)
    ideal(root)
    estimated(root)
    estimated(root,additional_estimator_cases,"_new")
    native_check(root)


if __name__=="__main__":
    main()
