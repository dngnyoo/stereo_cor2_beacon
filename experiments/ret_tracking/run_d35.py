"""Run complete native overlap fits and selected immutable C2 downstream replays."""
import argparse
from dataclasses import replace
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d33_inputs import load,d29,records,FOCUS as CF
from experiments.ret_tracking.run_d31 import frame_at,patch,pending_patch,write
from experiments.ret_tracking.run_d34 import Replay
from experiments.ret_tracking.d35_audit import OUT,D34,area
from experiments.ret_tracking.d35_fit import fit,overlap_terms,METHODS,LAMBDAS,profiles

REPRESENTATIVES=("O0","O1-0.003","O1-0.01","O2-0.01","O3-0.01")
FOCUS={"20101212":tuple(range(30,51)),"20240503":(103,112,120,124),"20240510":(113,120,130,134)}


def model(row,pair,i,mode):
    return dict(parameters=row["p"],background=row["b"],mass=row["mass"],keep=[True]*row["k"],
                r=row["r"],j=row["j"],accepted=row["k"],requested=row["k"],frame=i,pair=pair,method=mode)


def pairs(x,keep,f,pa,y):
    p=x["p"][keep]
    good=np.isfinite(y)
    G=profiles(p,pa[good])
    grid=np.arange(360.)
    boundary=[abs((grid-z[0]+180)%360-180)<=z[1] for z in p]
    terms={k:overlap_terms(G,y[good],k,False)[0] for k in METHODS}
    out=[]; k=0
    for a in range(len(p)):
        for b in range(a+1,len(p)):
            shared=float(np.minimum(f.q[a],f.q[b]).sum())
            den=float(f.q[a].sum()+f.q[b].sum()-shared)
            out.append(dict(a=a,b=b,**{kind:terms[kind][k] for kind in METHODS},
                angular_intersection=int((boundary[a]&boundary[b]).sum()),
                angular_containment=float((boundary[a]&boundary[b]).sum()/min(boundary[a].sum(),boundary[b].sum())),
                spatial_q_iou=shared/den if den else 0.))
            k+=1
    return out


def fitting(root,day):
    start=perf_counter()
    d,_,_,original,src=load(day,"B2-100")
    loc=root/day/"fitting"
    loc.mkdir(parents=True)
    configs=[(method,x) for method in METHODS for x in LAMBDAS]
    selected=[]; table=[]; overlap=[]; full=[]
    with gzip.open(loc/"search.jsonl.gz","wt") as log:
        for i,pair0 in enumerate(d.pairs):
            pair=int(pair0)
            focus=pair in FOCUS[day]
            y=d.projection[i]
            planned=[("O0",0.)]+configs
            for method,x in planned:
                t=perf_counter()
                mode="O0" if not x else f"{method}-{x:g}"
                path=None
                if not x:
                    row=original[i]
                    if focus and np.isfinite(y).any():
                        a,path,seq,reason=fit(y,d.pa,"O0",0.)
                        assert a["p"]==row["parameters"] and a["b"]==row["background"] and a["r"]==row["r"]
                elif not np.isfinite(y).any():
                    row=original[i]
                else:
                    a,path,seq,reason=fit(y,d.pa,method,x,full=focus)
                    row=model(a,pair,i,mode)
                if path is not None:
                    pick=min((a for a in path if a["active"]==a["k"] and all(m>=100 for m in a["mass"])),key=lambda a:a["j"])
                    log.write(d29.base.fmt(dict(frame=i,pair=pair,mode=mode,rows=path,a2=seq,reason=reason))+"\n")
                    if focus:
                        full.append(dict(frame=i,pair=pair,mode=mode,a2=row["accepted"],best_full=pick["k"],
                                         gap=row["j"]-pick["j"],stop=reason,trials=len(seq)))
                z,k,_,f=frame_at(d,i,row)
                pr=pairs(z,k,f,d.pa,y)
                for h in pr:
                    overlap.append(dict(i=i,pair=pair,mode=mode,**h))
                target=area(d.pa)
                table.append(dict(frame=i,pair=pair,mode=mode,lambda_=x,target=bool(d.target[i]),valid=bool(d.valid[i].any()),
                                  k=row["accepted"],r=row["r"],j=row["j"],background=row["background"],
                                  owned=float(z["m"][k].sum()),positive=float(d.evidence[i].sum()),
                                  target_q=float(f.q[:,target].sum()),target_slots=sum(20<=p[0]<=80 for p in f.params),
                                  containment_max=max([h["O3"] for h in pr],default=0.),
                                  seconds=perf_counter()-t))
                selected.append(dict(mode=mode,frame=i,pair=pair,model=row))
            if i%20==0:
                print(day,pair,flush=True)
    with gzip.open(loc/"models.jsonl.gz","wt") as f:
        for r in selected:
            f.write(d29.base.fmt(r)+"\n")
    write(loc/"fit_summary.csv",table)
    write(loc/"overlap.csv",overlap)
    write(loc/"full_k_audit.csv",full)
    (loc/"inputs.json").write_text(json.dumps({str(f):d29.raw.sha(f) for f in src},indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))


def tracking(root,day):
    d,rad,rsun,_,_=load(day,"B2-100")
    loc=root/day/"tracking"
    loc.mkdir()
    rows=records(root/day/"fitting/models.jsonl.gz")
    modes=REPRESENTATIVES
    n=len(d.times)
    science=np.zeros((len(modes),*d.states.shape),np.int32)
    pending=np.zeros_like(science); delayed=np.zeros_like(science)
    original=records(D34/day/"B2-100/decisions.jsonl.gz")
    with np.load(D34/day/"B2-100/ownership.npz") as f:
        j=list(f["methods"]).index("C2")
        archived={k:f[k][j] for k in ("online","pending","delayed")}
    metrics=[]; audit=[]
    start=perf_counter()
    with gzip.open(loc/"decisions.jsonl.gz","wt") as out:
        for k,m in enumerate(modes):
            models=[r["model"] for r in rows if r["mode"]==m]
            tr=Replay(d.pa,rad,d29.prior.V,rsun,("C2",),1.)
            split=36 if day=="20101212" else 118
            expected=[]
            for i,row in enumerate(models):
                a,keep,_,f=frame_at(d,i,row)
                ok=bool(d.accepted[i] and d.valid[i].any())
                ans=next(tr.step(f,ok,int(d.pairs[i]) in CF[day]))[1]
                ids=np.asarray(ans["ids"],np.int32)
                s,_,res=patch(d,i,a,keep,ids)
                p=pending_patch(d,i,a,keep,ans["objects"],s)
                science[k,i],pending[k,i]=s,p
                assert not np.any((s>0)&(p>0))
                if m=="O0":
                    assert d29.base.fmt(ans)==d29.base.fmt(original[i]["modes"]["C2"])
                    np.testing.assert_array_equal(s,archived["online"][i])
                    np.testing.assert_array_equal(p,archived["pending"][i])
                rec=d29.base.fmt(ans)
                expected.append(rec)
                out.write(d29.base.fmt(dict(mode=m,frame=i,pair=int(d.pairs[i]),**ans))+"\n")
                metrics.append(dict(mode=m,frame=i,pair=int(d.pairs[i]),target=bool(d.target[i]),valid=ok,
                    assigned=int((ids>0).sum()),scientific=int((s>0).sum()),pending=int((p>0).sum()),
                    births=sum(o["state"]=="confirm" for o in ans["objects"]),residual_mass=res))
                if i==split:
                    check=pickle.dumps(tr)
                    (loc/f"{m}_checkpoint.pkl").write_bytes(check)
            for i,row in enumerate(models):
                a,keep,_,f=frame_at(d,i,row)
                ids=np.array([tr.engines["C2"].delayed.get((i,j),0) for j in range(len(f.params))],np.int32)
                delayed[k,i]=patch(d,i,a,keep,ids)[0]
                metrics[k*n+i]["delayed"]=int((delayed[k,i]>0).sum())
                if m=="O0":
                    np.testing.assert_array_equal(delayed[k,i],archived["delayed"][i])
            for case in ("prefix","future_mutation","resume"):
                if case=="resume":
                    check_tr=pickle.loads(check)
                    view=d
                    a0,b0=split+1,n
                else:
                    check_tr=Replay(d.pa,rad,d29.prior.V,rsun,("C2",),1.)
                    a0,b0=0,split+1
                    view=d.slice(b0)
                    if case=="future_mutation":
                        times,e,ys=d.times.copy(),d.evidence.copy(),d.projection.copy()
                        times[b0:]+=3600*10**9
                        e[b0:]*=3
                        ys[b0:]*=3
                        view=replace(d,times=times,evidence=e,projection=ys)
                for i in range(a0,b0):
                    a,keep,_,f=frame_at(view,i,models[i])
                    ok=bool(view.accepted[i] and view.valid[i].any())
                    ans=next(check_tr.step(f,ok,int(view.pairs[i]) in CF[day]))[1]
                    assert d29.base.fmt(ans)==expected[i]
                    s=patch(view,i,a,keep,np.array(ans["ids"],np.int32))[0]
                    np.testing.assert_array_equal(s,science[k,i])
                if case=="resume":
                    assert check_tr.engines["C2"].delayed==tr.engines["C2"].delayed
                audit.append(dict(mode=m,test=case,frames=b0-a0,exact=True))
            print(day,m,"tracked",flush=True)
    np.savez_compressed(loc/"ownership.npz",methods=modes,online=science,pending=pending,delayed=delayed,
                        pair=d.pairs,utc=d.times,target=d.target)
    write(loc/"frames.csv",metrics)
    write(loc/"causality.csv",audit)
    write(loc/"o0_parity.csv",[dict(model_q="archived exact reconstruction",decisions=True,online=True,pending=True,delayed=True)])
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","track"))
    p.add_argument("--run-id",default="v01")
    p.add_argument("--date",choices=d29.DAYS,required=True)
    a=p.parse_args()
    (fitting if a.stage=="fit" else tracking)(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
