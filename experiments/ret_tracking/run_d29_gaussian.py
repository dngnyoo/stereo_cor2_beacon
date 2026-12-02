"""Frozen-RET F0–F3 model-grid replay using identical D27/D28 V0 association."""
import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d28_velocity as prior
from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d27_volume import Frame,connections,decision,HOUR
from experiments.ret_tracking.d29_gaussian import GRID,METHODS,audit,candidates,choose

base=prior.base
raw=prior.raw
DAYS=prior.DAYS
D28=prior.OUT/"v01"
D26=prior.old.D26
OUT=prior.OUT.parent/"ret_d29_mass_constrained_gaussian"


def focus(day,d):
    stamp=pd.Timestamp("2024-05-03T08:23:00Z").value
    if day=="20240503":
        center=int(np.argmin(abs(d.times-stamp)))
        good=np.flatnonzero(d.accepted&np.isfinite(d.projection).any(1))
        b=good[good<center][-6:]
        a=good[good>center][:6]
        return center,set(d.pairs[np.r_[b,center,a]].tolist())
    center=(113 if day=="20240510" else 36)
    return int(np.flatnonzero(d.pairs==center)[0]), (
        set(range(108,119)) if day=="20240510" else set(range(33,50)))


def model(p,b,obs,pa):
    p=np.asarray(p,float).reshape(-1,3)
    w,bg,un,m,bgm,unm=audit(p,b,obs,pa)
    g=profiles(p,pa)
    return dict(p=p,b=b,w=w,bg=bg,un=un,m=m,bgm=bgm,unm=unm,g=g)


def selected_models(obs,pa,stock,trace=False):
    p=np.asarray(stock.get("parameters",[]),float).reshape(-1,3)
    p=p[p[:,2]>0]
    q=model(p,0.,obs,pa)
    g0={**q,"r":stock.get("r",np.nan),"j":stock.get("j",np.nan),"trial_k":len(p),"active":len(p)}
    cache={"archived":g0}
    selection={"F0":("archived",q["m"]>=.1,[],"archived_postfit")}
    curves={}
    for f in range(1,4):
        if f>1:
            curves[f]=list(candidates(obs,pa,f==3,trace))
        for c in GRID:
            m=f"F{f}-{c:g}"
            if f==1:
                selection[m]=("archived",q["m"]>=c,[],"archived_postfit")
                continue
            best,seq,why=choose(curves[f],c)
            key=f"F{f}K{best['k']}"
            ft=perf_counter()
            if key not in cache:
                cache[key]={**model(best["p"],best["b"],obs,pa),"r":best["r"],"j":best["j"],
                            "trial_k":best["k"],"active":best["active"]}
            selection[m]=(key,np.ones(best["k"],bool),seq,why)
    return cache,selection,curves


def patch(d,i,x,ids):
    w=x["w"]
    rest=x["bg"]+x["un"]
    return prior.old.patch_output(d,i,w,rest,ids)


def valid_variants(data,stock,i,cache,sel):
    pfs={}
    for key,x in cache.items():
        v=x["w"][:,:,None]*data.evidence[i]
        pfs[key]=Frame(i,int(data.times[i]),x["p"],v,data.valid[i])
    cur={}
    for m,(key,k,_,_) in sel.items():
        cur[m]=key,k,pfs[key]
    return cur


class State:
    def __init__(self):
        self.last=None
        self.prev={}
        self.next={m:1 for m in METHODS}

    def update(self,i,utc,cur,available,pa,radius,rsun):
        if not available or self.last is not None and utc-self.last>1.25*HOUR:
            self.prev={}
        self.last=utc
        ids={}
        decided=[]
        shared={}
        elapsed=perf_counter()
        next_previous={}
        for m,(key,keep,f) in cur.items():
            original=np.zeros(len(keep),np.int32)
            if available:
                history=[]
                es=[]
                if m in self.prev:
                    key0,previous=self.prev[m]
                    pair=(key0,key)
                    if pair not in shared:
                        shared[pair]=connections(previous,f,pa,radius,prior.V,rsun) if len(previous.params) and len(f.params) else []
                    idx={int(j):k for k,j in enumerate(np.flatnonzero(keep))}
                    es=[{**q,"new":idx[q["new"]],"snapshot_new":q["new"]} for q in shared[pair] if q["new"] in idx]
                    history=[previous]
                sub=Frame(i,utc,f.params[keep],f.q[keep],f.valid)
                accepted,self.next[m],rows=decision(es,"T2",.25,history,sub,self.next[m])
                original[keep]=accepted
                for x in rows:
                    x["component"]=int(np.flatnonzero(keep)[x["component"]])
                    if "link" in x:
                        x["link"]["new"]=x["component"]
                decided.extend(dict(x,mode=m) for x in rows)
                next_previous[m]=(key,Frame(i,utc,f.params,f.q,f.valid,{"T2":original}))
            ids[m]=original
        self.prev=next_previous
        return ids,decided,perf_counter()-elapsed


def dump_state(path,st):
    payload={}
    meta={}
    for j,(m,(key,f)) in enumerate(st.prev.items()):
        meta[m]=dict(j=j,key=key,idx=f.idx,utc=f.utc,ids=f.ids["T2"].tolist())
        for a in ("params","valid","q"):
            payload[f"{a}{j}"]=getattr(f,a)
    np.savez_compressed(path,**payload,meta=base.fmt(dict(last=st.last,next=st.next,prev=meta)))


def restore(path):
    s=State()
    with np.load(path) as f:
        meta=json.loads(f["meta"].item())
        s.last=meta["last"]
        s.next=meta["next"]
        for m,d in meta["prev"].items():
            j=d["j"]
            s.prev[m]=(d["key"],Frame(d["idx"],d["utc"],f[f"params{j}"],f[f"q{j}"],f[f"valid{j}"],
                                        {"T2":np.array(d["ids"],np.int32)}))
    return s


def object_audit(d,i,x):
    w=x["w"]
    data=d.evidence[i]
    maxq=(w*data.max(1)[None]).max(1)
    energy=(w*w)@(data*data).sum(1,dtype=float)
    w0=x["bg"]+x["un"]
    rr,cc,aid,*_=base.ref.d19.score(data,w,w0,d.cache[i],np.arange(1,len(w)+1))
    counted=np.bincount(aid,minlength=len(w)+1)[1:]
    return [dict(amplitude=p[2],center=p[0],width=p[1],integral=g.sum(),mass=m,max_owned=maxq[j],
                effective_support=m*m/max(energy[j],1e-300),snapshot_p04=int(counted[j]))
            for j,(p,g,m) in enumerate(zip(x["p"],x["g"],x["m"]))]


def process(d,stock,radius,rsun,day,loc=None,start=0,state=None,checkpoint=-1,saved=None):
    st=State() if state is None else state
    length=len(d.times)
    out=np.zeros((len(METHODS),length,*d.states.shape[1:]),np.int32) if loc else None
    identities=np.zeros((len(METHODS),length,8),np.int32) if loc else None
    digests=[]
    alternatives=[] if loc else None
    updates=[]
    center,focus_set=focus(day,d) if loc else (-1,set())
    timed_trace={int(d.pairs[center]),33,36,49,113} if loc else set()
    from contextlib import ExitStack
    with ExitStack() as stack:
        if loc:
            models_file=stack.enter_context(gzip.open(loc/"models.jsonl.gz","wt"))
            tracking=stack.enter_context(gzip.open(loc/"decisions.jsonl.gz","wt"))
            patches=stack.enter_context(gzip.open(loc/"patches.jsonl.gz","wt"))
            candidate_file=stack.enter_context(gzip.open(loc/"candidates.jsonl.gz","wt"))
        for i in range(start,length):
            start_frame=perf_counter()
            tick=perf_counter()
            y=raw.project(d.evidence[i:i+1],d.valid[i:i+1],2)[0][0]
            np.testing.assert_array_equal(y,d.projection[i])
            project_seconds=perf_counter()-tick
            pair=int(d.pairs[i])
            available=bool(d.accepted[i] and np.isfinite(y).any())
            tick=perf_counter()
            if saved is None:
                pre,sels,curves=selected_models(y,d.pa,stock[i],loc is not None and pair==int(d.pairs[center])) if available else (
                    {"archived":{**model([],0.,y,d.pa),"r":0.,"j":0.,"trial_k":0,"active":0}},
                    {m:("archived",np.array([],bool),[],"unavailable") for m in METHODS},{})
            else:
                pre,sels=saved[i]
                curves={}
            fit_seconds=perf_counter()-tick
            cur=valid_variants(d,stock,i,pre,sels)
            ids,decisions,association_seconds=st.update(i,int(d.times[i]),cur,available,d.pa,radius,rsun)
            if loc:
                alternatives.append((pre,sels))
            metadata={}
            mask_rows={}
            tick=perf_counter()
            for idx,m in enumerate(METHODS):
                key,keep,trials,why=sels[m]
                x=pre[key]
                owner,ps,residual=patch(d,i,x,ids[m])
                mask_rows[m]=owner.tolist()
                # Preserve model and decisions in the digest, independent of timings.
                row=dict(method=m,frame=i,pair=pair,requested=x["trial_k"],accepted=int(keep.sum()),
                         active=x["active"],r=x["r"],j=x["j"],background=x["b"],bg_mass=x["bgm"],unexplained=x["unm"],
                         mass=x["m"].tolist(),parameters=x["p"].tolist(),ids=ids[m].tolist(),keep=keep.tolist(),
                         trials=trials,stop=why,assigned=int((owner>0).sum()),residual=residual)
                metadata[m]=row
                if loc:
                    out[idx,i]=owner
                    identities[idx,i,:len(ids[m])]=ids[m]
                    models_file.write(base.fmt(row)+"\n")
                    if m in ("F0","F1-0.1","F1-100","F2-100","F3-100"):
                        for a in ps:
                            patches.write(base.fmt(dict(a,mode=m))+"\n")
            ownership_seconds=perf_counter()-tick
            if loc:
                for x in decisions:
                    tracking.write(base.fmt(x)+"\n")
                for f,rows in curves.items():
                    for v in rows:
                        x=model(v["p"],v["b"],y,d.pa)
                        candidate_file.write(base.fmt(dict(frame=i,pair=pair,family=f,**v,objects=object_audit(d,i,x)))+"\n")
                    if pair in focus_set:
                        for cut in GRID:
                            full,_,_=choose(rows,cut,True)
                            limit,_,_=choose(rows,cut,False)
                            candidate_file.write(base.fmt(dict(frame=i,pair=pair,family=f,full_diagnostic=True,cut=cut,
                                      full_k=full["k"],a2_k=limit["k"],full_j=full["j"],a2_j=limit["j"]))+"\n")
                stime=perf_counter()
                if i==checkpoint:
                    dump_state(loc/"checkpoint.npz",st)
                updates.append(dict(frame=i,pair=pair,available=available,target=bool(d.target[i]),
                    profile_seconds=project_seconds,fitting_seconds=fit_seconds,association_seconds=association_seconds,
                    ownership_seconds=ownership_seconds,serialize_seconds=perf_counter()-stime if i==checkpoint else 0.,
                    update_seconds=perf_counter()-start_frame))
                if i%30==0:
                    print(day,i,length,flush=True)
            digests.append(base.digest(dict(frame=i,utc=int(d.times[i]),models=metadata,
                                decisions=decisions,counters=st.next.copy(),owners=mask_rows)))
    if loc:
        np.savez_compressed(loc/"online.npz",pairs=d.pairs,utc=d.times,methods=METHODS,
                            ids=identities,digest=digests,owners=out)
        pd.DataFrame(updates).to_csv(loc/"runtime_frames.csv",index=False)
    return digests,alternatives


def run(root,day):
    tick=perf_counter()
    d,_,radius,rsun,velocity,a,b,input_time=prior.load(day)
    loc=root/day
    loc.mkdir(parents=True)
    with (D26/day/"G1/history.jsonl").open() as f:
        stock=list(map(json.loads,f))
    center,window=focus(day,d)
    k=min(15,len(d.times)-5)
    digests,sel=process(d,stock,radius,rsun,day,loc=loc,checkpoint=k)
    with np.load(loc/"online.npz") as out,np.load(D28/day/"online.npz") as old:
        np.testing.assert_array_equal(out["owners"][0],old["E1-V0"])
        np.testing.assert_array_equal(out["ids"][0],old["ids"][:,list(old["methods"]).index("E1-V0")])
        np.testing.assert_array_equal(out["owners"][1],old["E1-V0"])
        np.testing.assert_array_equal(out["ids"][1],out["ids"][0])
    prefix,_=process(d.slice(k+1),stock[:k+1],radius,rsun,day)
    assert prefix==digests[:k+1]
    resumed,_=process(d,stock,radius,rsun,day,start=k+1,state=restore(loc/"checkpoint.npz"),saved=sel)
    assert resumed==digests[k+1:]
    n=k+4
    x=d.slice(n)
    e=x.evidence.copy()
    e[k+1:]*=3
    times=x.times.copy()
    times[k+1:]+=2*HOUR
    y=raw.project(e,x.valid,2)[0]
    news=[dict(q,parameters=[[p[0],p[1],p[2]*(3 if i>k else 1)] for p in q.get("parameters",[])])
          for i,q in enumerate(stock[:n])]
    z=replace(x,evidence=e,times=times,projection=y)
    future,_=process(z,news,radius,rsun,day)
    assert future[:k+1]==digests[:k+1] and future[k+1:]!=digests[k+1:n]
    pd.DataFrame(dict(test=["independent_prefix_refit","checkpoint_resume_frozen_current_candidates","future_refit_after_mutation"],
                      examined=[k+1,len(resumed),k+1],cutoff_pair=d.pairs[k],exact=True)).to_csv(loc/"causality.csv",index=False)
    (loc/"focus.json").write_text(json.dumps(dict(center_pair=int(d.pairs[center]),
        center_utc=str(pd.to_datetime(d.times[center],utc=True)),window_pairs=sorted(window)),indent=2)+"\n")
    files=(a,b,D26/day/"G1"/"history.jsonl",D28/day/"online.npz",
           D28/day/"patches.jsonl.gz",D28/"artifacts.sha256")
    (loc/"inputs.json").write_text(json.dumps({str(path):raw.sha(path) for path in files},indent=2)+"\n")
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tick,input_seconds=input_time,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,e0_parity=True),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=DAYS)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
