"""Causal replay of D32 snapshots with persistent motion policies."""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass,field,replace
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np

from experiments.ret_tracking.d29_review import ref,reference_summary
from experiments.ret_tracking.d30_ridge import RESET,WINDOW
from experiments.ret_tracking.d31_global import GlobalTracker,discovery
from experiments.ret_tracking.run_d31 import frame_at,patch,pending_patch,write
from experiments.ret_tracking.d33_inputs import OUT,D32,INPUTS,FOCUS,load,d29,records
from experiments.ret_tracking.d33_model import Persistent,Model,frames_witness,support,matched_null,distance

PRIMARY=("P0","P1","P2","P3","P4-0.5","P4-1","P4-2","P5-0.5","P5-1","P5-2")
SECONDARY=("P0","P1","P4-1")


@dataclass
class Pipeline:
    pa: np.ndarray
    rad: np.ndarray
    speeds: np.ndarray
    rsun: float
    modes: tuple
    history: list = field(default_factory=list)
    previous: int | None = None

    def __post_init__(self):
        self.engine={}
        coord=self.pa,self.rad,self.speeds,self.rsun
        for m in self.modes:
            base,*q=m.split("-")
            self.engine[m]=GlobalTracker(*coord,score="S2",width=2) if m=="P0" else Persistent(
                *coord,base,k=float(q[0]) if q and q[0]!="null" else None,null_gate=m.endswith("-null"))

    def step(self,f,available,focus=False,save=False):
        t=perf_counter()
        if not available or self.previous is not None and f.utc-self.previous>RESET:
            self.history.clear()
        self.previous=f.utc
        self.history=[x for x in self.history if f.utc-x.utc<=WINDOW]
        if available:
            self.history.append(f)
            result=discovery(self.history,self.pa,self.rad,self.speeds,self.rsun,score="S2",width=2,save=save)
        else:
            result=([],None,None)
        discovery_s=perf_counter()-t
        t=perf_counter()
        w=frames_witness(f,self.pa) if available and any(m!="P0" for m in self.modes) else []
        prep_s=perf_counter()-t
        out={}
        for m,engine in self.engine.items():
            after=perf_counter()
            if m=="P0":
                ids,rows,raw,_,_,expired=engine.update(f,available,discovered=result)
                trials=[]; states=[]; timers={}
            else:
                ids,rows,raw,trials,states,expired,timers=engine.update(f,available,result,w,detail=focus)
            out[m]=dict(ids=ids.tolist(),objects=rows,hypotheses=raw,trials=trials,states=states,expired=expired)
            timers=dict(timers,mode_s=perf_counter()-after)
            yield m,out[m],timers,discovery_s,prep_s,result[1:]


def run(root,day,key):
    start=perf_counter()
    d,rad,rsun,models,source=load(day,key)
    loc=root/day/key
    loc.mkdir(parents=True)
    mode0=key+"-M4"
    prior=records(D32/day/f"{mode0}_decisions.jsonl.gz")
    with np.load(D32/day/"ownership.npz") as x:
        index=list(x["methods"]).index(mode0)
        original={k:x[k][index] for k in ("online","pending","delayed")}
    modes=PRIMARY if key=="B2-100" else SECONDARY
    tr=Pipeline(d.pa,rad,d29.prior.V,rsun,modes)
    n=len(prior)
    a=np.zeros((len(modes),*d.states.shape),np.int32)
    b=np.zeros_like(a)
    c=np.zeros_like(a)
    index={m:k for k,m in enumerate(modes)}
    region_source=None
    if key=="B2-100" and day=="20101212":
        rd=ref.d19.d18.Inputs(day)
        z,*_=ref.read(d29.base.D22,day)
        region_source=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"]
    metrics=[]; runtime=[]; regions=[]; stats=[]; expected=[]; finished=defaultdict(set)
    audit=[]
    maps=[]
    cut=(36 if day=="20101212" else 112)
    with gzip.open(loc/"decisions.jsonl.gz","wt") as g:
        for i,row in enumerate(models):
            tic=perf_counter()
            x,k,_,f=frame_at(d,i,row)
            rebuild=perf_counter()-tic
            available=bool(d.accepted[i] and d.valid[i].any())
            pair=int(d.pairs[i])
            focus=pair in FOCUS[day] and key=="B2-100"
            save=focus and pair in (36,38,112,113,120)
            record=dict(frame=i,pair=pair,utc=f.utc,available=available,modes={})
            for m,ans,tm,dis,prep,grid in tr.step(f,available,focus,save):
                j=index[m]
                ids=np.asarray(ans["ids"],np.int32)
                start_patch=perf_counter()
                own,patches,residual=patch(d,i,x,k,ids)
                owned_s=perf_counter()-start_patch
                tick=perf_counter()
                pend=pending_patch(d,i,x,k,ans["objects"],own)
                pending_s=perf_counter()-tick
                assert not np.any((own>0)&(pend>0))
                a[j,i],b[j,i]=own,pend
                if m=="P0":
                    for k0,v in prior[i].items():
                        if k0 in ("ids","objects","hypotheses","expired"):
                            assert d29.base.fmt(ans[k0])==d29.base.fmt(v)
                    np.testing.assert_array_equal(own,original["online"][i])
                    np.testing.assert_array_equal(pend,original["pending"][i])
                    if focus and day=="20101212":
                        for obj in ans["objects"]:
                            h=obj.get("fit")
                            if not h:
                                continue
                            members=[frames_witness(frame_at(d,ii,models[ii])[3],d.pa)[jj] for ii,jj in h["members"]]
                            mode=Model.from_ridge(h,f.utc)
                            audit.append(dict(pair=pair,component=obj["component"],track=obj["track"],decision=h["decision"],
                                per_object=support(mode,members,d.pa,rad,rsun),patch_status=dict(Counter(z["status"] for z in patches))))
                    if key=="B2-100":
                        maps.append(grid[0] if grid[0] is not None else np.zeros((4,len(d.pa),len(rad)),np.float32))
                    if save and grid[1] is not None:
                        np.savez_compressed(loc/f"Pair{pair:03d}_birth_grid.npz",maps=grid[0],volume=grid[1],pa=d.pa,radius=rad,speeds=d29.prior.V)
                finished[m].update(ans["expired"])
                record["modes"][m]=ans
                st=Counter(o["state"] for o in ans["objects"])
                reasons=Counter(r["reason"] for r in ans["trials"])
                metrics.append(dict(mode=m,frame=i,pair=pair,utc=f.utc,target=bool(d.target[i]),available=available,
                    candidates=len(ids),n_confirmed=np.count_nonzero(ids),birth=st["confirm"],continued=st["continue"],
                    ambiguous=st["ambiguous"],pending_objects=st["pending"],confirmed_p04=np.count_nonzero(own),
                    pending_p04=np.count_nonzero(pend),residual=residual,expired=len(ans["expired"]),
                    temporarily_unsupported=sum(s["state"]=="temporarily_unsupported" for s in ans["states"]),
                    updates=reasons["refined"],valid_fixed=reasons["fixed"],rejected=reasons["no_line_preserves_all_witnesses"],
                    conflicts=reasons["exclusive_conflict"],hypotheses=sum(r["n_grid"] for r in ans["trials"]),
                    birth_lines=sum(h.get("alternatives",0)+1 for h in ans["hypotheses"])))
                runtime.append(dict(mode=m,frame=i,input_s=rebuild,global_s=dis,prepare_s=prep,
                    scientific_s=owned_s,pending_s=pending_s,**tm))
                if region_source is not None and focus:
                    regions.append(dict(mode=m,pair=pair,**{u:d29.base.fmt(v) if isinstance(v,dict) else v
                        for u,v in reference_summary(own,region_source[i]).items()}))
            expected.append(d29.base.fmt(record["modes"]))
            g.write(d29.base.fmt(record)+"\n")
            if i==cut:
                checkpoint=pickle.dumps(tr,protocol=pickle.HIGHEST_PROTOCOL)
                (loc/"checkpoint.pkl").write_bytes(checkpoint)
    for i,row in enumerate(models):
        x,k,_,f=frame_at(d,i,row)
        for m in modes:
            j=index[m]
            state=tr.engine[m]
            ids=np.asarray([state.delayed.get((i,j0),0) for j0 in range(len(f.params))],np.int32)
            c[j,i]=patch(d,i,x,k,ids)[0]
            if m=="P0":
                np.testing.assert_array_equal(c[j,i],original["delayed"][i])
            metrics[i*len(modes)+j]["delayed_p04"]=int((c[j,i]>0).sum())
    for m,state in tr.engine.items():
        if m=="P0":
            continue
        folder=loc/"model_history"/m
        folder.mkdir(parents=True,exist_ok=True)
        for tid,t in {**state.done,**state.tracks}.items():
            h=[]
            for i,mod in t.versions:
                obs=next(z for z in t.history if z.frame==i)
                h.append(dict(frame=i,pair=int(d.pairs[i]),utc=int(d.times[i]),track=tid,
                    cpa=obs.cpa,sigma=obs.sigma,component=obs.slot,ridge_pa=mod.pa,
                    model_radius_reference_px=mod.radius,model_reference_utc=mod.utc,
                    velocity=mod.velocity,radius_at_current=mod.at(obs.utc,rsun),
                    drift_from_initial=float(distance(mod.pa,t.initial.pa)), ended=tid in finished[m]))
            write(folder/f"T{tid:03d}.csv",h)
            stats.append(dict(mode=m,track=tid,first_pair=int(d.pairs[t.history[0].frame]),birth_pair=h[0]["pair"],
                last_pair=int(d.pairs[t.history[-1].frame]),latency_min=(t.confirmation-t.history[0].utc)/6e10,
                duration_min=(t.history[-1].utc-t.history[0].utc)/6e10,observed_utc_count=len(t.history),ended=tid in finished[m],
                max_pa_drift=max(r["drift_from_initial"] for r in h),velocity_span=max(r["velocity"] for r in h)-min(r["velocity"] for r in h)))
    verify=[]
    if key=="B2-100":
        # Replay P0 and substantive P1/P2/P4/P5 states, including the full suffix.
        tested=("P0","P1","P2","P4-1","P5-1")
        for check in ("prefix","future","resume"):
            if check=="resume":
                state=pickle.loads(checkpoint)
                state.engine={m:state.engine[m] for m in tested}
                lo,hi=cut+1,n
                mutated=d
            else:
                state=Pipeline(d.pa,rad,d29.prior.V,rsun,tested)
                lo,hi=0,cut+1
                mutated=d.slice(hi)
                if check=="future":
                    times,e,p=d.times.copy(),d.evidence.copy(),d.projection.copy()
                    times[hi:]+=3600*10**9
                    e[hi:]*=3
                    p[hi:]*=3
                    mutated=replace(d,times=times,evidence=e,projection=p)
            for i in range(lo,hi):
                x,k,_,f=frame_at(mutated,i,models[i])
                av=bool(mutated.accepted[i] and mutated.valid[i].any())
                old=json.loads(expected[i])
                for m,row,*_ in state.step(f,av,int(d.pairs[i]) in FOCUS[day]):
                    assert d29.base.fmt(row)==d29.base.fmt(old[m])
                    ids=np.asarray(row["ids"],np.int32)
                    own=patch(mutated,i,x,k,ids)[0]
                    np.testing.assert_array_equal(own,a[index[m],i])
                    np.testing.assert_array_equal(pending_patch(mutated,i,x,k,row["objects"],own),b[index[m],i])
            if check=="resume":
                for m in tested:
                    assert state.engine[m].delayed==tr.engine[m].delayed
            verify.extend(dict(mode=m,check=check,frames=hi-lo,exact=True) for m in tested)
    np.savez_compressed(loc/"ownership.npz",methods=modes,online=a,pending=b,delayed=c,utc=d.times,pair=d.pairs,target=d.target)
    if maps:
        np.savez_compressed(loc/"birth_search_maps.npz",maps=maps,pa=d.pa,radius=rad)
    if audit:
        with gzip.open(root/"d32_baseline_audit"/"support_and_p04.jsonl.gz","wt") as f:
            for r in audit:
                f.write(d29.base.fmt(r)+"\n")
    write(loc/"frames.csv",metrics)
    write(loc/"runtime_frames.csv",runtime)
    write(loc/"tracks.csv",stats)
    write(loc/"reference_regions.csv",regions)
    write(loc/"causality.csv",verify)
    write(loc/"p0_parity.csv",[dict(frames=n,ids=True,decision_logs=True,online=True,pending=True,delayed=True)])
    source.extend((D32/day/"ownership.npz",D32/day/f"{mode0}_decisions.jsonl.gz"))
    (loc/"inputs.json").write_text(json.dumps({str(p):d29.raw.sha(p) for p in source},indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rsun_px=rsun)))
    print(day,key,"complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=d29.DAYS)
    p.add_argument("--input",default="B2-100",choices=INPUTS)
    p.add_argument("--run-id",default="v01")
    args=p.parse_args()
    run(OUT/args.run_id,args.date,args.input)


if __name__=="__main__":
    main()
