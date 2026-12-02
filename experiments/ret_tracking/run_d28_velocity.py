"""D28 immutable chronological replay and verification."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d27_volume as old
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d26_angular import profiles,allocation
from experiments.ret_tracking.d28_tracker import Tracker,Observation,MODES,observe

OUT=old.OUT.parent/"ret_d28_velocity_guided_tracking"
D27=old.OUT/"v01"
DAYS=old.DAYS
base=old.base
raw=old.raw
V=old.V


def load(day):
    tick=perf_counter()
    d,p,radius,rsun=old.inputs(day)
    source=base.d24.D23/day/"S0-P"/"evidence.npz"
    legacy=base.D22/day/"E0"/"evidence.npz"
    with np.load(source) as a,np.load(legacy) as b:
        for k in ("publication_valid","pair","utc_ns","evidence","velocity","n_eff","n_valid"):
            np.testing.assert_array_equal(a[k],b[k])
        v=np.where(d.valid&(d.evidence>0),a["velocity"],np.nan)
        np.testing.assert_array_equal(a["pair"],d.pairs)
        np.testing.assert_array_equal(a["utc_ns"],d.times)
        good=np.isfinite(v)
        assert np.isin(v[good],V).all()
        np.testing.assert_array_equal(good,d.valid&(d.evidence>0))
    return d,p,radius,rsun,v,source,legacy,perf_counter()-tick


def save_state(path,tr):
    payload={}
    rows=[]
    for i,o in enumerate(tr.history):
        f=o.frame
        rows.append(dict(idx=f.idx,utc=f.utc,ids={m:x.tolist() for m,x in f.ids.items()}))
        data=dict(params=f.params,q=f.q,valid=f.valid,velocity=o.velocity,quant=o.quant,
                  coverage=o.coverage,mass=o.mass,selected=o.selected)
        payload.update({f"{k}_{i}":v for k,v in data.items()})
    np.savez_compressed(path,**payload,meta=base.fmt(dict(counters=tr.counters,last=tr.last,mass_cut=tr.mass_cut,
                                                         association_cut=tr.association_cut,rows=rows)))


def restore(path):
    with np.load(path) as f:
        m=json.loads(f["meta"].item())
        history=[]
        for i,j in enumerate(m["rows"]):
            node=Frame(j["idx"],j["utc"],f[f"params_{i}"],f[f"q_{i}"],f[f"valid_{i}"],
                       {k:np.asarray(x,np.int32) for k,x in j["ids"].items()})
            history.append(Observation(node,*(f[f"{key}_{i}"] for key in ("velocity","quant","coverage","mass","selected"))))
    return Tracker(m["mass_cut"],m["association_cut"],history,m["counters"],m["last"])


def audited_masses(d,params,cut,day):
    original=[]
    with np.load(old.D26/day/"G1"/"online.npz") as f:
        for x in f["owners"]:
            k,n=np.unique(x[x>0],return_counts=True)
            original.append(dict(zip(k,n)))
    old_slots=[]
    with (old.D26/day/"G1"/"history.jsonl").open() as f:
        for t in map(json.loads,f):
            old_slots.append([i+1 for i,p in enumerate(t.get("parameters",[])) if p[2]>0])
    rows=[]
    for i,p in enumerate(params):
        w,_=allocation(p,None,d.pa,d.projection[i:i+1])
        q=w[:,0,:,None]*d.evidence[i]
        g=profiles(p,d.pa)
        for j,x in enumerate(q):
            m=x.sum(dtype=float)
            rows.append(dict(frame=i,pair=int(d.pairs[i]),utc_ns=int(d.times[i]),target=d.target[i],component=j,
                amplitude=p[j,2],pa=p[j,0],width=p[j,1],fitted_integral=g[j].sum(),mass=m,
                max_owned=x.max(),effective_support=m*m/max((x*x).sum(),1e-300),
                snapshot_P04=original[i].get(old_slots[i][j],0),accepted=m>=cut))
    return pd.DataFrame(rows)


def play(d,params,rad,rsun,v,cut,*,start=0,tr=None,loc=None,checkpoint=-1):
    tr=Tracker(cut) if tr is None else tr
    checks=[]
    owners={m:np.zeros(d.states.shape,np.int32) for m in MODES} if loc else {}
    save_ids=np.zeros((len(d.times),len(MODES),8),np.int32) if loc else None
    rows=[]
    with gzip.open(loc/"scores.jsonl.gz","wt") if loc else gzip_null() as score_file, \
         gzip.open(loc/"decisions.jsonl.gz","wt") if loc else gzip_null() as dec_file, \
         gzip.open(loc/"patches.jsonl.gz","wt") if loc else gzip_null() as patch_file:
        for i in range(start,len(d.times)):
            tick=perf_counter()
            o,w,r,_=observe(i,d.times[i],params[i],d.pa,d.evidence[i],d.valid[i],d.projection[i],v[i],cut)
            qual=perf_counter()-tick
            es,logs,ends,times=tr.update(o,bool(d.accepted[i] and np.isfinite(d.projection[i]).any()),d.pa,rad,V,rsun)
            toc=perf_counter()
            saved={}
            patches=[]
            metric=dict(frame=i,pair=int(d.pairs[i]),utc=int(d.times[i]),target=bool(d.target[i]),available=bool(d.accepted[i]),
                        components=len(params[i]),kept=int(o.selected.sum()),accepted_mass=float(o.mass[o.selected].sum()),
                        rejected_mass=float(o.mass[~o.selected].sum()),ends=ends)
            for j,m in enumerate(MODES):
                ids=o.frame.ids[m]
                own,ps,rm=old.patch_output(d,i,w,r,ids)
                saved[m]=own.tolist()
                if loc:
                    owners[m][i]=own
                    save_ids[i,j,:len(ids)]=ids
                    for x in ps:
                        patch_file.write(base.fmt(dict(mode=m,**x))+"\n")
                metric[m+"_assigned"]=int((own>0).sum())
                metric[m+"_residual"]=rm
                patches.extend(dict(mode=m,**x) for x in ps)
            timing=dict(qualification_quantiles_seconds=qual,ownership_seconds=perf_counter()-toc,**times)
            if loc:
                for x in es:
                    score_file.write(base.fmt(x)+"\n")
                for x in logs:
                    dec_file.write(base.fmt(x)+"\n")
                ts=perf_counter()
                if i==checkpoint:
                    save_state(loc/"checkpoint.npz",tr)
                timing["serialize_seconds"]=perf_counter()-ts if i==checkpoint else 0.
                rows.append(dict(metric,update_seconds=perf_counter()-tick,**timing))
                if i%35==0:
                    print(i,len(d.times),flush=True)
            checks.append(base.digest(dict(metric=metric,edges=es,logs=logs,counters=tr.counters.copy(),
                nodes=[(h.frame.idx,{m:z.tolist() for m,z in h.frame.ids.items()}) for h in tr.history],
                owners=saved,patches=patches)))
    if loc:
        pd.DataFrame(rows).to_csv(loc/"frames.csv",index=False)
        np.savez_compressed(loc/"online.npz",pairs=d.pairs,utc=d.times,ids=save_ids,
                            methods=MODES,digests=checks,**owners)
    return checks


class gzip_null:
    def __enter__(self):
        return None
    def __exit__(self,*args):
        return False


def run(root,day):
    tic=perf_counter()
    frozen=json.loads((root/"synthetic"/"frozen.json").read_text())
    cut=frozen["mass_cut"]
    loc=root/day
    loc.mkdir()
    d,p,rad,rsun,v,a,b,input_time=load(day)
    audited_masses(d,p,cut,day).to_csv(loc/"mass_audit.csv",index=False)
    good=np.flatnonzero(d.target&d.accepted)
    k=int(good[len(good)//3])
    all_=play(d,p,rad,rsun,v,cut,loc=loc,checkpoint=k)
    with np.load(loc/"online.npz") as f,np.load(D27/day/"online.npz") as oldf:
        np.testing.assert_array_equal(f["E0-V0"],oldf["T2"])
        np.testing.assert_array_equal(f["T3-original"],oldf["T3"])
    with np.load(D27/day/"volume_factorization.npz") as oldf,np.load(loc/"online.npz") as f:
        np.testing.assert_array_equal(f["ids"][:,MODES.index("E0-V0")],oldf["T2_ids"])
        np.testing.assert_array_equal(f["ids"][:,MODES.index("T3-original")],oldf["T3_ids"])
    prefix=play(d.slice(k+1),p[:k+1],rad,rsun,v[:k+1],cut)
    assert prefix==all_[:k+1]
    resumed=play(d,p,rad,rsun,v,cut,start=k+1,tr=restore(loc/"checkpoint.npz"))
    assert resumed==all_[k+1:]
    n=k+4
    u=d.slice(n)
    e=u.evidence.copy(); e[k+1:]*=3
    times=u.times.copy(); times[k+1:]+=2*3_600_000_000_000
    altered=replace(u,evidence=e,projection=raw.project(e,u.valid,2)[0],times=times)
    velocity=v[:n].copy(); velocity[k+1:]=np.where(np.isfinite(velocity[k+1:]),140.,np.nan)
    h=[x.copy() for x in p[:n]]
    for z in h[k+1:]:
        z[:,2]*=3
    changed=play(altered,h,rad,rsun,velocity,cut)
    assert changed[:k+1]==all_[:k+1] and changed[k+1:]!=all_[k+1:n]
    pd.DataFrame(dict(test=["independent_prefix","checkpoint_resume","future_evidence_velocity_and_UTC"],
                      cutoff=d.pairs[k],compared=[len(prefix),len(resumed),k+1],exact=True)).to_csv(loc/"causality.csv",index=False)
    files=(a,b,old.D26/day/"G1/history.jsonl",D27/day/"online.npz",D27/day/"volume_factorization.npz",root/"synthetic"/"frozen.json")
    (loc/"inputs.json").write_text(json.dumps({str(z):raw.sha(z) for z in files},indent=2)+"\n")
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-tic,velocity_loading_and_parity_seconds=input_time,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,archive_parity=True),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date",required=True,choices=DAYS)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
