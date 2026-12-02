"""Run fixed D31 trackers on the three initial-observation publication policies."""
import argparse
from collections import defaultdict
import gzip
import json
import pickle
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_review import ref,reference_summary
from experiments.ret_tracking.d31_global import GlobalTracker
from experiments.ret_tracking.run_d31 import frame_at,patch,pending_patch,write,d29,records
from experiments.ret_tracking.d32_initial import OUT,D31,POLICIES,load,segments,fit_row

FOCUS=(32,33,34,35,36,52,53)


def tracker(m,pa,rad,rsun):
    return GlobalTracker(pa,rad,d29.prior.V,rsun,score="S0" if m=="M3" else "S2",width=1 if m=="M3" else 2)


def archive_map(rd,data):
    if int(pd.Timestamp(data.times[-1]).year)!=2010:
        return {}
    from pathlib import Path
    frozen=Path("validation/frozen/20101212/experiments/01_d7_baseline_segmentation/results/00_manifest/01_rd_manifest.csv")
    f=pd.read_csv(frozen)
    stamp=pd.to_datetime(f.end_time,utc=True)
    table=dict(zip(stamp.dt.as_unit("ns").astype("int64"),f.pair_index))
    assert len(f)==60 and len(rd.manifest)==63
    k=int(np.flatnonzero(data.pairs==33)[0])
    assert table[int(data.times[k])]==30
    return table


def run(root,day):
    t0=perf_counter()
    data,arch,fits,modified,flag,seg,history,rad,rsun,fit_time,inputs,phase=load(day)
    rd=ref.d19.d18.Inputs(day)
    ts=data["B0"].times
    n=len(ts)
    rdtime=pd.to_datetime(rd.manifest.end_time,utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    np.testing.assert_array_equal(ts,rdtime)
    links=archive_map(rd,data["B0"])
    reference=None
    if day=="20101212":
        z,*_=ref.read(d29.base.D22,day)
        reference=ref.d19.d18.archived(day,rd,z)[0]["E1 B2 pre-gate"]
    loc=root/day
    loc.mkdir(parents=True)
    read_time=perf_counter()-t0
    modes=[]; online=[]; pending=[]; delayed=[]
    frame_rows=[]; events=[]; region_rows=[]; causal=[]; patches=[]
    d31={}
    visibility=[]
    for cut,g in ((100,"G1"),(200,"G2")):
        with np.load(D31/day/g/"ownership.npz") as a:
            d31[cut]={m:(a["online_confirmed_ownership"][k],a["delayed_event_history_ownership"][k],
                         a["pending_diagnostic_ownership"][k])
                      for k,m in enumerate(a["methods"]) if m in ("M3","M4")}
        if cut==100:
            counts=pd.read_csv(D31/day/g/"frames.csv")
            for k,m in enumerate(("M3","M4")):
                a,b,c=d31[cut][m]
                for i in range(n):
                    pair=int(data["B0"].pairs[i])
                    if day=="20101212" and pair in FOCUS or flag[i]:
                        raw=int((rd.states[i]==1).sum())
                        o,p=(int(np.count_nonzero(v[i])) for v in (a,c))
                        num=int(counts[(counts.frame==i)&(counts.method==m)].candidates.iloc[0])
                        visibility.append(dict(pair=pair,method=m,detected=raw,confirmed=o,pending=p,
                                               unassigned=raw-o-p,accepted_gaussians=num))
        for name,x in data.items():
            fit=fits[name,cut]
            for m in ("M3","M4"):
                mode=f"{name}-{cut}-{m}"
                modes.append(mode)
                tr=tracker(m,x.pa,rad,rsun)
                shape=x.states.shape
                science=np.zeros(shape,np.int32)
                diagnostic=np.zeros_like(science)
                retrospective=np.zeros_like(science)
                keep_history=[]
                seen=defaultdict(list)
                stop_at=34 if day=="20101212" else 119
                end=stop_at+1
                with gzip.open(loc/f"{mode}_decisions.jsonl.gz","wt") as log:
                    for i,row in enumerate(fit):
                        a,k,_,f=frame_at(x,i,row)
                        available=bool(x.accepted[i] and x.valid[i].any())
                        tick=perf_counter()
                        ids,objects,hyps,_,_,expired=tr.update(f,available)
                        assoc=perf_counter()-tick
                        tick=perf_counter()
                        own,ps,res=patch(x,i,a,k,ids)
                        pend=pending_patch(x,i,a,k,objects,own)
                        allocation=perf_counter()-tick
                        assert not np.any((own>0)&(pend>0))
                        science[i]=own
                        diagnostic[i]=pend
                        normalized=dict(ids=ids.tolist(),objects=objects,hypotheses=hyps,expired=expired)
                        serial=d29.base.fmt(normalized)
                        keep_history.append(serial)
                        log.write(d29.base.fmt(dict(frame=i,pair=int(x.pairs[i]),utc=f.utc,available=available,**normalized))+"\n")
                        pair=int(x.pairs[i])
                        for obj in objects:
                            if obj["track"]:
                                seen[obj["track"]].append((i,obj))
                        if name=="B0":
                            np.testing.assert_array_equal(own,d31[cut][m][0][i])
                            np.testing.assert_array_equal(pend,d31[cut][m][2][i])
                        if flag[i]:
                            assert not ids.any()
                        if i==stop_at:
                            checkpoint=pickle.dumps(tr)
                            (loc/f"{mode}_checkpoint.pkl").write_bytes(checkpoint)
                        if cut==100 and m=="M4" and (flag[i] or day=="20101212" and pair in FOCUS):
                            patches.extend(dict(policy=name,**q) for q in ps)
                        frame_rows.append(dict(mode=mode,policy=name,cut=cut,tracker=m,frame=i,pair=pair,utc=f.utc,
                            target=bool(x.target[i]),available=available,segment=int(seg[i]),segment_first=bool(flag[i]),
                            evidence_mass=float(x.evidence[i].sum(dtype=np.float64)),gaussians=len(ids),
                            confirmed_objects=int((ids>0).sum()),birth=sum(z["state"]=="confirm" for z in objects),
                            pending_objects=sum(z["state"]=="pending" for z in objects),
                            ambiguous_objects=sum(z["state"]=="ambiguous" for z in objects),
                            mass_total=float(np.asarray(a["m"])[k].sum()),background=a["b"],
                            pending_p04=int((pend>0).sum()),assigned=int((own>0).sum()),
                            detected=int((x.states[i]==1).sum()),residual=res,association_s=assoc,allocation_s=allocation))
                offset=len(frame_rows)-n
                for i,row in enumerate(fit):
                    a,k,_,f=frame_at(x,i,row)
                    ids=np.asarray([tr.delayed.get((i,j),0) for j in range(len(f.params))],np.int32)
                    retrospective[i]=patch(x,i,a,k,ids)[0]
                    if name=="B0":
                        np.testing.assert_array_equal(retrospective[i],d31[cut][m][1][i])
                    row=frame_rows[offset+i]
                    row["delayed_p04"]=int((retrospective[i]>0).sum())
                    if reference is not None and row["pair"] in FOCUS:
                        region_rows.append(dict(mode=mode,pair=row["pair"],
                            **{q:d29.base.fmt(s) if isinstance(s,dict) else s for q,s in reference_summary(science[i],reference[i]).items()}))
                for tid,v in seen.items():
                    i,first=v[0]
                    fit0=first.get("fit") or {}
                    witnesses=[w["frame"] for w in fit0.get("support",[])]
                    earliest=min([i,*witnesses])
                    events.append(dict(mode=mode,id=tid,confirmation_pair=int(x.pairs[i]),confirmation_utc=int(ts[i]),
                                       first_pair=int(x.pairs[earliest]),first_utc=int(ts[earliest]),
                                       latency_s=(ts[i]-ts[earliest])/1e9,last_pair=int(x.pairs[v[-1][0]]),
                                       velocity=fit0.get("velocity"),initial_witness=any(j in modified[name] for j in witnesses),
                                       witnesses=";".join(str(x.pairs[j]) for j in witnesses)))
                for tag in ("prefix","future_mutation","resume"):
                    if cut!=100:
                        continue
                    if tag=="resume":
                        state=pickle.loads(checkpoint)
                        visible=x
                        a0,b0=end,n
                    else:
                        state=tracker(m,x.pa,rad,rsun)
                        visible=x.slice(end)
                        a0,b0=0,end
                        if tag=="future_mutation":
                            from dataclasses import replace
                            times,evidence,projection=x.times.copy(),x.evidence.copy(),x.projection.copy()
                            times[end:]+=3600*10**9
                            evidence[end:]*=7
                            projection[end:]*=7
                            visible=replace(x,times=times,evidence=evidence,projection=projection)
                        np.testing.assert_array_equal(segments(visible.times,visible.accepted&visible.valid.any((1,2)))[0][:end],flag[:end])
                    for i in range(a0,b0):
                        q,k,_,f=frame_at(visible,i,fit[i])
                        ids,objects,hyps,_,_,expired=state.update(f,bool(visible.accepted[i] and visible.valid[i].any()))
                        assert d29.base.fmt(dict(ids=ids.tolist(),objects=objects,hypotheses=hyps,expired=expired))==keep_history[i]
                        np.testing.assert_array_equal(patch(visible,i,q,k,ids)[0],science[i])
                    if tag=="resume":
                        assert state.delayed==tr.delayed
                    causal.append(dict(mode=mode,test=tag,frames=b0-a0,exact=True))
                online.append(science)
                pending.append(diagnostic)
                delayed.append(retrospective)
                print(day,mode,flush=True)
    np.savez_compressed(loc/"ownership.npz",methods=modes,online=online,pending=pending,delayed=delayed,
                        utc=ts,pair=data["B0"].pairs,target=data["B0"].target)
    with gzip.open(loc/"fits.jsonl.gz","wt") as f:
        for (b,cut),rows in fits.items():
            for i,model in enumerate(rows):
                f.write(d29.base.fmt(dict(policy=b,cut=cut,frame=i,model=model))+"\n")
    table=[]
    for i,utc in enumerate(ts):
        pair=int(data["B0"].pairs[i])
        line=rd.manifest.iloc[i]
        table.append(dict(frame=i,pair=pair,utc=int(utc),frozen_pair=links.get(utc),
            start_utc=line.start_time,end_utc=line.end_time,start_FITS=line.start_file,end_FITS=line.end_file,
            rd_interval_min=line.delta_t_min,rd_gap_min=float((utc-ts[i-1])/6e10) if i else None,
            segment=int(seg[i]),first=bool(flag[i]),history=int(history[i]),
            target=bool(data["B0"].target[i]),published=bool(data["B0"].valid[i].any()),
            initial_velocity_temporally_unidentifiable=bool(flag[i])))
    audit=[]
    for i in range(n):
        pair=int(data["B0"].pairs[i])
        if not flag[i] and not (day=="20101212" and pair in FOCUS):
            continue
        for b,x in data.items():
            source=arch[b if flag[i] else "B0"]
            d=x.projection[i]
            a=source["publication_valid"][i]
            audit.append(dict(pair=pair,frame=i,policy=b,segment_first=bool(flag[i]),changed=bool(i in modified[b]),
                source=POLICIES[b if flag[i] else "B0"],mass=float(x.evidence[i].sum(dtype=np.float64)),
                outward=float(np.nansum(source["outward"][i][a],dtype=np.float64)),
                static=float(np.nansum(source["static"][i][a],dtype=np.float64)),
                pa_peak=float(np.nanmax(d,initial=0)),max_trajectory_n=float(np.nanmax(source["trajectory_n_valid"][i][a],initial=0)),
                max_n_eff=float(np.nanmax(source["n_eff"][i][a],initial=0))))
    write(loc/"rd_timetable.csv",table)
    write(loc/"segment_evidence.csv",audit)
    write(loc/"frames.csv",frame_rows)
    write(loc/"tracks.csv",events)
    write(loc/"causality.csv",causal)
    write(loc/"d31_pending_audit.csv",visibility)
    write(loc/"reference_regions.csv",region_rows)
    write(loc/"focused_patch_scores.csv",patches)
    write(loc/"refit_runtime.csv",fit_time)
    provenance={str(p):d29.raw.sha(p) for p in inputs.values()}
    provenance[str(rd.pre/"01_rd_manifest.csv")]=d29.raw.sha(rd.pre/"01_rd_manifest.csv")
    (loc/"inputs.json").write_text(json.dumps(provenance,indent=2))
    (loc/"runtime.json").write_text(json.dumps(dict(total_s=perf_counter()-t0,load_and_refit_s=read_time,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**phase)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--date",required=True,choices=d29.DAYS)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    run(OUT/a.run_id,a.date)


if __name__=="__main__":
    main()
