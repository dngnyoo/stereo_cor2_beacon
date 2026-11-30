"""D21 immutable replay, actual early execution and target-day ownership."""
import argparse
import gzip
import json
import resource
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d20_overlap as d20
from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.pa_time_count import CONFIG, ALPHAS, TOL, archive_steps, fit_steps, stop_counts
from experiments.ret_tracking.pa_time_model import fields, fractions

OUT=raw.RESULTS/"ret_d21_automatic_model_count"
D20=d20.OUT/"v01"
RULES=("A1","A2")
RENDER_ALPHA=.01
ACTUAL_ALPHAS=(.001,.01,.05)


def target_indices(subset):
    return np.flatnonzero(np.asarray(subset)=="EVALUATION")


def folder(day,s,c):
    kind,lam=CONFIG[c]
    return D20/day/"sum"/"M1"/f"segment_{s:02d}"/kind/f"{lam:g}"


def pack(b,trials,reason,alpha,elapsed):
    p,r=b
    return dict(selected_k=r["k"],active=r["active"],evaluated_counts=len(trials),
                last_k=trials[-1][1]["k"],reason=reason,r=r["r"],overlap=r["p"],
                weighted_overlap=r["j"]-r["r"],count_penalty=r["count_penalty"],total=r["total"],
                converged=r["converged"],optimizer_method=r["method"],seconds=elapsed)


def offline(curve,alpha,rule):
    start=perf_counter()
    b,t,reason=stop_counts(archive_steps(curve),alpha,rule,8)
    row=pack(b,t,reason,alpha,perf_counter()-start)
    j=np.array([r["j"]+alpha*r["k"] for r in curve])
    best=int(j.argmin())
    row.update(complete_k=best,complete_j=j[best],gap=row["total"]-j[best])
    return row


def read_params(path,column):
    a=pd.read_csv(path)
    return {r.k:np.array(json.loads(getattr(r,column)),float).reshape(-1,5) for r in a.itertuples()}


def actual(root,z,v,h,obs,saved,rows):
    ix=np.flatnonzero(saved.segment==saved.loc[saved.pair==36,"segment"].iloc[0])
    s=int(saved.segment.iloc[ix[0]])
    hours=h[ix]-h[ix[0]]
    y=obs["sum"][ix]
    archive=pd.read_csv(d20.D19/"20101212/sum/M1/L0/parameters.csv")
    prior={r.k:np.array(json.loads(r.values_json),float).reshape(-1,5)
           for r in archive[archive.segment==s].itertuples()}
    table,history=[],[]
    for c,(kind,lam) in CONFIG.items():
        adjacent={"C1":.1,"C2":.03}
        neighbor=read_params(folder("20101212",s,c).parent/f"{adjacent[c]:g}"/"parameters.csv","params") if c in adjacent else {}
        curve=pd.read_csv(folder("20101212",s,c)/"objective.csv").to_dict("records")
        for alpha in ACTUAL_ALPHAS:
            for rule in RULES:
                rerun=False
                for budget in (8,12):
                    if budget==12 and not rerun:
                        break
                    start=perf_counter()
                    b,t,reason=stop_counts(fit_steps(y,np.isfinite(y),hours,z["pa_deg"],kind,lam,prior,neighbor),
                                           alpha,rule,budget)
                    row=pack(b,t,reason,alpha,perf_counter()-start)
                    evals=[r for _,r in t]
                    assert len(t)==row["last_k"]+1
                    assert np.all(np.diff([r["j"] for r in evals])<=1e-12)
                    row.update(config=c,segment=s,alpha=alpha,rule=rule,budget=budget,
                               archive_gap=row["total"]-min(r["j"]+alpha*r["k"] for r in curve),
                               parameters=json.dumps(b[0].tolist()))
                    table.append(row)
                    history.extend(dict(config=c,segment=s,alpha=alpha,rule=rule,budget=budget,
                                        **r0,parameters=json.dumps(p.tolist())) for p,r0 in t)
                    rerun=reason=="budget_limit" and alpha==.001
    pd.DataFrame(table).to_csv(root/"actual_early_stop.csv",index=False)
    with (root/"actual_history.jsonl").open("w") as f:
        for row in history:
            f.write(json.dumps(row)+"\n")


def allocation(p,v,y,maps,case_ids,ix,data,cache,z,target,reference):
    weights,res=fractions(maps,y,np.isfinite(y),"O2")
    np.testing.assert_allclose(weights.sum(0)+res,1.,atol=1e-12,rtol=0)
    own=np.zeros((len(ix),64,64),np.int32)
    patch_rows,results=[],[]
    for j,i in enumerate(ix):
        yy,xx,o,st,n,sc,win,runner=d19.score(p[i],weights[:,j],res[j],cache[i],case_ids)
        own[j,yy,xx]=o
        assert not np.any((own[j]>0)&~(data.states[i]==1))
        parts=weights[:,j,:,None]*p[i]
        np.testing.assert_allclose(parts.sum(0)+res[j,:,None]*p[i],p[i],atol=1e-12,rtol=1e-12)
        pair=int(z["pair_index"][i])
        record=dict(frame=i,pair=pair,assigned=np.count_nonzero(o),detected=len(yy),
                    residual_mass=float(np.sum(res[j,:,None]*p[i])),target_day=bool(target[i]))
        if reference is not None and pair in (34,36,38,40,42,44,49):
            ref=reference[i,yy,xx]
            groups=(np.isin(ref,[7,8]),ref==9,ref==10,np.isin(yy*64+xx,d20.ISOLATED))
            for label,m in zip(("outer","trailing","lower","isolated"),groups):
                ids,cnt=np.unique(o[m],return_counts=True)
                record[label]=json.dumps(dict(zip(map(int,ids),map(int,cnt))))
            record["weak_PA_fit"]=float(maps[:,j,200:221].sum())
            record["weak_PA_obs"]=float(np.nansum(y[j,200:221]))
        results.append(record)
        patch_rows.extend(dict(frame=i,pair=pair,patch_id=r*64+c,owner=tid,status=status,valid_px=n0,
                        highest=high,runner_up=lo,residual_score=r0)
                    for r,c,tid,status,n0,high,lo,r0 in zip(yy,xx,o,st,n,win,runner,sc[-1]))
    return own,weights,res,results,patch_rows


def save_case(dest,parameters,p,v,obs,maps,ids,ix,data,cache,z,target,reference,expected=None):
    dest.mkdir(parents=True)
    own,w,r,summary,patches=allocation(p,v,obs,maps,ids,ix,data,cache,z,target,reference)
    if expected is not None:
        np.testing.assert_array_equal(own,expected)
    np.savez_compressed(dest/"ownership.npz",parameters=parameters,weights=w,residual_fraction=r,
                        patch_owners=own,reconstruction=maps.sum(0),residual=obs-maps.sum(0),
                        frame=ix,pair=z["pair_index"][ix],utc_ns=z["timestamp_ns"][ix],target_day=target[ix])
    pd.DataFrame(summary).to_csv(dest/"frame.csv",index=False)
    pd.DataFrame(patches,columns=["frame","pair","patch_id","owner","status","valid_px","highest",
        "runner_up","residual_score"]).to_csv(dest/"patches.csv.gz",index=False)


def day(root,day):
    start=perf_counter()
    dest=root/day
    dest.mkdir()
    z,v,t,h,obs,paths,saved=d19.source(day)
    p=np.where(v,z["evidence"],0)
    data=d19.d18.Inputs(day)
    target=np.zeros(len(h),bool)
    target[target_indices(saved.subset)]=True
    np.testing.assert_array_equal(target,np.array([data.subset(i)=="EVALUATION" for i in range(len(h))]))
    cache=d19.patch_cache(data,v,z["radius_px"])
    ref=d19.d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    rows,history=[],[]
    for s,g in saved[saved.segment>=0].groupby("segment"):
        ix=g.index.to_numpy()
        hours=h[ix]-h[ix[0]]
        for c,(kind,lam) in CONFIG.items():
            archive=folder(day,s,c)
            paths.extend(archive/name for name in ("objective.csv","parameters.csv","fit.npz"))
            curve=pd.read_csv(archive/"objective.csv").to_dict("records")
            book=read_params(archive/"parameters.csv","params")
            sub=[]
            for alpha in ALPHAS:
                for rule in RULES:
                    info=offline(curve,alpha,rule)
                    row=dict(date=day,segment=s,config=c,rule=rule,alpha=alpha,lam=lam,
                             first_pair=z["pair_index"][ix[0]],last_pair=z["pair_index"][ix[-1]],
                             fit_frames=len(ix),target_frames=int(target[ix].sum()),**info)
                    rows.append(row)
                    sub.append(row)
                    for rec in curve[:row["evaluated_counts"]]:
                        history.append(dict(date=day,segment=s,config=c,rule=rule,alpha=alpha,**rec,
                                            total=rec["j"]+alpha*rec["k"]))
            with np.load(archive/"fit.npz") as old:
                oracle=old["patch_owners"]
            for k in sorted({x["selected_k"] for x in sub}):
                par=book[k]
                maps=fields(par,hours,z["pa_deg"],"M1")[0]
                save_case(dest/"selected"/f"segment_{s:02d}"/c/f"K{k}",par,p,v,obs["sum"][ix],maps,
                          s*8+np.arange(1,k+1),ix,data,cache,z,target,ref,oracle[k])
    pd.DataFrame(rows).to_csv(dest/"archived_replay.csv",index=False)
    pd.DataFrame(history).to_csv(dest/"archived_prefix_history.csv",index=False)
    saved.assign(target_export=target).to_csv(dest/"observations.csv",index=False)
    if day==raw.DAYS[0]:
        actual(dest,z,v,h,obs,saved,rows)
        t=pd.read_csv(dest/"actual_early_stop.csv")
        for row in t.itertuples():
            ix=np.flatnonzero(saved.segment==row.segment)
            par=np.array(json.loads(row.parameters)).reshape(-1,5)
            maps=fields(par,h[ix]-h[ix[0]],z["pa_deg"],"M1")[0]
            save_case(dest/"actual_selected"/f"{row.config}_{row.rule}_{row.alpha:g}_budget{row.budget}",
                      par,p,v,obs["sum"][ix],maps,row.segment*32+np.arange(1,row.selected_k+1),
                      ix,data,cache,z,target,ref)
    files=paths+[d19.D18/day/"observations.csv",d19.d18.RAW/day/"projections.npz",
        D20/"artifacts.sha256",data.pre/"target_wcs_header.txt",
        Path(__file__),Path(__file__).with_name("pa_time_count.py"),
        Path(__file__).with_name("pa_time_overlap.py"),Path(__file__).with_name("d2i_patch_assignment.py")]
    if day==raw.DAYS[0]:
        files.append(d20.D19/"20101212/sum/M1/L0/parameters.csv")
        ix=saved.loc[saved.pair==36,"segment"].iloc[0]
        for c,l in (("C1",.1),("C2",.03)):
            files.append(folder(day,ix,c).parent/f"{l:g}"/"parameters.csv")
    (dest/"configuration.json").write_text(json.dumps(dict(source_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        alphas=ALPHAS,settings=CONFIG,tolerance=TOL,actual_alphas=ACTUAL_ALPHAS if day==raw.DAYS[0] else [],
        numeric_history_frames=len(h),target_frames=int(target.sum()),warmup_frames=int((~target).sum()),
        sha256={str(x):raw.sha(x) for x in files},seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def synthetic(root):
    started=perf_counter()
    loc=root/"synthetic"
    loc.mkdir()
    a=pd.read_csv(D20/"synthetic/control_sweep.csv")
    for c,(kind,lam) in CONFIG.items():
        assert len(a[(a.penalty==kind)&(a.lam==lam)])>0 or c=="C2"
    pa=np.arange(0.,360,3)
    h=np.arange(0.,15,.5)
    def atom(center,t,width=17):
        return fields(np.array([[center,width,1.,t,1.4]]),h,pa,"M1")[0][0]
    main=atom(110,5)
    y=main+.65*atom(130,5.3,13)
    rng=np.random.default_rng(920)
    noise=np.zeros_like(main)
    noise.flat[rng.choice(main.size,30,replace=False)]=.04
    cases={"internal_peaks":(y,1),"independent_separated":(main+atom(206,6),2),
           "independent_adjacent":(main+atom(142,6),2),"independent_partial_overlap":(main+atom(134,6,19),2),
           "strong_weak":(y+.10*atom(214,9),2),"sequential_same_PA":(main+atom(110,10),2),
           "diffuse":(main+.03,1),"isolated_noise":(main+noise,1),
           "empty":(np.zeros_like(main),0),"identical_PA_Time_independent_radial":(1.65*main,2),
           "identical_PA_Time_one_event":(1.65*main,1)}
    report,curves=[],[]
    for label,(y,truth) in cases.items():
        valid=np.ones_like(y,bool)
        for c,(kind,lam) in CONFIG.items():
            prior={}
            base=fit_steps(y,valid,h,pa,kind,lam,prior,{})
            curve=[]
            for k in range(9):
                params,row=next(base)
                curves.append(dict(case=label,config=c,truth=truth,parameters=json.dumps(params.tolist()),
                                   **{key:val for key,val in row.items() if key!="optimizer"}))
                curve.append(row)
            for alpha in ALPHAS:
                for rule in RULES:
                    report.append(dict(case=label,truth=truth,config=c,alpha=alpha,rule=rule,**offline(curve,alpha,rule)))
    pd.DataFrame(report).to_csv(loc/"count_selection.csv",index=False)
    pd.DataFrame(curves).to_csv(loc/"curves.csv",index=False)
    a.to_csv(loc/"archived_D20_controls.csv",index=False)
    pd.read_csv(D20/"synthetic/archived_D19_controls.csv").to_csv(loc/"archived_D19_controls.csv",index=False)
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("setup","day","synthetic","render","figures","verify","assemble"))
    parser.add_argument("--date",choices=raw.DAYS,default="20101212")
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    root=OUT/args.run_id
    if args.stage=="setup":
        root.mkdir(parents=True)
        (root/"preservation.json").write_text(json.dumps(dict(d20=subprocess.check_output(["git","rev-parse",
            "ret-d20-verified^{}"],text=True).strip(),verified_artifacts=5300,passed_regressions=61,
            warmup="Included in original inputs and fitting, excluded from target exports"),indent=2)+"\n")
    elif args.stage=="day":
        day(root,args.date)
    elif args.stage=="synthetic":
        synthetic(root)
    elif args.stage in ("render","figures","verify"):
        from experiments.ret_tracking.d21_count_figures import render, figures, verify
        if args.stage=="render":
            render(root,args.date)
        elif args.stage=="figures":
            figures(root)
        else:
            verify(root)
    else:
        for day_id in raw.DAYS:
            assert (root/day_id/"configuration.json").is_file()
        assert (root/"verified_exports.csv").is_file()
        files=sorted(f for f in root.rglob("*") if f.is_file())
        with (root/"artifacts.sha256").open("x") as out:
            for f in files:
                out.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


if __name__=="__main__":
    main()
