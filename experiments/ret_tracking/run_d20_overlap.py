"""D20 regularization paths on D19 projection and P04 scoring contracts."""
import argparse
import gzip
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.pa_time_loss import penalty_path
from experiments.ret_tracking.pa_time_model import fields, fractions
from experiments.ret_tracking.pa_time_overlap import LAMBDAS, BUDGET, measures, optimize, search

OUT=raw.RESULTS/"ret_d20_overlap_regularization"
D19=d19.OUT/"v01"
SECONDARY=(0.,.003,.03,.3)
PAIRS=(34,36,38,39,40,41,42,43,44,49)
ISOLATED=(560,561,624)


def prior_table(folder):
    table=pd.read_csv(folder/"parameters.csv")
    return {s:[np.array(json.loads(a)).reshape(k,5 if folder.parent.name=="M1" else 6)
               for k,a in zip(group.k,group.values_json)] for s,group in table.groupby("segment")}


def run(root,day,projection,model,focus):
    start=perf_counter()
    z,valid,t,h,ys,inputs,saved=d19.source(day)
    data=d19.d18.Inputs(day)
    cache=d19.patch_cache(data,valid,z["radius_px"])
    p=np.where(valid,z["evidence"],0)
    obs=ys[projection]
    pa=z["pa_deg"]
    ref=d19.d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    dest=root/("focus" if focus else day)/projection/model
    dest.mkdir(parents=True)
    prior=D19/("focus" if focus else day)/projection/model/"L0"
    archive=prior_table(prior)
    with np.load(prior/"fit_and_ownership.npz") as f:
        old_fit=f["reconstruction"]
        old_owners=f["patch_owners"]
    old_metrics=pd.read_csv(prior/"loss_curve.csv")
    full=projection=="sum" and model=="M1"
    lambdas=LAMBDAS if full else SECONDARY
    if focus and not full:
        raise ValueError("Focus stage is M1 sum")
    records=[]
    for s,group in saved[saved.segment>=0].groupby("segment"):
        ix=group.index.to_numpy()
        if focus and 36 not in z["pair_index"][ix]:
            continue
        vals=obs[ix].astype(np.float64,copy=False)
        v=np.isfinite(vals)
        hours=h[ix]-h[ix[0]]
        old=archive[s]
        expected=old_metrics[old_metrics.segment==s]
        for k,parameters in enumerate(old):
            f=fields(parameters,hours,pa,model)[0]
            np.testing.assert_allclose(f.sum(0)[v],old_fit[k,ix][v],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(measures(f[:,v],vals[v],"min",0)[0],expected.normalized_loss.iloc[k],
                                       rtol=1e-10,atol=1e-13)
            w,r=fractions(f,vals,v,"O2")
            ids=s*8+np.arange(1,k+1)
            for j,i in enumerate(ix):
                yy,xx,o,*_=d19.score(p[i],w[:,j],r[j],cache[i],ids)
                np.testing.assert_array_equal(o,old_owners[k,i,yy,xx])
        previous={}
        for kind in ("min","cos"):
            for lam in lambdas:
                case=dest/f"segment_{s:02d}"/kind/f"{lam:g}"
                case.mkdir(parents=True)
                if kind=="cos" and not lam:
                    pars,rows,hist=zero_control
                    rows=[dict(row,p=measures(fields(par,hours,pa,model)[0][:,v],vals[v],"cos",0)[1])
                          for row,par in zip(rows,pars)]
                else:
                    from_focus=root/"focus"/projection/model/f"segment_{s:02d}"/kind/f"{lam:g}"
                    if not focus and full and from_focus.is_dir():
                        pars=[np.array(json.loads(q)).reshape(-1,5) for q in pd.read_csv(from_focus/"parameters.csv").params]
                        rows=pd.read_csv(from_focus/"objective.csv").to_dict("records")
                        hist=pd.read_csv(from_focus/"optimizer.csv").to_dict("records")
                    else:
                        pars,rows,hist=search(vals,v,hours,pa,model,kind,lam,old,previous.get(kind))
                if kind=="min" and not lam:
                    zero_control=(pars,rows,hist)
                previous[kind]=pars
                residual=np.ones((9,*vals.shape))
                weights=np.zeros((9,8,*vals.shape))
                recon=np.full((9,*vals.shape),np.nan)
                own=np.zeros((9,len(ix),64,64),np.int32)
                overlap_table=[]
                component_table=[]
                point_table=[]
                patch_count=[]
                peak_table=[]
                for row,hist_row in enumerate(hist):
                    peak=hist_row.get("peak")
                    if isinstance(peak,tuple):
                        hist_row["peak_utc_ns"]=int(z["timestamp_ns"][ix[peak[0]]])
                        hist_row["peak_pa"]=int(pa[peak[1]])
                    peak_table.append(hist_row)
                with gzip.open(case/"patches.csv.gz","wt",compresslevel=3) as stream:
                    stream.write("k,pair,patch_id,owner,valid_px,status,best,runner_up,residual_score\n")
                    for k,param in enumerate(pars):
                        fs=fields(param,hours,pa,model)[0]
                        w,r=fractions(fs,vals,v,"O2")
                        np.testing.assert_allclose(w.sum(0)+r,1,atol=1e-12,rtol=0)
                        assert (w>=0).all() and (r>=0).all()
                        weights[k,:k]=w
                        residual[k]=r
                        recon[k]=np.where(v,fs.sum(0),np.nan)
                        selected=fs[:,v]
                        for a,q in enumerate(param):
                            component_table.append(dict(k=k,component=a+1,mass=selected[a].sum(),
                                pa=q[0],sigma_pa=q[1],peak=q[2],center_utc_ns=int(z["timestamp_ns"][ix[0]]+q[3]*3.6e12),
                                sigma_rise=q[4],sigma_decay=q[-1]))
                        for (a,f),(b,g) in combinations(enumerate(selected),2):
                            inter=np.minimum(f,g).sum()
                            denom=np.linalg.norm(f)*np.linalg.norm(g)
                            overlap_table.append(dict(k=k,i=a+1,j=b+1,intersection=inter,
                                normalized_intersection=inter/max(vals[v].sum(),1e-30),
                                cosine=np.dot(f,g)/denom if denom else 0.,soft_iou=inter/max(np.maximum(f,g).sum(),1e-30)))
                        for j,i in enumerate(ix):
                            ids=s*8+np.arange(1,k+1)
                            yy,xx,owner,status,n,sc,win,runner=d19.score(p[i],w[:,j],r[j],cache[i],ids)
                            own[k,j,yy,xx]=owner
                            pair=int(z["pair_index"][i])
                            patch_count.append(dict(k=k,pair=pair,assigned=int(np.count_nonzero(owner)),detected=len(yy),
                                                    residual_mass=float(np.sum(r[j,:,None]*p[i]))))
                            stream.writelines(f"{k},{pair},{y*64+x},{o},{cnt},{st},{a:.8g},{b:.8g},{c:.8g}\n"
                                for y,x,o,cnt,st,a,b,c in zip(yy,xx,owner,n,status,win,runner,sc[-1]))
                            if ref is not None and pair in PAIRS:
                                rids=ref[i,yy,xx]
                                matches=[np.isin(rids,[7,8]),rids==9,rids==10,np.isin(yy*64+xx,ISOLATED)]
                                for key,mask in zip(("outer","trailing","lower","isolated"),matches):
                                    unique,counts=np.unique(owner[mask],return_counts=True)
                                    point_table.append(dict(k=k,pair=pair,reference=key,
                                        owners=json.dumps(dict(zip(map(int,unique),map(int,counts)))),
                                        mass=json.dumps((sc[:,mask]@n[mask]).tolist())))
                            if pair==49:
                                rows[k]["weak_sum"]=float(np.nansum(recon[k,j,200:221]))
                    assert not np.any((own>0)&~(data.states[ix]==1)[None])
                for row in rows:
                    row["weighted_penalty"]=lam*row["p"]
                    row["d19_r"]=float(expected.normalized_loss.iloc[int(row["k"])])
                for name,table in (("objective",rows),("optimizer",peak_table),("components",component_table),
                                   ("overlap",overlap_table),("reference",point_table),("frame",patch_count)):
                    pd.DataFrame(table).to_csv(case/f"{name}.csv",index=False)
                pd.DataFrame(dict(k=range(9),params=[json.dumps(q.tolist()) for q in pars])).to_csv(case/"parameters.csv",index=False)
                pd.DataFrame(penalty_path([x["j"] for x in rows]),columns=["k","alpha_lo","alpha_hi"]).to_csv(case/"alpha_path.csv",index=False)
                np.savez_compressed(case/"fit.npz",weights=weights,residual_fraction=residual,reconstruction=recon,
                    residual=vals[None]-recon,patch_owners=own,pair=z["pair_index"][ix],utc_ns=z["timestamp_ns"][ix])
                records.extend(dict(day=day,segment=s,projection=projection,model=model,penalty=kind,lam=lam,**r0) for r0 in rows)
    pd.DataFrame(records).to_csv(dest/"path.csv",index=False)
    extra=[prior/"parameters.csv",prior/"fit_and_ownership.npz",prior/"loss_curve.csv",D19/"artifacts.sha256",
           d19.D18/day/"observations.csv",d19.d18.RAW/day/"projections.npz",Path(__file__),
           Path(__file__).with_name("pa_time_overlap.py"),Path(d19.__file__),
           Path(__file__).with_name("pa_time_model.py"),Path(__file__).with_name("d2i_patch_assignment.py")]
    (dest/"configuration.json").write_text(json.dumps(dict(source_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        day=day,projection=projection,model=model,lambdas=lambdas,optimization_budget=BUDGET,d19_exact_parity=True,
        sha256={str(f):raw.sha(f) for f in inputs+extra},seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def synthetic(root):
    start=perf_counter()
    out=root/"synthetic"
    out.mkdir()
    pa=np.arange(0.,360,3)
    hours=np.arange(0.,15,.5)
    def atom(center,time,width=17,rise=1.4,decay=1.4):
        return fields(np.array([[center,width,1.,time,rise,decay]]),hours,pa,"M2")[0][0]
    base=atom(110,5.)
    phases={f"separation_{d:g}":(base,atom(110+d,6.,width=17+d/12)) for d in (0,8,16,24,32,48,64,96,112)}
    phases.update({
        "internal_substructure":(base+.65*atom(130,5.3,13),None),
        "broad_asymmetric":(atom(110,4,26,.65,3.5),None),
        "same_PA_sequential":(base,atom(110,10.)),
        "same_PA_same_time_radial":(base,.65*base),
        "weak_internal_0.02":(base+.65*atom(133,5.3,13),.02*atom(214,9)),
        "weak_internal_0.10":(base+.65*atom(133,5.3,13),.1*atom(214,9)),
        "weak_internal_0.25":(base+.65*atom(133,5.3,13),.25*atom(214,9)),
    })
    rows=[]
    for name,(a,b) in phases.items():
        y=a if b is None else a+b
        mask=np.ones_like(y,bool)
        l2=np.linalg.norm(a)*np.linalg.norm(b) if b is not None else 0
        truth_cos=float((a*b).sum()/l2) if l2 else np.nan
        for model in (("M1","M2") if name=="broad_asymmetric" else ("M1",)):
            plain=search(y,mask,hours,pa,model,"min",0,kmax=4)[0]
            for typ in ("min","cos"):
                prior=None
                for lam in (0.,.003,.03,.3,1.):
                    pars,result,_=search(y,mask,hours,pa,model,typ,lam,plain,prior,kmax=4)
                    prior=pars
                    for p,row in zip(pars,result):
                        g=fields(p,hours,pa,model)[0]
                        w,res=fractions(g,y,mask,"O2")
                        capture=cross=np.nan
                        if b is not None and len(p):
                            j=np.argmax((w*b).sum((1,2)))
                            capture=float((w[j]*b).sum()/b.sum())
                            cross=float((w[j]*a).sum()/a.sum())
                        rows.append(dict(case=name,model=model,penalty=typ,lam=lam,truth_cosine=truth_cos,
                                        capture=capture,cross=cross,params=json.dumps(p.tolist()),**row))
    pd.DataFrame(rows).to_csv(out/"control_sweep.csv",index=False)
    pd.read_csv(D19/"synthetic/synthetic.csv").to_csv(out/"archived_D19_controls.csv",index=False)
    (out/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def check_minimum(root):
    z,v,t,h,obs,_,saved=d19.source("20101212")
    s=saved.loc[saved.pair==36,"segment"].iloc[0]
    part=np.flatnonzero(saved.segment==s)
    yy=obs["sum"][part]
    mask=np.isfinite(yy)
    yy=np.where(mask,yy,0)
    hour=h[part]-h[part[0]]
    pa=z["pa_deg"]
    rows=[]
    for lam in (.003,.03,.3):
        base=root/f"focus/sum/M1/segment_{s:02d}/min/{lam:g}"
        params=np.array(json.loads(pd.read_csv(base/"parameters.csv").params.iloc[4]))
        for eps in (0.,1e-6,1e-5):
            opt,res=optimize(params,yy,mask,hour,pa,"M1","min",lam,smooth=eps)
            original=measures(fields(params,hour,pa,"M1")[0][:,mask],yy[mask],"min",lam)
            actual=measures(fields(opt,hour,pa,"M1")[0][:,mask],yy[mask],"min",lam)
            rows.append(dict(lam=lam,smooth_relative_scale=eps,original_r=original[0],original_p=original[1],
                             original_j=original[2],exact_r=actual[0],exact_p=actual[1],exact_j=actual[2],
                             solver_success=res.success,iterations=res.nit))
    pd.DataFrame(rows).to_csv(root/"minimum_solver_sensitivity.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("setup","focus","synthetic","day","minimum_check","figures","render","assemble"))
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--date",choices=raw.DAYS,default="20101212")
    parser.add_argument("--projection",choices=("sum","max"),default="sum")
    parser.add_argument("--model",choices=("M1","M2"),default="M1")
    parser.add_argument("--penalty",choices=("min","cos"),default="min")
    parser.add_argument("--lam",type=float,default=.03)
    parser.add_argument("--k",type=int,choices=range(9),default=4)
    args=parser.parse_args()
    root=OUT/args.run_id
    if args.stage=="setup":
        root.mkdir(parents=True)
        p=subprocess.check_output(["git","rev-parse","ret-d19-verified^{}"],text=True).strip()
        (root/"preservation.json").write_text(json.dumps(dict(checkpoint=p,verified_artifacts=1400,
            verified_regressions=56,primary_lambdas=LAMBDAS,secondary_lambdas=SECONDARY,
            secondary_projections_models=[["max","M1"],["sum","M2"]]),indent=2)+"\n")
    elif args.stage in ("focus","day"):
        run(root,args.date,args.projection,args.model,args.stage=="focus")
    elif args.stage=="synthetic":
        synthetic(root)
    elif args.stage=="minimum_check":
        check_minimum(root)
    elif args.stage in ("figures","render"):
        from experiments.ret_tracking.d20_overlap_figures import diagnostics, render
        if args.stage=="figures":
            diagnostics(root)
        else:
            render(root,args.date,args.projection,args.model,args.penalty,args.lam,args.k)
    else:
        for day in raw.DAYS:
            assert (root/day/"sum/M1/configuration.json").is_file()
        files=[f for f in sorted(root.rglob("*")) if f.is_file()]
        with (root/"artifacts.sha256").open("x") as stream:
            for f in files:
                stream.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


if __name__=="__main__":
    main()
