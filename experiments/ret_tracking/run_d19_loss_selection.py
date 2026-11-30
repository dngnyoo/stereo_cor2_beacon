"""D19 loss sensitivity using the D18 projection, segmentation and ownership adapters."""
import argparse
import gzip
import json
import resource
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from zipfile import ZipFile

from experiments.ret_tracking import run_d18_pa_time_fitting as d18
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, assign
from experiments.ret_tracking.pa_time_model import fields, fractions
from experiments.ret_tracking.pa_time_loss import LOSSES, sweep, penalty_path, objective

OUT=raw.RESULTS/"ret_d19_loss_model_selection"
D18=d18.OUT/"v01"
MODELS=("M1","M2")
KINDS=("sum","max")
KMAX=8
FOCUS=(34,36,38,40,42,44,49)


def source(day):
    z,valid,accepted,times,_,_,paths,_=raw.load(day)
    with np.load(d18.RAW/day/"projections.npz") as archive:
        vals=raw.project(z["evidence"],valid,2)
        for key,val in zip(("sum","max","support"),vals):
            np.testing.assert_array_equal(val,archive[f"pa_time_{key}"])
    saved=pd.read_csv(D18/day/"observations.csv")
    hours=(z["timestamp_ns"]-z["timestamp_ns"][0])/3.6e12
    parts=d18.split(accepted & (vals[2]>0).any(axis=1),hours)
    rebuilt=np.full(len(hours),-1)
    for j,part in enumerate(parts):
        rebuilt[part]=j
    np.testing.assert_array_equal(rebuilt,saved.segment)
    return z,valid,times,hours,dict(zip(KINDS,vals[:2])),paths,saved


def archive_params(table,s,model):
    a=table[(table.segment==s)&(table.model==model)]
    return {int(k):[np.array([json.loads(p) for p in b.sort_values("component").parameters])
                    for _,b in g.groupby("seed")] for k,g in a.groupby("k")}


def patch_cache(data,valid,radius):
    sampler=PatchSampling((256,256),data.geometry.sx,data.geometry.sy,radius)
    cache=[]
    dy,dx=np.indices((4,4))
    for i in range(len(valid)):
        row,col=np.nonzero(data.states[i]==1)
        y=4*row[:,None]+dy.ravel()
        x=4*col[:,None]+dx.ravel()
        support=sampler.support(valid[i],data.valid[i])[y,x]
        cache.append((row,col,support,sampler.pa_indices[:,y,x],sampler.r_indices[:,y,x],
                      sampler.weights[:,y,x]))
    return cache


def score(p,weights,residual,entry,ids,details=False):
    row,col,support,a,b,interpolation=entry
    allocation=np.vstack((weights,residual))
    values=(allocation[:,a]*p[a,b][None]*interpolation[None]).sum(axis=1)
    n=support.sum(1)
    scores=np.divide((values*support).sum(2),n,out=np.zeros((len(ids)+1,len(n))),where=n>0)
    owner,status,best,runner=assign(scores[:-1],scores[-1],n,ids,True)
    return row,col,owner,status,n,scores,best,runner


def correlation(resid,mask,axis):
    a,b=(resid[:,:-1],resid[:,1:]) if axis==1 else (resid[:-1],resid[1:])
    use=(mask[:,:-1]&mask[:,1:]) if axis==1 else (mask[:-1]&mask[1:])
    a,b=a[use],b[use]
    return np.corrcoef(a,b)[0,1] if len(a)>1 and a.std()>0 and b.std()>0 else np.nan


def run_case(dest,z,valid,hours,obs,saved,kind,model,loss,archived,cache,refs, focus=False, base=None):
    dest.mkdir(parents=True)
    metrics,paths,history,adds,holdouts,focus_rows,owner_frames,params=[],[],[],[],[],[],[],[]
    n=len(obs)
    owners=np.zeros((9,n,64,64),np.int32)
    reconstruction=np.full((9,*obs.shape),np.nan)
    weights=np.zeros((9,KMAX,*obs.shape),np.float64)
    residual=np.ones((9,*obs.shape),np.float64)
    pa=z["pa_deg"]
    p=np.where(valid,z["evidence"],0)
    with gzip.open(dest/"patches.csv.gz","wt") as patch_file:
        patch_file.write("segment,k,frame,pair,patch_id,owner,status,valid_pixels,best,runner_up,residual_score\n")
        for s,group in saved[saved.segment>=0].groupby("segment"):
            ix=group.index.to_numpy()
            if focus and not np.any(z["pair_index"][ix]==36):
                continue
            h=hours[ix]-hours[ix[0]]
            y=obs[ix]
            mask=np.isfinite(y)
            old=archive_params(archived,s,model) if loss=="L0" else None
            reused=base is not None and 36 in z["pair_index"][ix]
            if reused:
                source_dir=base
                trial=pd.read_csv(source_dir/"parameters.csv")
                keep=[np.array(json.loads(x)).reshape(-1,5 if model=="M1" else 6) for x in trial.values_json]
                values=pd.read_csv(source_dir/"loss_curve.csv").objective.to_numpy()
                his=pd.read_csv(source_dir/"optimizer.csv").to_dict("records")
                add=pd.read_csv(source_dir/"additions.csv").to_dict("records")
            else:
                keep,values,his,add=sweep(y,mask,h,pa,model,loss,archived=old)
            stamp=pd.to_datetime(z["timestamp_ns"][ix],utc=True)
            for table,entries in ((history,his),(adds,add)):
                for row in entries:
                    peak=row.get("peak")
                    if isinstance(peak,tuple):
                        row.update(peak_pa=int(pa[peak[1]]),peak_utc=str(stamp[peak[0]]),
                                   raw_peak=peak[2],transformed_peak=peak[3])
                    table.append(dict(segment=s,**{k:v for k,v in row.items() if k!="segment"}))
            normalized=values/values[0] if values[0]>0 else np.zeros_like(values)
            for k,lo,hi in penalty_path(normalized):
                paths.append(dict(segment=s,k=k,lambda_min=lo,lambda_max=hi))
            for k,par in enumerate(keep):
                params.append(dict(segment=s,k=k,values_json=json.dumps(par.tolist())))
                f=fields(par,h,pa,model)[0]
                recon=f.sum(0)
                reconstruction[k,ix]=np.where(mask,recon,np.nan)
                w,r=fractions(f,y,mask,"O2")
                np.testing.assert_allclose(w.sum(0)+r,1.,atol=1e-12,rtol=0)
                assert np.all(w>=0) and np.all(r>=0)
                weights[k,:k,ix]=w.transpose(1,0,2)
                residual[k,ix]=r
                errors=np.where(mask,y-recon,0.)
                sse=float(np.sum(errors**2))
                nn=int(mask.sum())
                # Gaussian IID likelihood with one estimated residual variance, nominal parameters.
                deviance=nn*np.log(sse/nn) if sse>0 and nn else np.nan
                effective=int((par[:,2]>0).sum())
                count=par.size
                prior=values[k-1] if k else np.nan
                improvement=prior-values[k]
                metrics.append(dict(segment=s,k=k,nonzero_components=effective,parameters=count,
                    valid_cells=nn,objective=values[k],normalized_loss=normalized[k],sse=sse,
                    absolute_error=np.abs(errors).sum(),explained=np.minimum(y[mask],recon[mask]).sum(),
                    positive_residual=np.maximum(errors,0).sum(),negative_residual=np.maximum(-errors,0).sum(),
                    improvement=improvement,relative=improvement/prior if prior>0 else np.nan,
                    zero_normalized_improvement=improvement/values[0] if values[0]>0 else np.nan,
                    aic=deviance+2*(count+1) if loss=="L0" else np.nan,
                    bic=deviance+np.log(max(nn,1))*(count+1) if loss=="L0" else np.nan,
                    pa_lag1=correlation(errors,mask,1),time_lag1=correlation(errors,mask,0),
                    fallback=add[k-1]["fallback"] if k else False,converged=add[k-1]["converged"] if k else None))
                ids=s*8+np.arange(1,k+1)
                for j,i in enumerate(ix):
                    row,col,owner,status,cnt,sc,best,runner=score(p[i],w[:,j],r[j],cache[i],ids)
                    owners[k,i,row,col]=owner
                    pair=z["pair_index"][i]
                    patch_file.writelines(f"{s},{k},{i},{pair},{yy*64+xx},{tid},{state},{support},{b:.9g},{rr:.9g},{rs:.9g}\n"
                        for yy,xx,tid,state,support,b,rr,rs in zip(row,col,owner,status,cnt,best,runner,sc[-1]))
                    owner_frames.append(dict(segment=s,k=k,frame=i,pair=pair,detected=len(row),
                        assigned=int(np.count_nonzero(owner)),residual_wins=int(np.sum(status=="residual")),
                        residual_mass=float(np.sum(r[j,:,None]*p[i]))))
                    if refs is not None and (pair in FOCUS or pair in (39,41,43)):
                        ref=refs[i,row,col]
                        for name,match in (("outer",np.isin(ref,[7,8])),("trailing",ref==9),
                                            ("lower",ref==10),("distant_RD_patch",((ref==0)|(ref>10))&(col>51)&(row<23))):
                            a,b=np.unique(owner[match],return_counts=True)
                            focus_rows.append(dict(k=k,pair=pair,reference=name,detected=int(match.sum()),
                                owners=json.dumps(dict(zip(map(int,a),map(int,b)))),
                                sample_mass=json.dumps((sc[:,match]@cnt[match]).tolist())))
            if reused:
                holdouts.extend(pd.read_csv(base/"holdout.csv").to_dict("records"))
                continue
            time_block=np.zeros((len(ix),1),bool)
            if len(ix)>=4:
                start=len(ix)//3
                time_block[start:start+max(1,len(ix)//5)]=True
            masks={"angular_stride":np.broadcast_to(pa%8==0,mask.shape),
                   "angular_block":np.broadcast_to((pa>=96)&(pa<112),mask.shape),
                   "temporal_block":np.broadcast_to(time_block,mask.shape)}
            for style,block in masks.items():
                held=mask&block
                train=mask&~block
                if not (held.any() and train.any()):
                    continue
                alternatives,train_losses,_,_=sweep(y,train,h,pa,model,loss,iterations=80,alternatives=False)
                zero=objective(y[held],np.zeros(held.sum()),loss)
                for k,model_params in enumerate(alternatives):
                    pred=fields(model_params,h,pa,model)[0].sum(0)[held]
                    score_value=objective(y[held],pred,loss)
                    holdouts.append(dict(segment=s,style=style,k=k,heldout_cells=held.sum(),train_loss=train_losses[k],
                        test_loss=score_value,test_loss_zero=zero,test_sse=np.sum((y[held]-pred)**2),
                        test_sse_zero=np.sum(y[held]**2)))
    for name,table in (("loss_curve",metrics),("penalty_path",paths),("optimizer",history),("additions",adds),
                       ("holdout",holdouts),("parameters",params),("ownership_summary",owner_frames),("reference",focus_rows)):
        pd.DataFrame(table).to_csv(dest/f"{name}.csv",index=False)
    np.savez_compressed(dest/"fit_and_ownership.npz",reconstruction=reconstruction,
        residual=obs[None]-reconstruction,weights=weights,residual_fraction=residual,
        patch_owners=owners,segment=saved.segment,utc_ns=z["timestamp_ns"],pair=z["pair_index"])


def run_day(root,day,part):
    start=perf_counter()
    z,v,t,h,projections,paths,saved=source(day)
    dest=root/("focus" if part=="focus" else day)
    dest.mkdir()
    data=d18.Inputs(day)
    cache=patch_cache(data,v,z["radius_px"])
    ref=d18.archived(day,data,z)[0]["E1 B2 pre-gate"] if day=="20101212" else None
    source_paths=paths+[D18/day/"observations.csv",d18.RAW/day/"projections.npz",D18/"artifacts.sha256",
        Path(__file__),Path(__file__).with_name("pa_time_loss.py"),Path(d18.__file__),
        Path(__file__).with_name("pa_time_model.py"),Path(__file__).with_name("d2i_patch_assignment.py")]
    if ref is not None:
        source_paths.append(d18.E1/"pilot01/20101212/B2/owners.npy")
    previous=root/"focus" if part!="focus" and day=="20101212" else None
    for kind,y in projections.items():
        source_paths.append(D18/day/f"{kind}_parameters.csv")
        archived=pd.read_csv(source_paths[-1])
        for model in MODELS:
            for loss in LOSSES:
                run_case(dest/kind/model/loss,z,v,h,y,saved,kind,model,loss,archived,cache,ref,
                         focus=part=="focus",base=previous/kind/model/loss if previous else None)
    (dest/"configuration.json").write_text(json.dumps(dict(date=day,part=part,kmax=KMAX,
        loss_set=LOSSES,models=MODELS,checkpoint=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        primary_iterations=145,holdout_iterations=80,source_hashes={str(p):raw.sha(p) for p in source_paths},
        seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def synthetic(root):
    out=root/"synthetic"
    out.mkdir()
    pa=np.arange(0,360,3)
    h=np.linspace(0,14,29)
    def atom(a,t,w=15,ts=1.6,d=None):
        x=(pa-a+180)%360-180
        u=h-t
        spread=np.where(u<0,ts,d if d else ts)
        return np.exp(-.5*(u[:,None]/spread[:,None])**2-.5*(x[None]/w)**2)
    core=atom(113,5,17)
    internal=.65*atom(133,5.3,13)
    weak=atom(214,9,15)
    rng=np.random.default_rng(920)
    noise=np.zeros_like(core)
    noise.flat[rng.choice(core.size,30,replace=False)]=.04
    cases={"broad_internal":(core+internal,core+internal,None),
           "equal_independent":(core+weak,core,weak),
           "adjacent_independent":(core+atom(145,6),core,atom(145,6)),
           "same_PA_sequential":(core+atom(113,11),core,atom(113,11)),
           "asymmetric":(atom(110,4,ts=.65,d=3),atom(110,4,ts=.65,d=3),None),
           "diffuse":(core+.03,core,None),
           "isolated_noise":(core+noise,core,None),
           "simultaneous_same_PA_different_radius":(1.65*core,core,.65*core),
           "one_CME_two_radii":(1.65*core,core,.65*core),
           "circular":(atom(359,5),atom(359,5),None),
           "missing":(core.copy(),core,None)}
    for ratio in (.02,.05,.1,.25,.5):
        cases[f"weak_{ratio:g}"]=(core+ratio*weak,core,ratio*weak)
        cases[f"internal_weak_{ratio:g}"]=(core+internal+ratio*weak,core+internal,ratio*weak)
    rows=[]
    for label,(y,main,other) in cases.items():
        full=np.ones_like(y,bool)
        if label=="missing":
            full[10:13]=False
        for loss in LOSSES:
            for model in MODELS:
                store=[]
                for ix in d18.split(full.any(1),h):
                    parts,values,_,_=sweep(y[ix],full[ix],h[ix]-h[ix[0]],pa,model,loss,kmax=4,iterations=95)
                    for k,p in enumerate(parts):
                        maps=fields(p,h[ix]-h[ix[0]],pa,model)[0]
                        w,r=fractions(maps,y[ix],full[ix],"O2")
                        if other is not None and k:
                            mass=(w*other[ix]).sum((1,2))
                            selected=mass.argmax()
                            secondary=mass[selected]/other[ix].sum()
                            cross=(w[selected]*main[ix]).sum()/main[ix].sum()
                        else:
                            secondary=cross=np.nan
                        rows.append(dict(case=label,model=model,loss=loss,k=k,normalized_loss=values[k]/values[0],
                            residual_mass=(r*y[ix]).sum()/y[ix].sum(),secondary_capture=secondary,main_cross_capture=cross,
                            params=json.dumps(p.tolist())))
    pd.DataFrame(rows).to_csv(out/"synthetic.csv",index=False)
    np.testing.assert_array_equal(cases["one_CME_two_radii"][0],cases["simultaneous_same_PA_different_radius"][0])


def case_images(root):
    start=perf_counter()
    folder=root/"focus"
    z,v,t,h,projections,_,saved=source("20101212")
    s=int(saved.loc[saved.pair==36,"segment"].iloc[0])
    ix=np.flatnonzero(saved.segment==s)
    data=d18.Inputs("20101212")
    p36=np.flatnonzero(z["pair_index"]==36)[0]
    rd=fig.rd_image(data,p36)
    det=data.states[p36]==1
    out=root/"diagnostics"
    out.mkdir()
    tiles=[fig.panel(fig.patch_overlay(rd,det),"Original P04 | Pair036")]
    for _ in range(7):
        tiles.append(fig.panel(Image.new("RGB",(256,256),fig.BG),""))
    for loss in LOSSES:
        case=folder/"sum"/"M1"/loss
        with np.load(case/"fit_and_ownership.npz") as f:
            fit=f["reconstruction"][:,ix]
            owners=f["patch_owners"][:,p36]
        observed=projections["sum"][ix]
        scale=raw.norm(np.r_[observed.ravel(),fit.ravel()])
        absdiff=np.nanmax(abs(observed-fit[1:])) or 1.
        a,b=plt.subplots(5,8,figsize=(27,13),layout="constrained")
        params=pd.read_csv(case/"parameters.csv")
        additions=pd.read_csv(case/"additions.csv")
        for k in range(1,9):
            yfit=fit[k]
            for j,(array,title) in enumerate(((observed,f"K={k} | raw"),
                (np.maximum(observed-fit[k-1],0),"Previous positive residual"),
                (yfit,"Fit and component centers"),
                (observed-yfit,"Signed residual"),
                (np.maximum(observed-yfit,0),"Positive residual"))):
                ax=b[j,k-1]
                im=raw.time_plot(ax,t[ix],z["pa_deg"],array,scale,title,"PA [deg]" if k==1 else "",xlabel=j==4)
                if j==3:
                    im.set_cmap(plt.cm.RdBu_r.with_extremes(bad="#8b96a2"))
                    im.set_norm(TwoSlopeNorm(vcenter=0,vmin=-absdiff,vmax=absdiff))
                    if k==8: a.colorbar(im,ax=ax,shrink=.85)
                elif j==0 and k==8: a.colorbar(im,ax=ax,shrink=.85,label="RET score")
                if j==2:
                    for j0,param in enumerate(json.loads(params.loc[params.k==k,"values_json"].iloc[0])):
                        if param[2]>0:
                            ax.scatter(t[ix[0]]+param[3]/24,param[0],c="cyan",s=8)
                            ax.annotate(str(j0+1),(t[ix[0]]+param[3]/24,param[0]),color="white",fontsize=6)
                if j==1 and "peak_utc" in additions:
                    row=additions.iloc[k-1]
                    if pd.notna(row.peak_utc):
                        ax.scatter(pd.Timestamp(row.peak_utc),row.peak_pa,s=20,marker="+",c="cyan")
            tiles.append(d18.view_patch(rd,det,owners[k],3,f"{loss} | K={k}"))
        a.suptitle(f"20101212 representative segment | M1 sum {loss} | no display saturation")
        a.savefig(out/f"{loss}_incremental.png",dpi=100)
        plt.close(a)
        pars=pd.read_csv(case/"parameters.csv")
        g,ax=plt.subplots(8,8,figsize=(22,15),layout="constrained")
        for i,row in enumerate(pars.itertuples()):
            if not row.k: continue
            f=fields(np.array(json.loads(row.values_json)),h[ix]-h[ix[0]],z["pa_deg"],"M1")[0]
            for j,value in enumerate(f):
                a0=ax[i-1,j]
                a0.imshow(value.T,origin="lower",aspect="auto",cmap=raw.CMAP,norm=scale,extent=[0,h[ix[-1]]-h[ix[0]],0,360])
                a0.set_title(f"K{row.k} / Gaussian {j+1}",fontsize=9)
            for a0 in ax[i-1,row.k:]:
                a0.set_visible(False)
        g.savefig(out/f"{loss}_components.png",dpi=100)
        plt.close(g)
    fig.canvas(tiles,"M1 sum | 2010-12-12 Pair036 | O2 patch ownership",8).save(out/"Pair036_ownership_matrix.png")
    g,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for loss in LOSSES:
        case=folder/"sum"/"M1"/loss
        t0=pd.read_csv(case/"loss_curve.csv")
        for ax,key,title in zip(axes.flat,("normalized_loss","sse","relative","zero_normalized_improvement"),
                               ("Normalized loss","Original SSE","Relative improvement","Zero-normalized improvement")):
            ax.plot(t0.k,t0[key],"o-",label=loss)
            ax.set(title=title,xlabel="Requested K")
        for row in pd.read_csv(case/"penalty_path.csv").itertuples():
            axes[1,1].hlines(row.k,max(row.lambda_min,1e-7),min(row.lambda_max,1),label=None)
        axes[1,2].scatter(t0.k,t0.converged.fillna(False).astype(int)+(0.06*LOSSES.index(loss)),
                          marker="o",label=loss)
        axes[1,2].scatter(t0.k[t0.fallback],t0.fallback[t0.fallback].astype(int)*-.25,
                          marker="x",label=None)
    axes[0,0].legend()
    axes[1,1].set(xscale="log",title="Penalty path | all losses",xlabel="Lambda (display truncated at 1e-7 and 1)",ylabel="K")
    axes[1,2].set(title="Optimizer success; x = embedded fallback",xlabel="K",yticks=[-.25,0,1])
    g.savefig(out/"loss_curves.png",dpi=125)
    plt.close(g)
    (out/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def render(root,day,kind,model,loss,k):
    dest=root/day/"renders"/f"{kind}_{model}_{loss}_K{k}"
    dest.mkdir(parents=True)
    data=d18.Inputs(day)
    with np.load(root/day/kind/model/loss/"fit_and_ownership.npz") as f:
        owners=f["patch_owners"][k]
        recon=f["reconstruction"][k]
        assert np.array_equal(f["pair"],data.manifest.pair_index)
        np.testing.assert_array_equal(f["utc_ns"],data.times.to_numpy(dtype="datetime64[ns]").astype(np.int64))
    with np.load(D18/day/model/f"{kind}_O2_ownership.npz") as b:
        baseline=b["patch_owners"]
    obs=source(day)[4][kind]
    scale=float(np.nanmax(np.r_[obs.ravel(),recon.ravel()],initial=0)) or 1.
    dest_frames=dest/"frames"
    dest_frames.mkdir()
    paths=[]
    for i,pair in enumerate(data.manifest.pair_index):
        rd=fig.rd_image(data,i)
        det=data.states[i]==1
        available=np.isfinite(obs[i])
        raw_pa=np.repeat(obs[i,:,None],18,axis=1)
        fitted_pa=np.repeat(recon[i,:,None],18,axis=1)
        panels=[fig.panel(Image.fromarray(rd),"Original RD"),
                fig.panel(fig.patch_overlay(rd,det),"Original P04"),
                fig.panel(fig.polar_frame(raw_pa,available[:,None],scale),"Observed PA evidence | repeated display rows"),
                fig.panel(fig.polar_frame(fitted_pa,available[:,None],scale),"Fitted PA evidence | shared absolute scale"),
                d18.view_patch(rd,det,baseline[i],0,"D18 O2 | archived K3"),
                d18.view_patch(rd,det,owners[i],3,f"D19 O2 | {kind} {model} {loss} K={k}")]
        path=dest_frames/f"Pair{pair:03d}.png"
        fig.canvas(panels,data.header(i)+" | retrospective | independent IDs",3).save(path,compress_level=2)
        paths.append(path)
    fig.export(paths,dest,"tracking")
    with Image.open(dest/"tracking.gif") as gif,ZipFile(dest/"tracking.zip") as z:
        assert gif.n_frames==len(paths)==len(z.namelist()) and z.testzip() is None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("setup","focus","synthetic","day","diagnostics","render","assemble"))
    parser.add_argument("--date",choices=raw.DAYS)
    parser.add_argument("--run-id",default="v01")
    parser.add_argument("--projection",choices=KINDS,default="sum")
    parser.add_argument("--model",choices=MODELS,default="M1")
    parser.add_argument("--loss",choices=LOSSES,default="L0")
    parser.add_argument("--k",type=int,choices=range(9),default=3)
    args=parser.parse_args()
    root=OUT/args.run_id
    if args.stage=="setup":
        root.mkdir(parents=True)
        commit=subprocess.check_output(["git","rev-parse","ret-d18-verified^{}"],text=True).strip()
        (root/"preservation.json").write_text(json.dumps(dict(checkpoint=commit,artifact_manifest=str(D18/"artifacts.sha256"),
            artifact_count=1658),indent=2)+"\n")
    elif args.stage=="focus":
        run_day(root,"20101212","focus")
    elif args.stage=="day":
        run_day(root,args.date,"all")
    elif args.stage=="synthetic":
        synthetic(root)
    elif args.stage=="diagnostics":
        case_images(root)
    elif args.stage=="render":
        render(root,args.date,args.projection,args.model,args.loss,args.k)
    else:
        for day in raw.DAYS:
            assert (root/day/"configuration.json").is_file()
        files=sorted(f for f in root.rglob("*") if f.is_file())
        with (root/"artifacts.sha256").open("x") as out:
            for f in files:
                out.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


if __name__=="__main__":
    main()
