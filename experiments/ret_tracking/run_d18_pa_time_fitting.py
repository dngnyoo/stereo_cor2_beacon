"""D18 retrospective fitting and display on frozen D8 projections."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from PIL import Image, ImageDraw

from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, assign, patch_scores
from experiments.ret_tracking.pa_time_model import MODELS, COUNTS, fields, fit, fractions, match_stability, overlap
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs

OUT = raw.RESULTS/"ret_d18_pa_time_model_fitting"
RAW = raw.OUT/"v01"
E1 = raw.RESULTS/"ret_e1_pipeline_catalog_validation"
D13 = raw.RESULTS/"ret_d13_end_to_end_tracking/v01"
D17 = raw.RESULTS/"ret_d17_minimal_fuzzy_tracking/v01"
ATTEMPTS = dict(zip(raw.DAYS,("pilot01","matrix01","matrix02")))
DISPLAY = 3
STARTS = (0,11,29)


def split(accepted, hours):
    gap = np.r_[False,np.diff(hours)>1.5*np.median(np.diff(hours))]
    idx = np.flatnonzero(accepted)
    return np.split(idx,np.flatnonzero((np.diff(idx)>1)|gap[idx[1:]])+1) if len(idx) else []


def solve_grid(obs, hours, pa, indices, kind, folder):
    valid = np.isfinite(obs)
    clean = np.where(valid,obs,0)
    rows,starts,params = [],[],[]
    output = {m:{"maps":np.zeros((DISPLAY*len(indices),*obs.shape)),
                 "reconstructions":np.full((len(COUNTS),*obs.shape),np.nan)} for m in MODELS}
    for s,ix in enumerate(indices):
        y,v,h = clean[ix],valid[ix],hours[ix]
        h = h-h[0]
        for m in MODELS:
            for k in COUNTS:
                trials = []
                for seed in STARTS:
                    par, res = fit(y,v,h,pa,m,k,seed)
                    maps = fields(par,h,pa,m)[0]
                    sse = np.sum((maps.sum(axis=0)[v]-y[v])**2)
                    trials.append((sse,par,res,maps,seed))
                best,par,res,maps,seed = min(trials,key=lambda x:x[0])
                residual = y-maps.sum(axis=0)
                denom = max(np.sum(y[v]**2),1e-30)
                hold = v & ((pa[None,:]%8)==0)
                ph,rh = fit(y,v&~hold,h,pa,m,k,0)
                prediction = fields(ph,h,pa,m)[0].sum(axis=0)
                for loss,pp,rr,mm,ss in trials:
                    starts.append(dict(projection=kind,segment=s,model=m,k=k,seed=ss,sse=loss,
                                       shape_cosine=match_stability(maps[:,v],mm[:,v]),converged=rr.success,
                                       iterations=rr.nit,message=str(rr.message)))
                    for j,parameter in enumerate(pp):
                        params.append(dict(projection=kind,segment=s,model=m,k=k,seed=ss,
                            selected=ss==seed,component=j+1,first_frame=ix[0],last_frame=ix[-1],
                            amplitude_frames=json.dumps(ix.tolist()) if m=="M3" else "",
                            parameters=json.dumps(parameter.tolist())))
                rows.append(dict(projection=kind,segment=s,model=m,k=k,valid_cells=v.sum(),
                    n_frames=len(ix),parameters=par.size,sse=best,energy=denom,normalized_sse=best/denom,
                    under_sse=np.sum(np.maximum(residual[v],0)**2),over_sse=np.sum(np.minimum(residual[v],0)**2),
                    evidence_explained=np.minimum(y[v],maps.sum(axis=0)[v]).sum(),
                    total_evidence=y[v].sum(),max_overlap=overlap(maps[:,v]),converged=res.success,
                    heldout_sse=np.sum((prediction[hold]-y[hold])**2),heldout_energy=np.sum(y[hold]**2),
                    heldout_converged=rh.success))
                output[m]["reconstructions"][k-1,ix] = np.where(v,maps.sum(axis=0),np.nan)
                if k==DISPLAY:
                    order=np.argsort(par[:,0],kind="stable")
                    ids=np.arange(s*k,(s+1)*k)
                    output[m]["maps"][ids[:,None],ix[None,:]] = maps[order]
                    for j,component in enumerate(order):
                        output[m].setdefault("centers",[]).append((s*k+j+1,par[component,0],
                            hours[ix[0]]+par[component,3] if m!="M3" else np.nan,
                            ix[0],ix[-1]))
    for name,data in (("metrics",rows),("starts",starts),("parameters",params)):
        pd.DataFrame(data).to_csv(folder/f"{kind}_{name}.csv",index=False)
    return output


def ownership(method, models, projection, p, valid, data, radius, folder, kind, pairs, times, ref):
    sampler = PatchSampling((256,256),data.geometry.sx,data.geometry.sy,radius)
    weights,residual = fractions(models,projection,np.isfinite(projection),method)
    np.testing.assert_allclose(weights.sum(axis=0)+residual,1,atol=1e-12,rtol=0)
    owners = np.zeros(data.states.shape,np.int32)
    volume = np.zeros(p.shape,np.int32)
    frames,patches,refs = [],[],[]
    for i in range(len(p)):
        detected = data.states[i]==1
        yy,xx = np.nonzero(detected)
        ids = np.flatnonzero(weights[:,i].any(axis=1))
        w = weights[ids,i]
        alloc = np.concatenate((w,residual[i,None]))[:,:,None]*p[i]
        np.testing.assert_allclose(alloc.sum(axis=0),p[i],atol=1e-12,rtol=1e-12)
        win = alloc.argmax(axis=0)
        top = np.take_along_axis(alloc,win[None],axis=0)[0]
        tied = (alloc==top).sum(axis=0)>1
        if len(ids):
            volume[i] = np.where((win<len(ids))&~tied&(top>0),np.r_[ids+1,0][win],0)
        support = sampler.support(valid[i],data.valid[i])
        score,n = patch_scores(sampler.sample(alloc),support,yy,xx)
        owner,status,best,runner = assign(score[:-1],score[-1],n,ids+1,method=="O2")
        owners[i,yy,xx] = owner
        for j,(y,x) in enumerate(zip(yy,xx)):
            patches.append(dict(frame=i,pair=pairs[i],utc=times[i],patch_id=64*y+x,owner=owner[j],status=status[j],
                support=n[j],candidates=json.dumps((ids+1).tolist()),scores=json.dumps(score[:-1,j].tolist()),
                residual_score=score[-1,j],winner=best[j],runner_up=runner[j]))
        mass = alloc.sum(axis=(1,2))
        frames.append(dict(frame=i,pair=pairs[i],utc=times[i],detected=len(yy),assigned=np.count_nonzero(owner),
            ambiguous=np.count_nonzero(status=="tie"),mass=p[i].sum(),residual_mass=mass[-1],
            component_ids=json.dumps((ids+1).tolist()),component_mass=json.dumps(mass[:-1].tolist())))
        if ref is not None and 33<=pairs[i]<=49:
            for label,numbers in (("outer",(7,8)),("trailing",(9,)),("lower_PA",(10,))):
                patch_ref=np.isin(ref[i],numbers)
                yy0,xx0=np.nonzero(patch_ref)
                all_scores, counts=patch_scores(sampler.sample(alloc),support,yy0,xx0)
                ids0,num=np.unique(owners[i][patch_ref],return_counts=True)
                refs.append(dict(pair=pairs[i],reference=label,patches=patch_ref.sum(),
                    patch_owners=json.dumps(dict(zip(map(int,ids0),map(int,num)))),
                    model_ids=json.dumps((ids+1).tolist()),reference_sample_mass=json.dumps((all_scores@counts).tolist())))
    assert not np.any((owners>0)&(data.states!=1))
    np.savez_compressed(folder/f"{kind}_{method}_ownership.npz",patch_owners=owners,volume_owner=volume,
                       fractions=weights,residual_fraction=residual)
    for name,table in (("frame",frames),("patch",patches),("reference",refs)):
        if table:
            pd.DataFrame(table).to_csv(folder/f"{kind}_{method}_{name}.csv",index=False)
    return owners,volume


def fit_figures(folder, model, times, pa, obs, allfits):
    maps = allfits["maps"]
    fit_sum = maps.sum(axis=0)
    valid = np.isfinite(obs)
    resid = obs-fit_sum
    scale = raw.norm(np.r_[obs.ravel(),np.where(valid,fit_sum,np.nan).ravel()])
    show = [(obs,"Original"),(np.where(valid,fit_sum,np.nan),"Additive fit"),
            (np.maximum(resid,0),"Positive residual | underfit"),(np.maximum(-resid,0),"Negative residual magnitude")]
    active = [i for i in range(len(maps)) if maps[i].any()]
    if active:
        dominant = maps.sum(axis=(1,2)).argsort()[-6:][::-1]
        dominant = [i for i in dominant if i in active]
        show.extend((np.where(valid,maps[i],np.nan),f"Model {i+1}") for i in dominant)
    grid, axes = plt.subplots((len(show)+1)//2,2,figsize=(13,2.85*((len(show)+1)//2)),layout="constrained")
    for pos,(ax,(values,title)) in enumerate(zip(axes.flat,show)):
        im=raw.time_plot(ax,times,pa,values,scale,title,"PA [deg]")
        if pos==1:
            for identity,center,tc,first,last in allfits["centers"]:
                if not maps[identity-1].any():
                    continue
                if np.isfinite(tc):
                    ax.scatter(times[0]+tc/24,center,s=13,c="cyan")
                    ax.annotate(str(identity),(times[0]+tc/24,center),color="white",fontsize=7)
                else:
                    ax.hlines(center,times[first],times[last],color="cyan",linewidth=.6)
                    ax.annotate(str(identity),(times[first],center),color="white",fontsize=7)
    for ax in axes.flat[len(show):]:
        ax.set_visible(False)
    grid.colorbar(im,ax=list(axes.flat),label="Absolute projection score")
    grid.suptitle(f"{model} | K={DISPLAY} per segment | Retrospective | Largest components shown; all saved")
    grid.savefig(folder/"pa_time_model_fit.png",dpi=115)
    plt.close(grid)


def comparison_figures(folder, times, pa, projections, fits):
    for m in MODELS:
        out = folder/m
        out.mkdir()
        fit_figures(out,m,times,pa,projections["sum"],fits["sum"][m])
        grid, axes = plt.subplots(2,3,figsize=(15,6.5),layout="constrained")
        for j,kind in enumerate(("sum","max")):
            obs=projections[kind]
            pred=fits[kind][m]["maps"].sum(axis=0)
            arrays=(obs,np.where(np.isfinite(obs),pred,np.nan),obs-pred)
            scale=raw.norm(np.r_[arrays[0].ravel(),arrays[1].ravel()])
            bound=np.nanmax(np.abs(arrays[2])) or 1
            for k,(ax,v,label) in enumerate(zip(axes[j],arrays,("Raw","Fit","Signed residual"))):
                im=raw.time_plot(ax,times,pa,v,scale,f"{kind} | {label}","PA [deg]")
                if k==2:
                    im.set_cmap("coolwarm")
                    im.set_clim(-bound,bound)
                grid.colorbar(im,ax=ax,label="RET projection score")
        grid.suptitle(f"{m} | Absolute sum and max fitted independently")
        grid.savefig(out/"sum_max_comparison.png",dpi=120)
        plt.close(grid)
        metrics=pd.read_csv(folder/"sum_metrics.csv").query("model==@m").groupby("k").sum(numeric_only=True)
        grid,axes=plt.subplots(3,2,figsize=(13,9),layout="constrained")
        for k,ax in zip(COUNTS,axes.flat):
            im=raw.time_plot(ax,times,pa,fits["sum"][m]["reconstructions"][k-1],raw.norm(projections["sum"]),
                            f"K={k} per segment","PA [deg]")
        grid.colorbar(im,ax=list(axes.flat[:4]),label="PA–Time sum score")
        a,b=axes[-1]
        a.plot(metrics.index,metrics.sse/metrics.energy,"o-",label="Full-data fit")
        a.plot(metrics.index,metrics.heldout_sse/metrics.heldout_energy,"s--",label="Held-out PA")
        a.set(xlabel="Models per segment",ylabel="Normalized SSE",xticks=COUNTS)
        a.legend()
        b.plot(metrics.index,metrics.parameters,"o-")
        b.set(xlabel="Models per segment",ylabel="Total fitted parameters",xticks=COUNTS)
        grid.savefig(out/"model_count_comparison.png",dpi=120)
        plt.close(grid)


def volume_plot(path, volumes, p, hours, radius):
    f=plt.figure(figsize=(13,6),layout="constrained")
    for j,(name,volume) in enumerate(volumes.items()):
        ax=f.add_subplot(1,2,j+1,projection="3d")
        vals=p[::2,::6,::4]
        t,a,b=np.nonzero(vals>0)
        ids=volume[::2,::6,::4][t,a,b]
        color=fig.rgb(ids,3).astype(float)/255
        color[ids==0]=.5
        alpha=.08+.72*np.sqrt(vals[t,a,b]/max(p.max(),1e-30))
        ax.scatter(6*a,radius[4*b],hours[2*t],c=np.c_[color,alpha],s=2,depthshade=False)
        ax.set(xlabel="PA [deg]",ylabel="Radius [R☉]",zlabel="Hours since first UTC",
               title=f"{name} | strongest voxel allocation; gray: residual or tie")
    f.suptitle("Original radial evidence; regular display subsampling only")
    f.savefig(path,dpi=125)
    plt.close(f)


def view_patch(rd, detect, owner, scope, title):
    im=fig.panel(fig.patch_overlay(rd,detect,owner,scope=scope,fill=True),title)
    ids,n=np.unique(owner[owner>0],return_counts=True)
    ranking=np.argsort(-n)[:5]
    ImageDraw.Draw(im).text((5,264),", ".join(f"ID {ids[j]} ({n[j]})" for j in ranking) or "No assigned patches",
                            font=fig.SMALL,fill="white",stroke_width=1,stroke_fill="black")
    return im


def animations(folder,day,data,z,p,valid,fitted,owners,baselines=None):
    frames=folder/"frames"
    frames.mkdir()
    pairs=z["pair_index"]
    mesh_peak=p.max() or 1
    mpeak=fitted.sum(axis=0).max() or 1
    names=["Original RD","Original detected P04","Absolute RET","Model PA membership",
           "O1 normalized","O2 residual-aware"]
    paths=[]
    for i,pair in enumerate(pairs):
        rd=fig.rd_image(data,i)
        detect=data.states[i]==1
        tiles=[fig.panel(Image.fromarray(rd),names[0]), fig.panel(fig.patch_overlay(rd,detect),names[1])]
        if baselines is None:
            tiles.append(fig.panel(fig.polar_frame(p[i],valid[i],mesh_peak),names[2]))
            membership=np.repeat(fitted[:,i,:,None],p.shape[-1],axis=2)
            indexed=np.where(membership.max(axis=0)>0,membership.argmax(axis=0)+1,0)
            tiles.append(fig.panel(fig.polar_frame(membership.sum(axis=0),valid[i],mpeak,indexed,scope=3),names[3]))
            for key,title in zip(("O1","O2"),names[-2:]):
                tiles.append(view_patch(rd,detect,owners[key][i],3,title))
        else:
            off_rd=fig.patch_overlay(rd,baselines["E1 B2 OFF"][i],fill=False)
            tiles.append(view_patch(rd,detect,baselines["E1 B2 pre-gate"][i],0,"E1 B2 pre-gate"))
            tiles.append(fig.panel(off_rd,"E1 B2 OFF | gate-filtered patch union"))
            for j,name in enumerate(("D13-L retrospective","D13-L causal","D17 0.3 retrospective","D17 0.3 causal")):
                tiles.append(view_patch(rd,detect,baselines[name][i],j+5,name))
            for key,title in zip(("O1","O2"),names[-2:]):
                tiles.append(view_patch(rd,detect,owners[key][i],3,"D18 M1 sum K3 | "+title))
        path=frames/f"Pair{pair:03d}.png"
        fig.canvas(tiles,data.header(i)+" | D18: retrospective | independent IDs across methods",3 if baselines is None else 5).save(path,compress_level=2)
        paths.append(path)
    fig.export(paths,folder,"tracking" if baselines is None else "comparison")
    label="tracking" if baselines is None else "comparison"
    with Image.open(folder/f"{label}.gif") as gif, ZipFile(folder/f"{label}.zip") as zipf:
        assert gif.n_frames==len(pairs)==len(zipf.namelist()) and zipf.testzip() is None


def archived(day,data,z):
    e=E1/ATTEMPTS[day]/day
    paths=[e/"observation_manifest.csv",e/"B2/owners.npy",e/"B2/OFF/recovery_union.npy"]
    a=pd.read_csv(paths[0])
    np.testing.assert_array_equal(pd.to_datetime(a.end_time,utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),z["timestamp_ns"])
    results={"E1 B2 pre-gate":np.load(paths[1]),"E1 B2 OFF":np.load(paths[2])}
    for name,archive,case in (("D13-L",D13,"D13-L"),("D17 0.3",D17,"0.3")):
        for mode in ("retrospective","causal"):
            p=archive/day/case/mode/"ownership.npz"
            paths.append(p)
            with np.load(p) as f:
                np.testing.assert_array_equal(f["timestamp_ns"],z["timestamp_ns"])
                np.testing.assert_array_equal(f["detected_p04"],data.states==1)
                results[f"{name} {mode}"]=f["patch_owners"]
    return results,paths


def render_date(root,day,stage):
    start=perf_counter()
    dest=root/day
    z,valid,accepted,times,_,_,input_paths,_=raw.load(day)
    data=Inputs(day)
    p=np.where(valid,z["evidence"],0).astype(float)
    pa,radius,pairs=z["pa_deg"],z["radius_px"],z["pair_index"]
    hours=(z["timestamp_ns"]-z["timestamp_ns"][0])/3.6e12
    baseline,baseline_paths=archived(day,data,z)
    if stage=="fit":
        dest.mkdir()
        source=RAW/day/"projections.npz"
        with np.load(source) as ar:
            np.testing.assert_array_equal(ar["timestamp_ns"],z["timestamp_ns"])
            expected=raw.project(z["evidence"],valid,2)
            for key,x in zip(("sum","max","support"),expected):
                np.testing.assert_array_equal(x,ar[f"pa_time_{key}"])
            obs={key:ar[f"pa_time_{key}"] for key in ("sum","max")}
        segments=split(accepted & np.isfinite(obs["sum"]).any(axis=1),hours)
        frames=np.full(len(hours),-1)
        for i,ix in enumerate(segments):
            frames[ix]=i
        pd.DataFrame(dict(pair=pairs,utc=data.times,qc=z["qc"],segment=frames,subset=[data.subset(i) for i in range(len(pairs))])).to_csv(dest/"observations.csv",index=False)
        allfits={k:solve_grid(y,hours,pa,segments,k,dest) for k,y in obs.items()}
        comparison_figures(dest,times,pa,obs,allfits)
        for m in MODELS:
            sub=dest/m
            owners,volumes={},{}
            for kind,y in obs.items():
                maps=allfits[kind][m]["maps"]
                recon=maps.sum(axis=0)
                np.savez_compressed(sub/f"{kind}_fit.npz",components=maps,projection=y,valid_radial_support=expected[2],segment=frames,
                    reconstruction_by_count=allfits[kind][m]["reconstructions"],
                    positive_residual=np.maximum(y-recon,0),negative_residual=np.maximum(recon-y,0),
                    pair=pairs,timestamp_ns=z["timestamp_ns"],pa_deg=pa,radius_rsun=z["radius_rsun"])
                for op in ("O1","O2"):
                    own,vol=ownership(op,maps,y,p,valid,data,radius,sub,kind,pairs,data.times,
                                      baseline["E1 B2 pre-gate"] if day==raw.DAYS[0] else None)
                    owners[op],volumes[op]=own,vol
                volume_plot(sub/("model_ownership_3d.png" if kind=="sum" else "max_ownership_3d.png"),
                            volumes,p,hours,z["radius_rsun"])
        rows=[]
        for i,pair in enumerate(pairs):
            for name,model in baseline.items():
                rows.append(dict(pair=pair,utc=data.times.iloc[i],method=name,assigned=np.count_nonzero(model[i]),
                                 detected=np.count_nonzero(data.states[i]==1)))
        pd.DataFrame(rows).to_csv(dest/"baseline_frame_comparison.csv",index=False)
        module=Path(__file__)
        source_files=[module,module.with_name("pa_time_model.py"),Path(raw.__file__),
            module.with_name("d2i_patch_assignment.py"),module.with_name("region_tracking_figures.py")]
        files=input_paths+baseline_paths+source_files+[source,RAW/"artifacts.sha256"]
        (dest/"configuration.json").write_text(json.dumps(dict(source_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            projection_parity=True,starts=STARTS,counts=COUNTS,display_count=DISPLAY,
            segment_lengths=list(map(len,segments)),hashes={str(f):raw.sha(f) for f in files},
            seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")
    else:
        for m in MODELS:
            sub=dest/m
            with np.load(sub/"sum_fit.npz") as f:
                models=f["components"]
            owners={}
            for key in ("O1","O2"):
                with np.load(sub/f"sum_{key}_ownership.npz") as f:
                    owners[key]=f["patch_owners"]
            animations(sub,day,data,z,p,valid,models,owners)
            if m=="M1":
                d=dest/"baseline_comparison"
                d.mkdir()
                animations(d,day,data,z,p,valid,models,owners,baseline)
        (dest/"render_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def synthetic(root):
    out=root/"synthetic"
    out.mkdir()
    angles=np.arange(360)
    h=np.linspace(0,12,25)
    r=np.arange(36)
    def atom(pa,t,r0,w=14,rise=1.4,decay=1.4):
        x=(angles-pa+180)%360-180
        d=h-t
        return (np.exp(-.5*(d/np.where(d<0,rise,decay))**2)[:,None,None]
            * np.exp(-.5*(x/w)**2)[None,:,None]*np.exp(-.5*((r-r0)/1.7)**2)[None,None,:])
    a,b=atom(110,5,10),atom(110,5,24)
    cases={
        "one_cme_two_radii":a+.65*b,
        "independent_different_PA":a+atom(40,5,24),
        "independent_same_PA_sequential":a+atom(110,10,24),
        "independent_same_PA_simultaneous":a+.65*b,
        "one_cme_two_angular_peaks":a+.8*atom(145,5,10),
        "asymmetric":atom(110,5,14,rise=.65,decay=2.9),
        "circular_wrap":atom(358,5,15),
        "missing_observations":a+b,
        "weak_diffuse":a+.007,
    }
    results=[]
    figure, axes = plt.subplots(len(cases),4,figsize=(12,19),layout="constrained")
    for row,(name,p) in enumerate(cases.items()):
        v=np.ones_like(p,bool)
        if name=="missing_observations":
            v[10:13]=False
        y=raw.project(p,v,2)[0]
        good=np.isfinite(y)
        obs=np.where(good,y,0)
        ax=axes[row,0]
        scale=raw.norm(y)
        ax.imshow(y.T,origin="lower",aspect="auto",cmap=raw.CMAP,norm=scale)
        ax.set_title(name.replace("_"," "),fontsize=9)
        for col,m in enumerate(MODELS,1):
            for k in (1,2):
                pred=np.full_like(y,np.nan)
                for ix in split(good.any(axis=1),h):
                    par,res=fit(obs[ix],good[ix],h[ix]-h[ix[0]],angles,m,k,0)
                    pred[ix]=fields(par,h[ix]-h[ix[0]],angles,m)[0].sum(axis=0)
                results.append(dict(case=name,model=m,k=k,nSSE=np.sum((pred[good]-y[good])**2)/np.sum(y[good]**2)))
            axes[row,col].imshow(pred.T,origin="lower",aspect="auto",cmap=raw.CMAP,norm=scale)
            axes[row,col].set_title(m+" | K=2",fontsize=9)
    figure.savefig(out/"synthetic_controls.png",dpi=120)
    plt.close(figure)
    pd.DataFrame(results).to_csv(out/"synthetic_metrics.csv",index=False)
    for before, after in zip(raw.project(a+.65*b,np.ones_like(a,bool),2),
                             raw.project(cases["independent_same_PA_simultaneous"],np.ones_like(a,bool),2)):
        np.testing.assert_array_equal(before,after)
    (out/"information_loss.json").write_text(json.dumps(dict(
        identical_projection_for_different_identity_labels=True,radially_distinct_structures=True,
        note="Exactly the same evidence and reductions admit one-event and two-event interpretations."),indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("setup","fit","render","synthetic","assemble"))
    parser.add_argument("--date",choices=raw.DAYS)
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    root=OUT/args.run_id
    if args.stage=="setup":
        root.mkdir(parents=True)
        lines = (RAW/"artifacts.sha256").read_text().splitlines()
        for line in lines:
            digest, filename = line.split("  ",1)
            assert raw.sha(RAW/filename)==digest, filename
        (root/"input_verification.json").write_text(json.dumps(dict(raw_artifacts_verified=len(lines),
            checkpoint=subprocess.check_output(["git","rev-parse","ret-raw-evidence-verified^{}"],text=True).strip(),
            display="K=3 is an illustrative fixed choice, independently fitted per accepted segment",
            time_gap="Break at excluded/unavailable observations or >1.5× median UTC cadence",
            holdout="PA modulo 8 equals zero, same angular holdout for all models including M3"),indent=2)+"\n")
    elif args.stage in ("fit","render"):
        if not args.date:
            parser.error("--date is required")
        render_date(root,args.date,args.stage)
    elif args.stage=="synthetic":
        synthetic(root)
    else:
        for day in raw.DAYS:
            assert (root/day/"render_runtime.json").is_file()
        files=sorted(f for f in root.rglob("*") if f.is_file())
        with (root/"artifacts.sha256").open("x") as out:
            for f in files:
                out.write(f"{raw.sha(f)}  {f.relative_to(root)}\n")


if __name__=="__main__":
    main()
