"""Fit circular angular profiles on saved RET projections."""
import argparse
from itertools import combinations
import json
import resource
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from experiments.ret_tracking import run_d4o_overlap_grouping as prior
from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg, compute_d2_projections

OUT=prior.OUT.parent/"ret_d5_angular_profile_fitting"
PA=np.arange(360)
FWHM=2*np.sqrt(2*np.log(2))


def profiles(p,valid,radius):
    # The singleton axis represents the already reduced v>0 maximum. Only a_max is consumed.
    canonical=compute_d2_projections(p[...,None],valid[...,None],valid,np.array([1.]),radius)["a_max"]
    support=valid.sum(axis=1)
    summed=np.where(support,np.where(valid,p,0.).sum(axis=1,dtype=float),np.nan)
    np.testing.assert_array_equal(canonical,np.where(support,np.max(np.where(valid,p,0.),axis=1),np.nan).astype(np.float32))
    return (canonical,summed),support


def peaks(y):
    data=np.where(np.isfinite(y),y,-np.inf)
    found=find_peaks(np.tile(data,3))[0]-360
    found=found[(found>=0)&(found<360)]
    return found[(y[found]>0)&np.isfinite(y[(found-1)%360])&np.isfinite(y[(found+1)%360])]


def components(x, params):
    a,mu,s=np.asarray(params).reshape(-1,3).T
    delta=circular_pa_diff_deg(x[None,:],mu[:,None])
    return a[:,None]*np.exp(-.5*(delta/s[:,None])**2)


def fits(y, candidates):
    valid=np.isfinite(y)
    x,p=PA[valid],y[valid].astype(float)
    top=p.max(initial=0.)
    if not top:
        return
    # Amplitude scaling leaves the SSE minimizer unchanged and keeps the
    # convergence criteria meaningful for dim frames.
    p=p/top
    mode=int(x[np.argmax(p)])
    vector=p@np.exp(1j*np.deg2rad(x))
    centroid=float(np.angle(vector,deg=True)%360)
    original=sorted(np.unique([mode,*candidates]),key=lambda i:y[int(i)%360],reverse=True)[:5]
    # All starts depend on the profile, including in the reference-conditioned diagnostic.
    previous=None
    for n in (1,2,3):
        centers=[tuple(c) for c in combinations(original,n)]
        centers.extend([tuple((mode+np.arange(n)*360/n)%360),
                        tuple((centroid+(np.arange(n)-(n-1)/2)*22)%360)])
        lo=np.tile([0,-180,1.5],n)
        hi=np.tile([2,540,120],n)
        starts=[np.column_stack([np.full(n,1./n),mu,np.full(n,22.)]).ravel() for mu in centers]
        if previous is not None:
            starts.append(np.r_[previous,0.,mode,22.])
        best=None
        for init in starts:
            result=least_squares(lambda z:components(x,z).sum(axis=0)-p,np.clip(init,lo,hi),
                                 bounds=(lo,hi),x_scale="jac",max_nfev=250,
                                 ftol=1e-8,xtol=1e-8,gtol=1e-8)
            if best is None or result.cost<best.cost:
                best=result
        previous=best.x
        params=best.x.reshape(n,3).copy()
        params[:,0]*=top
        params[:,1]%=360
        yield n,params,best.success,best.active_mask.reshape(n,3),len(starts),best.nfev


def draw_projection(path,title,p,valid,radius,pairs,seeds):
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(12,8),sharex=True,layout="constrained")
    im=ax[0].pcolormesh(PA,radius,np.where(valid,p,np.nan).T,shading="nearest",cmap="inferno")
    fig.colorbar(im,ax=ax[0],label="RET evidence")
    ax[0].set_ylabel("Radius (px)")
    for k,y in enumerate(pairs):
        ax[k+1].plot(PA,y,color="black")
        ax[k+1].set_ylabel(("P0 max","P1 sum")[k])
    for tid,pa,r in seeds:
        if np.isfinite(r):
            ax[0].scatter(pa,r,marker="x",color="cyan")
            ax[0].annotate(str(tid),(pa,r),color="white")
        else:
            ax[0].axvline(pa,color="white",alpha=.6,lw=.7,ls="--")
            ax[0].text(pa,.98,tid,transform=ax[0].get_xaxis_transform(),va="top",rotation=90,color="white",fontsize=7)
        for panel in ax[1:]:
            panel.axvline(pa,ls=":",color="tab:blue",alpha=.6)
    ax[-1].set_xlabel("PA (deg)")
    fig.suptitle(title)
    fig.savefig(path,dpi=105)
    plt.close(fig)


def draw_fits(path,title,plots,seeds):
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,6),sharex=True,sharey="row",layout="constrained")
    for j,(y,series) in enumerate(plots):
        for ax,(params,pred,sse) in zip(axes[j],series):
            ax.plot(PA,y,color="black",lw=1,label="Observed")
            masked=np.where(np.isfinite(y),pred,np.nan)
            ax.plot(PA,masked.sum(axis=0),color="tab:red",label="Additive fit")
            if len(params)>1:
                for g in masked:
                    ax.plot(PA,g,ls=":",lw=.8)
            for _,pa,_ in seeds:
                ax.axvline(pa,color="gray",alpha=.35,lw=.7)
            ax.set_title(f"P{j} / K={len(params)} | nSSE {sse:.3f}\nσ "+", ".join(f"{s:.1f}°" for s in params[:,2]))
    axes[0,0].legend(fontsize=7)
    fig.supxlabel("PA (deg)")
    fig.suptitle(title)
    fig.savefig(path,dpi=105)
    plt.close(fig)


def run(folder):
    from matplotlib import pyplot as plt
    start=perf_counter()
    figures=folder/"figures"
    figures.mkdir(parents=True,exist_ok=False)
    measures,parameters,profile_rows,coverage,missing=[],[],[],[],[]
    temporal={}
    def case(name,dataset,scene,pair,category,p,valid,radius,seeds,timestamp=""):
        meta=dict(case=name,dataset=dataset,scene=scene,pair=pair,category=category,timestamp=timestamp)
        observed,support=profiles(p,valid,radius)
        plots=[]
        for j,y in enumerate(observed):
            modelmeta=dict(**meta,profile=f"P{j}")
            pk=peaks(y)
            profile_rows.extend(dict(**modelmeta,pa=int(x),evidence=value,radial_support=int(n),local_max=int(x) in pk)
                                for x,value,n in zip(PA,y,support))
            series=[]
            single=None
            for n,pars,success,bound,starts,nfev in fits(y,pk):
                valid_pa=np.isfinite(y)
                prediction=components(PA,pars)
                residual=y[valid_pa]-prediction.sum(axis=0)[valid_pa]
                power=float(np.dot(y[valid_pa].astype(float),y[valid_pa]))
                mass=float(y[valid_pa].sum(dtype=float))
                sse=float(residual@residual)/power
                if single is None:
                    single=sse
                    if dataset=="real":
                        temporal.setdefault((scene,j),{})[pair]=(y,pars[0],seeds,timestamp)
                row=dict(**modelmeta,k=n)
                measures.append(dict(**row,local_maxima=len(pk),normalized_sse=sse,
                    normalized_absolute_error=np.abs(residual).sum()/mass,sse_gain_vs_one=single-sse,
                    explained_mass=mass-np.maximum(residual,0).sum(),
                    unexplained_mass=np.maximum(residual,0).sum(),excess_mass=np.maximum(-residual,0).sum(),
                    bound_hits=int(np.count_nonzero(bound)),converged=success,starts=starts,winner_nfev=nfev))
                for i,(amp,mu,sig) in enumerate(pars):
                    parameters.append(dict(**row,component=i,amplitude=amp,center_pa=mu,sigma=sig,
                                           fwhm=FWHM*sig,active_bounds=json.dumps(bound[i].tolist())))
                for tid,pa,r in seeds:
                    v=components(np.array([pa]),pars)[:,0]
                    index=int(round(pa))%360
                    coverage.append(dict(**row,seed=tid,seed_pa=pa,seed_r=r,value=float(v.sum()),
                        component_values=json.dumps(v.tolist()),observed_pa=y[index],radial_support=int(support[index]),
                        single_fraction_peak=float(v[0]/pars[0,0]) if n==1 and pars[0,0]>0 else np.nan,
                        inside_any_fwhm=bool(np.any(np.abs(circular_pa_diff_deg(pa,pars[:,1]))<=FWHM*pars[:,2]/2))))
                series.append((pars,prediction,sse))
            plots.append((y,series))
        if pair==36 or dataset=="synthetic":
            draw_projection(figures/f"{name}_{scene}_projection.png",f"{name} | {scene}",p,valid,radius,observed,seeds)
            draw_fits(figures/f"{name}_{scene}_fits.png",f"{name} | {scene}",plots,seeds)

    day="20101212"
    directory=prior.D2J/day
    fit_archive=pd.read_csv(prior.D2I/"tables"/f"{day}_fits.csv.gz")
    tracks=pd.read_csv(prior.D2I/"tables"/f"{day}_tracks.csv.gz").query("method=='I3' and observed")
    with np.load(directory/"display.npz") as dat:
        radius=dat["radius"]
        evidence=dat["maps"][:,0]
        vmask=dat["valid"]
        frames=list(dat["indices"])
    saved=pd.read_csv(directory/"frames.csv.gz")
    for pair in [36,33,34,35,*range(37,45)]:
        sample=saved[saved.pair.eq(pair)].iloc[0]
        i=int(sample.frame)
        slot=frames.index(i)
        valid=vmask[slot]
        p=np.where(valid,evidence[slot],0.).astype(float)
        rows=fit_archive[fit_archive.pair.eq(pair)].sort_values("candidate")
        seeds=list(rows[["seed_pa","seed_r_px"]].itertuples(index=False,name=None))
        ids=rows.track_id.tolist()
        annotated=[(f"T{tid}",*seed) for tid,seed in zip(ids,seeds)]
        cpas=tracks[tracks.pair.eq(pair)].set_index("track_id").cpa_d2_deg
        annotated += [(f"T{tid} CPA",float(cpas.loc[tid]),np.nan) for tid in ids if tid in cpas.index]
        case(f"Pair{pair}","real","unrestricted",pair,"unrestricted",p,valid,radius,annotated,sample.timestamp)
        ref=[j for j,t in enumerate(ids) if t in (7,8,9)]
        if not ref:
            missing.append(dict(pair=pair,scene="reference",reason="No observed T7/T8/T9 seed"))
            continue
        neighbor=[j for j in range(len(ids)) if j not in ref]
        competitor=prior.maps([json.loads(rows.params.iloc[j]) for j in neighbor],radius).sum(axis=0) if neighbor else 0.
        domain=prior.fit_domains(seeds,ref,valid,radius)[1][prior.BASE]
        case(f"Pair{pair}","real","reference",pair,"working same CME",np.maximum(p-competitor,0),
             domain,radius,annotated,sample.timestamp)
    cids={c["id"]:c for c in [*prior.build_15_cases(),*prior.controlled_cases()]}
    baseline=pd.read_csv(prior.OUT/"v02"/"fit_log.csv").query("dataset=='synthetic'").drop_duplicates("case")
    for name,category in [*baseline[["case","category"]].itertuples(index=False,name=None),
                          ("G-S07_radial_sep_same_pa","independent radial negative control")]:
        c=cids[name]
        radius,_,_=prior._grid()
        case(name,"synthetic","full",0,category,c["obs"],c["val"],radius,
             [(f"S{j+1}",pa,r) for j,(pa,r) in enumerate(zip(c["pa"],c["r"]))])
    plot_temporal(figures,temporal)
    metrics=pd.DataFrame(measures)
    params=pd.DataFrame(parameters)
    metrics.to_csv(folder/"gaussian_fit_metrics.csv",index=False)
    params.to_csv(folder/"gaussian_fit_parameters.csv",index=False)
    pd.DataFrame(profile_rows).to_csv(folder/"angular_profiles.csv",index=False)
    pd.DataFrame(coverage).to_csv(folder/"seed_angular_coverage.csv",index=False)
    metrics.query("dataset=='synthetic'").to_csv(folder/"synthetic_summary.csv",index=False)
    metrics.query("dataset=='real' and k==1").merge(params.query("dataset=='real' and k==1"),
        on=["case","dataset","scene","pair","category","timestamp","profile","k"]).sort_values(
        ["scene","profile","pair"]).to_csv(folder/"temporal_summary.csv",index=False)
    pd.DataFrame(missing).to_csv(folder/"unavailable.csv",index=False)
    with ZipFile(folder/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as archive:
        for png in sorted(figures.glob("*.png")):
            archive.write(png,png.name)
    (folder/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,models=len(metrics)),indent=2))


def plot_temporal(figures,temporal):
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,layout="constrained")
    for (scene,j),data in temporal.items():
        ax=axes[0 if scene=="unrestricted" else 1,j]
        seq=range(33,45)
        y=np.array([data[i][0] if i in data else np.full(360,np.nan) for i in seq])
        ax.pcolormesh(PA,list(seq),y,shading="nearest",cmap="inferno")
        points=sorted(data)
        params=np.array([data[i][1] for i in points])
        center=params[:,1]
        for v,style in ((center,"-"),((center+FWHM*params[:,2]/2)%360,"--"),
                        ((center-FWHM*params[:,2]/2)%360,"--")):
            v=v.copy()
            v[1:][np.abs(np.diff(v))>180]=np.nan
            ax.plot(v,points,color="cyan",ls=style)
        for i in points:
            seeds=[pa for label,pa,_ in data[i][2] if "CPA" not in label]
            ax.scatter(seeds,[i]*len(seeds),s=8,c="white")
        ticks=list(seq)[::2]
        clock=temporal["unrestricted",j]
        ax.set(title=f"{scene} | P{j}",xlabel="PA (deg)",ylabel="Pair / UTC",
               yticks=ticks,yticklabels=[f"{i} / {pd.Timestamp(clock[i][3]):%H:%M}" if i in clock else str(i) for i in ticks])
    fig.savefig(figures/"Pairs33-44_temporal.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    run(OUT/parser.parse_args().run_id)
