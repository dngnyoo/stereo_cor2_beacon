"""Absolute-height admission over frozen Angular Sum, with unchanged D6 SSE."""
import argparse
import json
import resource
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from experiments.ret_tracking import run_d6n_raw_angular_peak_detection as n

OUT=n.OUT.parent/"ret_d6h_height_based_gaussian_fitting"
ARCHIVE=n.OUT/"v02"
PA=n.PA
FWHM=2*np.sqrt(2*np.log(2))
POINTS=(.01,.1,1.,3.,10.,30.,100.)
THRESHOLDS=np.unique(np.r_[np.logspace(-11,3,29),POINTS])


def height_peaks(p,smoothed,threshold,distance=False):
    kwargs={"height":threshold}
    if distance:
        kwargs["distance"]=n.d6.MIN_SEPARATION
    ids=find_peaks(np.tile(np.where(np.isfinite(p),smoothed,-np.inf),3),**kwargs)[0]-360
    return ids[(ids>=0)&(ids<360)]


def fit_metrics(p,z):
    v=np.isfinite(p)
    y=p[v]
    if not len(y):
        return np.nan,np.nan
    r=y-n.components(PA[v],z).sum(axis=0)
    power=y@y
    mass=y.sum()
    return (float(r@r/power) if power else np.nan,float(np.abs(r).sum()/mass) if mass else np.nan)


def run(folder):
    started=perf_counter()
    figs=folder/"figures"
    figs.mkdir(parents=True,exist_ok=False)
    peaks=pd.read_csv(ARCHIVE/"absolute_peak_statistics.csv")
    old_counts=pd.read_csv(ARCHIVE/"candidate_count_by_frame.csv")
    old_params=pd.read_csv(ARCHIVE/"gaussian_candidate_parameters.csv")
    old_retention=pd.read_csv(ARCHIVE/"representative_peak_retention.csv")
    old_sensitivity=pd.read_csv(ARCHIVE/"prominence_threshold_sensitivity.csv")
    archive_reference=old_retention.query(
        "date==20101212 and 34<=pair<=44 and method=='N0' and retained and 80<=pa<=130")
    refkeys=set(zip(archive_reference.frame,archive_reference.pa))
    assert len(refkeys)==13
    counts,params,metrics,retention,comparisons=[],[],[],[],[]
    details={}
    new_fits=0
    quintiles=[0,.05,.25,.5,.75,.95,.99,1]
    statistics=[]
    for day,group in peaks.query("subset=='EVALUATION' and enabled and absolute_height>0").groupby("date"):
        for field,values in (("height",group.absolute_height),("unsmoothed_frame_max",group.drop_duplicates("frame").profile_maximum),
                             ("smoothed_peak_max_by_frame",group.groupby("frame").absolute_height.max()),
                             ("radial_support",group.radial_support)):
            statistics.append(dict(date=day,metric=field,count=len(values),
                **{f"p{int(q*100):02}":values.quantile(q) for q in quintiles}))
    pd.DataFrame(statistics).to_csv(folder/"absolute_height_statistics.csv",index=False)
    for day in n.DAYS:
        date=int(day)
        saved=np.load(n.BASE/day/"angular_profiles.npy")[:,1]
        prior_stats=peaks[peaks.date.eq(date)].groupby("frame")
        old=old_counts[old_counts.date.eq(date)].groupby("frame")
        models=old_params[old_params.date.eq(date)].groupby("frame")
        plots={}
        for i,p in enumerate(saved):
            historic=old.get_group(i)
            meta=historic.iloc[0][["date","frame","pair","subset","qc","timestamp","enabled"]].to_dict()
            pair=meta["pair"]
            enabled=meta["enabled"]
            s=n.smooth_profile(p)
            selected={}
            memo={}
            historic_models={}
            if i in models.groups:
                for (method,t),g in models.get_group(i).groupby(["method","threshold"],dropna=False):
                    key=tuple(g.initial_peak)
                    memo[key]=(g[["amplitude","center","sigma"]].to_numpy(),bool(g.converged.iloc[0]),"D6-N archive")
                    historic_models[method,None if method=="N0" else t]=key
            baseline=pd.DataFrame() if i not in prior_stats.groups else prior_stats.get_group(i)
            for entry in historic.itertuples():
                kind="H0" if entry.method=="N0" else "H1"
                t=None if kind=="H0" else entry.threshold
                key=historic_models.get((entry.method,t),())
                z,success,source=memo.get(key,(np.empty((0,3)),True,"D6-N archive"))
                comparison=dict(**meta,method=kind,threshold=t)
                counts.append(dict(**comparison,raw_local_maxima=entry.raw_local_maxima,smoothed_local_maxima=entry.smoothed_local_maxima,
                    height_pass=np.nan,prominence_pass=entry.prominence_peaks,separation_pass=entry.separation_peaks,
                    retained=entry.retained_peaks,initial=entry.initial_candidates,nonzero=entry.nonzero_components,
                    candidate_free=entry.candidate_free))
                add_metrics(metrics,params,comparison,p,s,key,z,success,source)
                selected[kind,t]=(key,z)
            for t in THRESHOLDS:
                passing=height_peaks(p,s,t)
                separated=height_peaks(p,s,t,True)
                key=tuple(n.eligible(p,separated)) if enabled else ()
                if key not in memo:
                    fitted,success=n.fit_with_seeds(p,key)
                    memo[key]=(fitted,success,"new D6 fit" if key else "empty")
                    new_fits+=bool(key)
                z,success,source=memo[key]
                comparison=dict(**meta,method="H2",threshold=t)
                original=historic.iloc[0]
                counts.append(dict(**comparison,raw_local_maxima=original.raw_local_maxima,smoothed_local_maxima=original.smoothed_local_maxima,
                    height_pass=len(passing) if enabled else 0,prominence_pass=np.nan,separation_pass=len(separated) if enabled else 0,
                    retained=len(key),initial=len(z),nonzero=int((z[:,0]>0).sum()),candidate_free=not len(key)))
                add_metrics(metrics,params,comparison,p,s,key,z,success,source)
                selected["H2",t]=(key,z)
            if len(baseline):
                for row in baseline.itertuples():
                    if enabled and meta["subset"]=="EVALUATION":
                        for t in (1.,10.,100.):
                            comparisons.append(dict(**meta,pa=row.pa,threshold=t,absolute_height=row.absolute_height,
                                raw_height=row.raw_height,absolute_prominence=row.absolute_prominence,radial_support=row.radial_support,
                                high_height=row.absolute_height>=t,high_prominence=row.absolute_prominence>=t,
                                H0=row.retained_n0,H1=row.pa in selected["H1",t][0],H2=row.pa in selected["H2",t][0]))
                    if pair in n.KEYS[day]:
                        for (method,t),(key,_) in selected.items():
                            retention.append(dict(**meta,method=method,threshold=t,pa=row.pa,
                                absolute_height=row.absolute_height,raw_height=row.raw_height,prominence=row.absolute_prominence,
                                retained=row.pa in key,reference=date==20101212 and (i,row.pa) in refkeys))
            plots[i]=(pair,p,s,baseline,selected)
        details[date]=plots
        print(day,"complete",flush=True)
    d=pd.DataFrame(counts)
    r=pd.DataFrame(retention)
    for name,table in (("candidate_count_by_frame",d),("gaussian_candidate_parameters",pd.DataFrame(params)),
                       ("gaussian_fit_metrics",pd.DataFrame(metrics)),("representative_peak_retention",r),
                       ("height_prominence_comparison",pd.DataFrame(comparisons))):
        table.to_csv(folder/f"{name}.csv",index=False)
    daily=d.query("subset=='EVALUATION'").assign(enabled_empty=lambda x:x.enabled & x.candidate_free).groupby(
        ["date","method","threshold"],dropna=False).agg(
        candidates=("retained","sum"),enabled_frames=("enabled","sum"),candidate_free=("candidate_free","sum"),
        enabled_candidate_free=("enabled_empty","sum"),nonzero=("nonzero","sum"),
        raw_local_maxima=("raw_local_maxima","sum"),smoothed_local_maxima=("smoothed_local_maxima","sum"),
        height_pass=("height_pass",lambda x:x.sum(min_count=1)),separation_pass=("separation_pass","sum")).reset_index()
    daily.to_csv(folder/"daily_candidate_summary.csv",index=False)
    refs=r[r.reference].groupby(["method","threshold"],dropna=False).retained.sum().rename("ref_retained").reset_index()
    sensitivity=daily.merge(refs,on=["method","threshold"])
    sensitivity.to_csv(folder/"height_threshold_sensitivity.csv",index=False)
    np.testing.assert_array_equal(daily.query("method=='H0'").candidates,[126,223,195])
    render(figs,details,sensitivity,pd.DataFrame(comparisons))
    with ZipFile(folder/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as z:
        for path in sorted(figs.glob("*.png")):
            z.write(path,path.name)
    runtime=dict(seconds=perf_counter()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 thresholds=len(THRESHOLDS),new_nonempty_fits=new_fits,frames=sum(map(len,details.values())))
    (folder/"runtime.json").write_text(json.dumps(runtime,indent=2))
    print(runtime)


def add_metrics(metrics,params,meta,p,s,peaks,z,success,source):
    maximum=float(np.nanmax(p)) if np.isfinite(p).any() else 0.
    ratio=z[:,0]/maximum if maximum else z[:,0]
    # Wrapped centers do not preserve original optimizer coordinates. Report amplitude/width proximity only.
    flags=np.column_stack([np.isclose(ratio,0,rtol=0,atol=1e-8),np.isclose(ratio,2,rtol=0,atol=1e-8),
                           np.isclose(z[:,2],1.5,rtol=0,atol=1e-8),np.isclose(z[:,2],120,rtol=0,atol=1e-8)])
    sse,absolute=fit_metrics(p,z)
    metrics.append(dict(**meta,normalized_sse=sse,normalized_absolute=absolute,converged=success,
                        bound_proximity=int(flags.sum()),components=len(z),source=source))
    params.extend(dict(**meta,initial_peak=int(pa),smoothed_height=s[pa],raw_height=p[pa],
        amplitude=a,center=mu,sigma=sig,fwhm=FWHM*sig,bound_proximity=int(b.sum()),converged=success,source=source)
        for pa,(a,mu,sig),b in zip(peaks,z,flags))


def render(folder,details,sensitivity,comparisons):
    from matplotlib import pyplot as plt

    vmax=max(np.nanmax(s) for frames in details.values() for _,p,s,_,_ in frames.values())
    for date,frames in details.items():
        for i,(pair,p,s,prior,choices) in frames.items():
            if pair not in n.KEYS[str(date)]:
                continue
            fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,layout="constrained")
            for ax,t in zip(axes[0],(1.,10.)):
                ids,_=choices["H2",t]
                ax.plot(PA,p,color="gray",label="Raw")
                ax.plot(PA,np.where(np.isfinite(p),s,np.nan),color="black",label="Smoothed")
                ax.axhline(t,color="tab:red",ls=":",label=f"Hmin {t:g}")
                if len(prior):
                    rejected=prior[~prior.pa.isin(ids)]
                    ax.scatter(rejected.pa,rejected.absolute_height,s=12,marker="x",color="tab:gray",label="Rejected")
                ax.scatter(ids,s[list(ids)],s=14,color="tab:blue",label="Retained")
                ax.legend(fontsize=7,ncol=3)
            for ax,(method,t) in zip(axes[1],(("H0",None),("H2",10.))):
                ids,z=choices[method,t]
                g=n.components(PA,z)
                ax.plot(PA,p,color="black",label="Raw")
                ax.plot(PA,g.sum(axis=0),color="tab:red",label=f"{method}, K={len(z)}")
                for model in g:
                    ax.plot(PA,model,":",color="tab:blue",lw=.6)
                for pa in ids:
                    ax.axvline(pa,ls="--",color="gray",lw=.6)
                ax.set_xlabel("PA (deg)")
                ax.legend(fontsize=8)
            fig.suptitle(f"{date} Pair {pair}")
            fig.savefig(folder/f"{date}_Pair{pair:03}.png",dpi=105)
            plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,sharey=True,layout="constrained")
        evidence=np.array([r[1] for r in frames.values()])
        for ax,setting in zip(axes,(("H0",None),("H1",10.),("H2",10.))):
            ax.imshow(evidence.T,origin="lower",aspect="auto",extent=(-.5,len(frames)-.5,-.5,359.5),
                      cmap="inferno",vmin=0,vmax=vmax)
            for i,(_,_,_,_,choices) in frames.items():
                ids,z=choices[setting]
                ax.scatter(np.full(len(ids),i),ids,s=7,color="cyan")
                ax.scatter(np.full(len(z),i),z[:,1],s=6,color="white",marker="x")
            ax.set_ylabel(f"{setting[0]} | PA")
        axes[-1].set_xlabel("Archive frame (incl. warm-up)")
        fig.suptitle(f"{date} | Peak dots, fitted-center crosses")
        fig.savefig(folder/f"{date}_temporal.png",dpi=105)
        plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(10,9),sharex=True,layout="constrained")
    for (date,method),g in sensitivity.query("method!='H0'").groupby(["date","method"]):
        c={20101212:"tab:blue",20240503:"tab:orange",20240510:"tab:green"}[date]
        for ax,key in zip(axs[:2],("candidates","enabled_candidate_free")):
            ax.semilogx(g.threshold,g[key],label=f"{date} {method}",color=c,ls="-" if method=="H2" else "--")
        if date==20101212:
            axs[2].semilogx(g.threshold,g.ref_retained,label=method)
    for row in sensitivity.query("method=='H0'").itertuples():
        axs[0].axhline(row.candidates,ls=":",alpha=.65,
                       color={20101212:"tab:blue",20240503:"tab:orange",20240510:"tab:green"}[row.date],
                       label=f"{row.date} H0")
    for ax,label in zip(axs,("Candidate instances","QC-enabled candidate-free frames","Reference peaks kept / 13")):
        ax.set_ylabel(label)
        ax.legend(fontsize=7,ncol=3)
    axs[-1].set_xlabel("Absolute threshold (height for H2, prominence for H1)")
    fig.savefig(folder/"threshold_sensitivity.png",dpi=125)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True,layout="constrained")
    for ax,(date,g) in zip(axes,comparisons.query("threshold==10 and absolute_prominence>0 and absolute_height>0").groupby("date")):
        groups=np.select([g.H1&g.H2,g.H2&~g.H1,g.H1&~g.H2],["both","height only","prominence only"],default="neither")
        for label,h in g.groupby(groups):
            ax.scatter(h.absolute_height,h.absolute_prominence,s=8,alpha=.6,label=label)
        ax.axhline(10,color="gray",ls=":")
        ax.axvline(10,color="gray",ls=":")
        ax.set(xscale="log",yscale="log",title=str(date),xlabel="Smoothed absolute height")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Absolute prominence")
    fig.savefig(folder/"height_vs_prominence.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    run(OUT/parser.parse_args().run_id)
