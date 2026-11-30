"""Raw prominence sweep over archived D6-B profiles, with the original fitter."""
import argparse
import json
import resource
from time import perf_counter
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.ret_tracking import d6_angular_tracker as d6
from experiments.ret_tracking.d6m_model_selection import audit
from experiments.ret_tracking.run_d6m_angular_model_selection import BASE, OUT as D6M
from experiments.ret_tracking.run_d6_angular_gaussian_tracking import DAYS, D2I
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA, components

OUT=D6M.parent/"ret_d6n_raw_angular_peak_detection"
THRESHOLDS=np.logspace(-11,3,29)
ILLUSTRATIONS=(.01,1.,10.)
KEYS={"20101212":tuple(range(33,45))+(53,),"20240503":(100,120,121,124),"20240510":(120,134)}


def smooth_profile(profile):
    valid=np.isfinite(profile)
    numerator=gaussian_filter1d(np.where(valid,profile,0.),d6.SMOOTH_SIGMA,mode="wrap")
    denominator=gaussian_filter1d(valid.astype(float),d6.SMOOTH_SIGMA,mode="wrap")
    return np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0)


def raw_peaks(profile,smoothed,threshold=None,separation=False):
    valid=np.isfinite(profile)
    kw={}
    if threshold is not None:
        kw["prominence"]=threshold
    if separation:
        kw["distance"]=d6.MIN_SEPARATION
    ids,props=find_peaks(np.tile(np.where(valid,smoothed,-np.inf),3),**kw)
    take=(ids>=360)&(ids<720)
    return ids[take]-360,{k:v[take] for k,v in props.items()}


def eligible(profile,peaks):
    valid=np.isfinite(profile)
    return peaks[(profile[peaks]>0)&valid[(peaks-1)%360]&valid[(peaks+1)%360]]


def fit_with_seeds(profile,seeds):
    # Only supply the external peak list. angular_fit still runs its original
    # preparation, validity filter, initialization, SSE, bounds and amplitude restoration.
    with patch.object(d6,"find_peaks",return_value=(np.asarray(seeds,dtype=int)+360,{})):
        model,used,converged=d6.angular_fit(profile)
    np.testing.assert_array_equal(used,seeds)
    return model,converged


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    root=OUT/p.parse_args().run_id
    started=perf_counter()
    figures=root/"figures"
    figures.mkdir(parents=True,exist_ok=False)
    peak_rows,counts,eq,params,retention=[],[],[],[],[]
    saved={}
    distinct_fits=0
    b2={}
    for day in DAYS:
        path=BASE/day
        cache=np.load(path/"angular_profiles.npy")[:,1]
        history=pd.read_csv(path/"patch_ownership_summary.csv").query("method=='B2'").set_index("frame")
        archive=pd.read_csv(path/"angular_candidate_parameters.csv").query("method=='D6-B'")
        prior=pd.read_csv(D6M/"v02"/"peak_extraction_audit.csv").query("dataset=='real' and date==@day_number",
                    local_dict=dict(day_number=int(day))).set_index("frame")
        b2[day]=int(pd.read_csv(path/"daily_tracking_summary.csv").query("method=='B2'").observed_candidates.iloc[0])
        with np.load(D2I/"arrays"/f"{day}_diagnostic_evidence.npz") as z:
            support=z["valid"].sum(axis=2)
        details={}
        for i,profile in enumerate(cache):
            row=history.loc[i]
            pair=int(row.pair)
            meta=dict(date=day,frame=i,pair=pair,subset=row.subset,qc=row.qc,timestamp=row.timestamp)
            enabled=row.qc in ("VALID","WARMUP")
            normalized,smooth,stages,maximum=audit(profile)
            s=smooth_profile(profile)
            np.testing.assert_allclose(s,maximum*smooth,rtol=2e-12,atol=2e-12)
            expected=archive[archive.frame.eq(i)].sort_values("candidate")
            n0=stages[-1] if enabled else np.array([],dtype=int)
            np.testing.assert_array_equal(n0,expected.initial_peak)
            assert len(n0)==prior.loc[i,"valid_retained"]
            raw_eq=eligible(profile,raw_peaks(profile,s,.1*maximum,True)[0]) if enabled else n0
            equal=np.array_equal(n0,raw_eq)
            eq.append(dict(**meta,enabled=enabled,profile_maximum=maximum,effective_threshold=.1*maximum,
                n0_peaks=str(n0.tolist()),raw_dynamic_peaks=str(raw_eq.tolist()),identical=equal,
                smooth_max_abs_error=np.max(np.abs(s-maximum*smooth))))
            all_peaks,properties=raw_peaks(profile,s,(None,None))
            for pa,prom in zip(all_peaks,properties["prominences"]):
                peak_rows.append(dict(**meta,enabled=enabled,pa=int(pa),absolute_height=s[pa],raw_height=profile[pa],
                    absolute_prominence=prom,profile_maximum=maximum,relative_prominence=prom/maximum if maximum else np.nan,
                    radial_support=int(support[i,pa]),eligible=bool(len(eligible(profile,np.array([pa])))),
                    retained_n0=pa in n0))
            scenarios=[("N0",np.nan,stages[2],stages[3],n0)]
            for threshold in THRESHOLDS:
                passing=raw_peaks(profile,s,threshold)[0]
                separated=raw_peaks(profile,s,threshold,True)[0]
                ids=eligible(profile,separated) if enabled else np.array([],dtype=int)
                scenarios.append(("N1",threshold,passing,separated,ids))
            fits={}
            selected={}
            original,_,converged=d6.angular_fit(profile) if enabled else (np.empty((0,3)),[],True)
            np.testing.assert_allclose(original,expected[["amplitude","center","sigma"]],rtol=1e-8,atol=1e-8)
            fits[tuple(n0)]=(original,converged)
            for method,threshold,passing,separated,ids in scenarios:
                key=tuple(ids)
                if key not in fits:
                    fits[key]=fit_with_seeds(profile,ids) if enabled else (np.empty((0,3)),True)
                    distinct_fits+=1
                model,converged=fits[key]
                selected[method if method=="N0" else float(threshold)]=(ids,model)
                info=dict(**meta,method=method,threshold=threshold,enabled=enabled)
                counts.append(dict(**info,raw_local_maxima=len(stages[0]),smoothed_local_maxima=len(all_peaks),
                    prominence_peaks=len(passing) if enabled else 0,separation_peaks=len(separated) if enabled else 0,
                    retained_peaks=len(ids),initial_candidates=len(model),nonzero_components=int((model[:,0]>0).sum()),
                    candidate_free=len(model)==0,converged=converged))
                params.extend(dict(**info,initial_peak=int(pa),amplitude=z[0],center=z[1],sigma=z[2],
                                   converged=converged) for pa,z in zip(ids,model))
                if pair in KEYS[day]:
                    retention.extend(dict(**info,pa=int(pa),prominence=prom,retained=pa in ids,retained_n0=pa in n0)
                                     for pa,prom in zip(all_peaks,properties["prominences"]))
            details[i]=(profile,s,normalized,n0,selected)
        saved[day]=(history,details)
        print(day,"audit complete",flush=True)
    pc=pd.DataFrame(counts)
    r=pd.DataFrame(retention)
    pd.DataFrame(peak_rows).to_csv(root/"absolute_peak_statistics.csv",index=False)
    pd.DataFrame(eq).to_csv(root/"normalization_equivalence_audit.csv",index=False)
    pc.to_csv(root/"candidate_count_by_frame.csv",index=False)
    pd.DataFrame(params).to_csv(root/"gaussian_candidate_parameters.csv",index=False)
    r.to_csv(root/"representative_peak_retention.csv",index=False)
    summary=pc.query("subset=='EVALUATION'").groupby(["date","method","threshold"],dropna=False).agg(
        target_frames=("pair","size"),enabled_frames=("enabled","sum"),candidate_free_frames=("candidate_free","sum"),
        total_candidates=("initial_candidates","sum"),nonzero_components=("nonzero_components","sum"),
        raw_local_maxima=("raw_local_maxima","sum"),smoothed_local_maxima=("smoothed_local_maxima","sum"),
        prominence_peaks=("prominence_peaks","sum"),separation_peaks=("separation_peaks","sum"),
        retained_peaks=("retained_peaks","sum")).reset_index()
    summary["b2_context"]=summary.date.map(b2)
    summary["enabled_candidate_free_frames"]=summary.candidate_free_frames-(summary.target_frames-summary.enabled_frames)
    summary.to_csv(root/"daily_candidate_summary.csv",index=False)
    ref=r.query("date=='20101212' and 34<=pair<=44 and retained_n0 and method=='N1'").copy()
    # PA band is retrospective only. No threshold depends on known membership.
    ref=ref[ref.pa.between(80,130)].groupby("threshold").retained.agg(["sum","size"]).reset_index()
    ref.columns=["threshold","reference_band_retained","reference_band_n0"]
    sensitivity=summary.query("method=='N1'").merge(ref,on="threshold",how="left")
    sensitivity.to_csv(root/"prominence_threshold_sensitivity.csv",index=False)
    render(figures,saved,sensitivity,pd.DataFrame(peak_rows),pd.DataFrame(eq))
    with ZipFile(root/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as zipf:
        for f in sorted(figures.glob("*.png")):
            zipf.write(f,f.name)
    stats=dict(seconds=perf_counter()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               new_unique_fits=distinct_fits,frames=len(eq),equivalent_frames=sum(x["identical"] for x in eq))
    (root/"runtime.json").write_text(json.dumps(stats,indent=2))
    print(stats)


def render(folder,saved,sensitivity,peaks,eq):
    from matplotlib import pyplot as plt

    marks=[("N0","black"),*zip(ILLUSTRATIONS,("tab:blue","tab:green","tab:red"))]
    absolute=max(np.nanmax(item[0]) for _,details in saved.values() for item in details.values()
                 if np.isfinite(item[0]).any())
    for day,(history,details) in saved.items():
        z=np.array([t[0] for t in details.values()])
        fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,sharey=True,layout="constrained")
        for ax,(key,color) in zip(axes,marks):
            ax.imshow(z.T,origin="lower",aspect="auto",extent=(-.5,len(z)-.5,-.5,359.5),vmin=0,vmax=absolute,
                      cmap="inferno",interpolation="nearest")
            for i,entry in details.items():
                peaks_i=entry[-1][key][0]
                ax.scatter(np.full(len(peaks_i),i),peaks_i,s=5,color="cyan")
            ax.set_ylabel(f"{key} | PA")
        axes[-1].set_xlabel("Observation index, including warm-up")
        fig.suptitle(f"{day} | Common raw evidence scale")
        fig.savefig(folder/f"{day}_temporal.png",dpi=110)
        plt.close(fig)
        for i,t in details.items():
            pair=int(history.loc[i,"pair"])
            if pair not in KEYS[day]:
                continue
            p,s,n,_,selected=t
            fig,ax=plt.subplots(3,1,figsize=(11,9),sharex=True,layout="constrained")
            ax[0].plot(PA,p,label="Raw Angular Sum")
            ax[0].plot(PA,np.where(np.isfinite(p),s,np.nan),label="Raw smoothed")
            ax[0].set(ylim=(0,absolute),ylabel="Raw | shared scale")
            ax[0].legend()
            ax[1].plot(PA,np.where(np.isfinite(p),n,np.nan),color="gray",label="Frame normalized")
            for key,color in marks:
                ids,_=selected[key]
                ax[1].scatter(ids,n[ids],s=21,facecolors="none",edgecolors=color,label=str(key))
            ax[1].legend(ncol=5)
            auto=ax[2]
            auto.plot(PA,p,color="gray",lw=1,label="Observed")
            for key,color in marks:
                _,fit=selected[key]
                g=components(PA,fit)
                auto.plot(PA,g.sum(axis=0),color=color,label=f"{key} | K={len(fit)}")
                for single in g:
                    auto.plot(PA,single,color=color,alpha=.35,ls=":")
            auto.legend(ncol=5)
            auto.set(xlabel="PA (deg)",ylabel="Raw fits | local zoom")
            fig.suptitle(f"{day} Pair {pair} | {history.loc[i,'qc']}")
            fig.savefig(folder/f"{day}_Pair{pair:03}.png",dpi=100)
            plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,layout="constrained")
    for day,g in sensitivity.groupby("date"):
        axes[0].semilogx(g.threshold,g.total_candidates,label=day)
        axes[1].semilogx(g.threshold,g.enabled_candidate_free_frames,label=day)
    g=sensitivity[sensitivity.date.eq("20101212")]
    axes[2].semilogx(g.threshold,g.reference_band_retained/g.reference_band_n0,color="black")
    for a,label in zip(axes,("Candidate instances","Candidate-free enabled frames","Reference PA band retention fraction")):
        a.set_ylabel(label)
        a.grid(alpha=.25)
    axes[0].legend()
    axes[-1].set_xlabel("Absolute prominence")
    fig.savefig(folder/"threshold_sensitivity.png",dpi=125)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    bins=np.logspace(-11,3,71)
    for day,g in peaks.query("enabled and subset=='EVALUATION'").groupby("date"):
        for j,key in enumerate(("absolute_height","absolute_prominence")):
            for flag,line in ((False,":"),(True,"-")):
                values=g.loc[g.retained_n0.eq(flag),key]
                ax[0,j].hist(values[np.isfinite(values)&(values>0)],bins=bins,histtype="step",
                             linestyle=line,label=f"{day} {'N0 kept' if flag else 'rejected'}")
        q=eq.query("date==@day and enabled and subset=='EVALUATION'")
        for j,key in enumerate(("profile_maximum","effective_threshold")):
            ax[1,j].hist(q.loc[q[key]>0,key],bins=bins,histtype="step",label=day)
    for a,title in zip(ax.flat,("Absolute smoothed peak height","Absolute prominence","Frame maxima","N0 effective threshold")):
        a.set(xscale="log",title=title,ylabel="Count")
        a.legend(fontsize=7)
    fig.savefig(folder/"peak_strength_distributions.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    main()
