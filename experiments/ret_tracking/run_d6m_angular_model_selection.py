"""Assess angular model selection on frozen D6-B profiles, then replay D6 unchanged."""
import argparse
from itertools import cycle
import json
import resource
from time import perf_counter
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d6_angular_gaussian_tracking as d6
from experiments.ret_tracking.d6_angular_tracker import angular_fit, Tracker
from experiments.ret_tracking.d6m_model_selection import METHODS,TOL,audit,evaluate,partitions,select
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA,components,profiles,circular_pa_diff_deg
from experiments.ret_tracking import run_d4o_overlap_grouping as d4
from experiments.ret_tracking.run_d6_controls import CASES,signals

OUT=d6.OUT.parent/"ret_d6m_angular_model_selection"
BASE=d6.OUT/"v01"
REP={"20101212":(34,35,36,37,42,43,44),"20240503":(17,103,137),"20240510":(132,134,137)}


class Study:
    def __init__(self,root):
        self.root=root
        self.rows={k:[] for k in ("peak_extraction_audit","initial_gaussian_parameters","pairwise_model_comparisons",
                                  "optimization_diagnostics","merge_history","component_collapse_diagnostics",
                                  "final_gaussian_parameters","candidate_count_by_frame","complete_partitions",
                                  "peak_coverage","synthetic_model_selection_summary")}
        self.selected={}
        self.figures=root/"figures"
        self.figures.mkdir()
        self.examples={}

    def frame(self,meta,profile,enabled=True,example=False):
        normalized,smooth,stages,peak=audit(profile)
        initial,seeds,converged=angular_fit(profile) if enabled else (np.empty((0,3)),[],True)
        if enabled:
            np.testing.assert_array_equal(seeds,stages[-1])
        self.rows["peak_extraction_audit"].append(dict(**meta,enabled=enabled,absolute_peak=peak,
            normalized_peak=normalized.max(),raw_local_maxima=len(stages[0]),smoothed_maxima=len(stages[1]),
            prominence_peaks=len(stages[2]),distance_peaks=len(stages[3]),valid_retained=len(stages[4]) if enabled else 0,
            raw_peak_pas=str(stages[0].tolist()),smoothed_peak_pas=str(stages[1].tolist()),
            prominence_pas=str(stages[2].tolist()),distance_pas=str(stages[3].tolist()),peak_ids=str(list(seeds)),
            absolute_seed_strength=str(profile[seeds].tolist()),normalized_seed_strength=str(normalized[seeds].tolist())))
        for j,(a,mu,sigma) in enumerate(initial):
            self.rows["initial_gaussian_parameters"].append(dict(**meta,peak_id=int(seeds[j]),amplitude=a,
                                                               center=mu,sigma=sigma,converged=converged))
        valid=np.isfinite(profile)
        y=profile[valid]
        mass=float(y.sum())
        power=float(y@y)
        fitted={}
        for m in METHODS:
            model,groups,comparisons,optimization,details=select(profile,m,initial,seeds)
            model[:,0]*=peak
            if m=="M0":
                model=initial.copy()
            keep=model[:,0]>0
            for j,(z,g) in enumerate(zip(model,groups)):
                old=initial[j] if len(model)==len(initial) else np.full(3,np.nan)
                similarity=np.abs(circular_pa_diff_deg(model[:,1],z[1]))
                same=(similarity<=TOL)&(np.abs(model[:,2]-z[2])<=TOL)
                self.rows["component_collapse_diagnostics"].append(dict(**meta,method=m,peaks=str(g),zero_amplitude=not keep[j],
                    coincident=int(same.sum())>1,initial_amplitude=old[0],final_amplitude=z[0],
                    displacement_pa=float(circular_pa_diff_deg(z[1],old[1])),initial_sigma=old[2],final_sigma=z[2]))
                if keep[j] or m=="M0":
                    self.rows["final_gaussian_parameters"].append(dict(**meta,method=m,peaks=str(g),
                        amplitude=z[0],center=z[1],sigma=z[2],fit_converged=converged if m in ("M0","M1") else
                        all(v["converged"] for v in optimization if v["stage"] in ("initial_full","post_merge"))))
            if m!="M0":
                model=model[keep]
                groups=[g for g,k in zip(groups,keep) if k]
            fitted[m]=(model,groups,comparisons,details)
            for event in comparisons:
                row=dict(**meta,method=m,**event,profile_peak_scale=peak)
                divisor=peak**2 if m=="M1" else peak
                for key in ("initial","separate","merged","nested_separate","denominator"):
                    row[key+"_raw"]=row[key]*divisor
                row["delta_raw"]=(row["separate"]-row["merged"])*divisor
                row["nested_delta_raw"]=(row["nested_separate"]-row["merged"])*divisor
                self.rows["pairwise_model_comparisons"].append(row)
                self.rows["merge_history"].append({k:v for k,v in row.items() if "_params" not in k})
            self.rows["optimization_diagnostics"].extend(dict(**meta,method=m,profile_peak_scale=peak,**r) for r in optimization)
            if len(initial)==3 and enabled:
                all_partitions=partitions(profile,m,initial,seeds)
                if all_partitions:
                    scale=peak**2 if m=="M1" else peak
                    final=evaluate(y,components(PA[valid],model),m)["loss"]
                    low=min(v["loss"] for v in all_partitions)
                    self.rows["complete_partitions"].extend(dict(**meta,method=m,greedy_k=len(model),greedy_loss_raw=final,
                        best_partition=v["loss"]==low,loss_raw=v["loss"]*scale,**v) for v in all_partitions)
            models=components(PA[valid],model)
            e=evaluate(y,models,m)
            self.rows["candidate_count_by_frame"].append(dict(**meta,method=m,peaks=len(seeds),initial=len(initial),
                nonzero=int(keep.sum()),final=len(model),collapsed=int((~keep).sum()),
                accepted=sum(r["accepted"] for r in comparisons),apparent_wins=sum(r["apparent_delta"]>TOL for r in comparisons),
                normalized_sse=e["sse"]/power if power else np.nan,normalized_absolute=e["absolute"]/mass if mass else np.nan,**e))
            for seed in seeds:
                predicted=components(np.array([seed]),model)[:,0]
                self.rows["peak_coverage"].append(dict(**meta,method=m,peak_id=seed,observed=profile[seed],
                    reconstruction=predicted.sum(),largest=predicted.max(initial=0.),
                    recovery=min(1.,predicted.sum()/profile[seed])))
        if example:
            self.examples[meta["scene"]]=(profile,normalized,smooth,stages,initial,fitted)
        return {m:(z,[g[0] for g in groups],converged) for m,(z,groups,_,_) in fitted.items()}

    def real(self):
        # Evaluate the primary sequence first using the same fixed settings as the daily audit.
        for day in d6.DAYS:
            path=BASE/day
            h=pd.read_csv(path/"patch_ownership_summary.csv").query("method=='B2'").set_index("frame")
            cached=np.load(path/"angular_profiles.npy")[:,1]
            archive=pd.read_csv(path/"angular_candidate_parameters.csv").query("method=='D6-B'")
            frames=list(range(len(cached)))
            first=[i for i in frames if day=="20101212" and 33<=h.loc[i,"pair"]<=44]
            for i in [*first,*[f for f in frames if f not in first]]:
                p=cached[i]
                r=h.loc[i]
                pair=int(r.pair)
                meta=dict(dataset="real",date=day,frame=i,pair=pair,scene=f"{day}_Pair{pair:03}",subset=r.subset,qc=r.qc)
                enabled=r.qc in ("VALID","WARMUP")
                results=self.frame(meta,p,enabled,example=pair in REP[day])
                original=archive[archive.frame.eq(i)].sort_values("candidate")
                np.testing.assert_allclose(results["M0"][0],original[["amplitude","center","sigma"]],rtol=1e-8,atol=1e-8)
                np.testing.assert_array_equal(results["M0"][1],original.initial_peak)
                if enabled:
                    self.selected[day,p.tobytes()]=results
            print(day,"candidate audit complete",flush=True)

    def synthetic(self):
        radius,_,_=d4._grid()
        cases={c["id"]:c for c in [*d4.build_15_cases(),*d4.controlled_cases()]}
        labels=pd.read_csv(d4.OUT/"v02"/"fit_log.csv").query("dataset=='synthetic'").drop_duplicates("case")
        controls=[*labels[["case","category"]].itertuples(index=False,name=None),
                  ("G-S07_radial_sep_same_pa","independent")]
        for name,category in controls:
            c=cases[name]
            self.synthetic_frame(name,category,c["obs"],c["val"],radius,c["pa"])
        for ratio in (1.,.2):
            for sep in (4,20,28,96,120):
                center=[180-sep/2,180+sep/2]
                p=d4.maps([[8,center[0],65,9,4,0,0],[8*ratio,center[1],65,9,4,0,0]],radius).sum(axis=0)
                self.synthetic_frame(f"sweep_{ratio:g}_{sep:03}","independent",p,np.ones_like(p,bool),radius,center)
        for i,name in enumerate(CASES):
            trackers={m:Tracker() for m in METHODS}
            identities={m:set() for m in METHODS}
            for t in range(8):
                event=signals(i,t)
                p=sum((components(PA,[[amp,pa,10]])[0,:,None]*np.exp(-.5*((radius-r)/3)**2)[None]
                       for _,pa,r,amp in event),start=np.zeros((360,len(radius))))
                out=self.frame(dict(dataset="synthetic temporal",scene=name,frame=t,pair=t),
                               profiles(p,np.ones_like(p,bool),radius)[0][1])
                for m,(pars,_,_) in out.items():
                    ids,_=trackers[m].step(pars,1800.*t)
                    for e,pa,_,_ in event:
                        if len(ids):
                            k=int(np.argmax(components(np.array([pa]),pars)[:,0]))
                            identities[m].add((e,int(ids[k])))
            for m,pairs in identities.items():
                tracks={tid for _,tid in pairs}
                self.rows["synthetic_model_selection_summary"].append(dict(dataset="synthetic temporal",scene=name,method=m,
                    truth_ids=len({s[0] for t in range(8) for s in signals(i,t)}),tracks=len(tracks),
                    identity_collisions=sum(sum(x==tid for _,x in pairs)>1 for tid in tracks)))

    def synthetic_frame(self,name,category,p,valid,radius,centers):
        out=self.frame(dict(dataset="synthetic",scene=name,category=category),profiles(p,valid,radius)[0][1],
                       example=name in ("H-multi_peak","G-S07_radial_sep_same_pa","H-weak"))
        same=category=="same CME layout"
        for m,(pars,_,_) in out.items():
            assigned=components(np.asarray(centers),pars).argmax(axis=0) if len(pars) else []
            n=len(set(assigned))
            self.rows["synthetic_model_selection_summary"].append(dict(dataset="synthetic",scene=name,category=category,
                method=m,final=len(pars),seed_dominant_models=n,correct_consolidation=same and len(pars)==1 and n==1,
                missed_consolidation=same and len(pars)>1,false_consolidation=not same and n==1))

    def save(self):
        for name,rows in self.rows.items():
            pd.DataFrame(rows).to_csv(self.root/f"{name}.csv",index=False)
        t=pd.DataFrame(self.rows["candidate_count_by_frame"])
        (t.query("dataset=='real' and subset=='EVALUATION'").groupby(["date","method"])
          [["peaks","initial","nonzero","final","collapsed","accepted","apparent_wins"]].sum()
          .to_csv(self.root/"daily_candidate_summary.csv"))


def replay(study):
    rows=[]
    refs=[]
    tracking=study.root/"tracking"
    tracking.mkdir()
    for day in d6.DAYS:
        root=tracking/day
        root.mkdir()
        variants=cycle(METHODS)

        def lookup(profile):
            return study.selected[day,profile.tobytes()][next(variants)]

        def profile_adapter(p,v,r):
            original,support=profiles(p,v,r)
            return [original[1]]*len(METHODS),support

        with patch.multiple(d6,METHODS=METHODS,profiles=profile_adapter,angular_fit=lookup):
            d6.real(day,root)
        summary=pd.read_csv(root/"daily_tracking_summary.csv")
        rows.append(summary.assign(date=day))
        old=pd.read_csv(BASE/day/"angular_tracking_history.csv").query("method=='D6-B'")
        replayed=pd.read_csv(root/"angular_tracking_history.csv").query("method=='M0'")
        pd.testing.assert_frame_equal(replayed[["frame","track_id","state","center"]].reset_index(drop=True),
                                     old[["frame","track_id","state","center"]].reset_index(drop=True))
        for rule in d6.RULES:
            a=np.load(root/f"M0_{rule}_owners.npy",mmap_mode="r")
            b=np.load(BASE/day/f"D6-B_{rule}_owners.npy",mmap_mode="r")
            np.testing.assert_array_equal(a,b)
        if day=="20101212":
            table=pd.read_csv(root/"reference_fragmentation_diagnostics.csv")
            for (m,rule),g in table.groupby(["method","rule"]):
                for part in ("outer","trailing","combined"):
                    counts=g.outer_retained+g.trailing_retained if part=="combined" else g[f"{part}_retained"]
                    t=g.assign(retained=counts).query("retained>0")
                    top=t.sort_values(["pair","retained","track_id"],ascending=[True,False,True]).drop_duplicates("pair")
                    ids=top.sort_values("pair").track_id.to_numpy()
                    refs.append(dict(method=m,rule=rule,part=part,distinct_overlapping_ids=t.track_id.nunique(),
                        dominant_ids=len(set(ids)),dominant_switches=int(np.count_nonzero(ids[1:]!=ids[:-1])),
                        outer_retained=int(t.outer_retained.sum()),trailing_retained=int(t.trailing_retained.sum()),
                        competitor_absorbed_dominant=int(top.competitor_absorbed.sum()),
                        max_dominant_outer_leading_r_px=top.outer_leading_r_px.max()))
        print(day,"tracking and byte-identical M0 ownership verified",flush=True)
    pd.concat(rows,ignore_index=True).to_csv(study.root/"temporal_tracking_comparison.csv",index=False)
    pd.DataFrame(refs).to_csv(study.root/"reference_identity_summary.csv",index=False)


def render(study):
    from matplotlib import pyplot as plt
    for name,(p,normalized,smooth,stages,initial,selected) in study.examples.items():
        valid=np.isfinite(p)
        x=PA[valid]
        fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True,layout="constrained")
        axs[0].plot(PA,p,label="Raw sum")
        axs[0].legend()
        ax=axs[1]
        ax.plot(PA,np.where(valid,normalized,np.nan),label="Normalized")
        ax.plot(PA,np.where(valid,smooth,np.nan),label="Smoothed")
        for stage,y,c,label in ((stages[0],normalized,"gray","Raw maxima"),(stages[-1],smooth,"red","Retained peaks")):
            ax.scatter(stage,y[stage],s=12,color=c,label=label)
        ax.legend()
        fig.suptitle(name)
        fig.savefig(study.figures/f"{name}_peak_audit.png",dpi=105)
        plt.close(fig)
        fig,axes=plt.subplots(5,1,figsize=(11,10),sharex=True,sharey=True,layout="constrained")
        for ax,(m,(params,groups,_,_)) in zip(axes,selected.items()):
            gs=components(x,params)
            ax.plot(x,p[valid],color="black")
            ax.plot(x,gs.sum(axis=0),color="tab:red")
            for g,pg in zip(gs,groups):
                ax.plot(x,g,"--",lw=.8,label="/".join(map(str,pg)))
            for seed in stages[-1]:
                ax.axvline(seed,color="gray",lw=.6)
            if len(params):
                ax.legend(ncol=8,fontsize=7,loc="upper right")
            ax.set_ylabel(f"{m} K={len(params)}")
        axes[-1].set_xlabel("PA (deg)")
        fig.savefig(study.figures/f"{name}_models.png",dpi=105)
        plt.close(fig)
        details=[(m,*info) for m,(params,groups,comparisons,pair_details) in selected.items() for info in pair_details]
        if details:
            fig,axes=plt.subplots(len(details),1,figsize=(12,1.65*len(details)),sharex=True,layout="constrained",squeeze=False)
            peak=p[valid].max()
            y=p[valid]/peak
            for ax,(m,fixed,sep,merged,event) in zip(axes.flat,details):
                sg=components(x,np.vstack([fixed,sep]))
                mg=components(x,np.vstack([fixed,merged]))
                s=sg.sum(axis=0)
                reconstruction=sg.max(axis=0) if m=="M4" else s
                for g in sg:
                    ax.plot(x,g,":",color="tab:blue",lw=.6)
                ax.plot(x,y,color="black",lw=.9)
                ax.plot(x,s,color="tab:blue",lw=.9)
                ax.plot(x,mg.sum(axis=0),color="tab:red",lw=.9)
                ax.fill_between(x,reconstruction,y,where=y>reconstruction,alpha=.14,color="green")
                ax.fill_between(x,reconstruction,y,where=y<reconstruction,alpha=.14,color="orange")
                ax.fill_between(x,sg.max(axis=0),s,alpha=.12,color="purple")
                ax.set_ylabel(m)
                ax.set_title(f"{event['peaks']} | sep {event['separate']/event['denominator']:.5g} | merged "
                             f"{event['merged']/event['denominator']:.5g} | nested Δ {event['normalized_delta']:.3g}",fontsize=8)
            fig.savefig(study.figures/f"{name}_pairwise.png",dpi=100)
            plt.close(fig)
    for day in d6.DAYS:
        candidates=pd.read_csv(study.root/"candidate_count_by_frame.csv")
        t=candidates[candidates.date.eq(int(day))&candidates.dataset.eq("real")].sort_values("frame")
        h=pd.read_csv(study.root/"tracking"/day/"angular_tracking_history.csv")
        z=np.load(BASE/day/"angular_profiles.npy")[:,1]
        fig,ax=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
        ax[0].pcolormesh(np.arange(len(z)),PA,z.T,shading="nearest",cmap="gray_r")
        peak=pd.read_csv(study.root/"initial_gaussian_parameters.csv")
        peak=peak[peak.date.eq(int(day))]
        ax[0].scatter(peak.frame,peak.peak_id,s=9,marker="x",color="black",label="Detected peaks")
        for m,c in zip(METHODS,("blue","cyan","green","red","purple")):
            g=t[t.method.eq(m)]
            ax[1].plot(g.frame,g.final,label=m,color=c,alpha=.75)
            selected=h[h.method.eq(m)&h.observed]
            ax[0].scatter(selected.frame,selected.center,s=4,label=m,color=c)
        ax[0].legend(ncol=6,fontsize=7)
        ax[1].legend(ncol=5,fontsize=8)
        ax[0].set_ylabel("PA (deg)")
        ax[1].set(ylabel="Candidate count",xlabel="Archive frame")
        fig.savefig(study.figures/f"{day}_candidate_and_time.png",dpi=125)
        plt.close(fig)
    counts=pd.read_csv(study.root/"daily_candidate_summary.csv")
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    counts.pivot(index="date",columns="method",values="final").plot.bar(ax=ax)
    ax.set(ylabel="Target-day final candidate instances",xlabel="UTC date")
    fig.savefig(study.figures/"daily_candidate_counts.png",dpi=125)
    plt.close(fig)
    with ZipFile(study.root/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as z:
        for path in sorted(study.figures.glob("*.png")):
            z.write(path,path.name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    args=p.parse_args()
    start=perf_counter()
    root=OUT/args.run_id
    root.mkdir(parents=True,exist_ok=False)
    study=Study(root)
    study.real()
    study.synthetic()
    study.save()
    candidates=perf_counter()-start
    replay(study)
    tracking=perf_counter()-start-candidates
    render(study)
    result=dict(seconds=perf_counter()-start,candidate_seconds=candidates,tracking_seconds=tracking,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (root/"runtime.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
