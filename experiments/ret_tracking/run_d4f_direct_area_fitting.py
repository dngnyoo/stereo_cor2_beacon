"""Pairwise and common-scene H2 area fitting on the frozen D4 cases."""
import argparse
import json
import resource
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d4a_area_grouping as a
from experiments.ret_tracking import run_d4o_overlap_grouping as o
from experiments.ret_tracking.d2h_curved_gaussian import circular_pa_diff_deg, centerline, loss, peak_regions
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, footprint_geometry
from experiments.ret_tracking.d2j_whole_cme_h2 import fit_layout, patch_ownership
from experiments.ret_tracking.d4f_area_optimizer import optimize, setup

OUT=o.OUT.parent/"ret_d4_direct_area_fitting"
METHODS=("F0","F1","F2","F3","F4")
METRICS=("F0","F1","F2","D","F3","F4")


class Experiment(a.Replay):
    def __init__(self,folder):
        super().__init__(folder)
        self.rows={k:[] for k in ("direct_fit_parameters","optimization_diagnostics","cross_evaluation_matrix",
                                   "pairwise_grouping_results","three_seed_partition_results",
                                   "seed_coverage_diagnostics","patch_ownership_diagnostics","component_degeneracy_diagnostics")}
        self.figcases={}

    def case(self,meta,obs,valid,radius,seeds,labels,first,second,archived=None,
             saved=None,patch_context=None,truth=None,render=False):
        if meta["dataset"]=="sweep" and meta["separation_deg"] not in (4,20,28,96,120):
            return
        reference=sorted(first+second)
        _,domains=o.fit_domains(seeds,reference,valid,radius)
        frozen=[i for i in range(len(seeds)) if i not in reference]
        competitors=archived[frozen] if frozen else np.zeros((0,*obs.shape))
        target=np.maximum(obs-competitors.sum(axis=0),0)
        domain=domains[o.BASE]
        table=self.fits[self.fits.case.eq(meta["case"])]
        predictions={}
        scores={}
        for h,layout in (("separate",[first,second]),("merged",[reference])):
            warm=table[table.hypothesis.eq(h)][list(o.PARAMETERS)].to_numpy()
            scores[h],predictions[h]=self.hypothesis(meta,h,layout,warm,target,domain,radius,seeds,labels,
                                                     truth,obs,valid,competitors,frozen,patch_context)
        expected=self.saved.loc[(meta["case"],str(o.BASE),"clipped")]
        np.testing.assert_allclose([scores["separate"]["F0"][0],scores["merged"]["F0"][0],
                                    scores["merged"]["F0"][1]],
                                   expected[["separate","merged","denominator"]].to_numpy(float),
                                   rtol=2e-12,atol=2e-13)
        for method in METHODS:
            ls,ds=scores["separate"][method]
            lm,dm=scores["merged"][method]
            assert ds==dm and ds>0
            self.rows["pairwise_grouping_results"].append(dict(**meta,objective=method,separate=ls,merged=lm,
                delta=ls-lm,normalized_delta=(ls-lm)/ds,preference=preference(ls,lm,ds)))
        if meta["dataset"]=="real" or (meta["dataset"]=="synthetic"):
            self.figcases[meta["case"]]=(target,domain,radius,predictions)

    def hypothesis(self,meta,h,layout,warm,p,domain,radius,seeds,labels,truth,obs,valid,competitors,frozen,context):
        pa,i=np.where(domain)
        y=p[domain]
        y_radius=radius[i]
        groups=[[seeds[k] for k in g] for g in layout]
        warm_maps=o.maps(warm,radius)
        previous=None
        models={}
        scores={}
        reference=sorted(k for g in layout for k in g)
        regions=peak_regions(p,radius,[seeds[k] for k in reference])
        for method in METHODS:
            if method=="F0":
                params=warm
                _,ref,lo,hi,_=setup(pa,y_radius,y,groups)
                bound=warm.copy()
                bound[:,1]=circular_pa_diff_deg(bound[:,1],ref)
                bound=bound.ravel()
                info=dict(initial=np.nan,final=np.nan,improvement=0,nfev=0,njev=0,seconds=0.,selected="SSE reference",
                          converged=True,starts=0,messages="",bound_flags=(np.isclose(bound,lo,rtol=0,atol=1e-7)|
                                                                           np.isclose(bound,hi,rtol=0,atol=1e-7)).reshape(-1,7))
            elif len(layout)==1 and previous is not None:
                params,record=previous
                info=dict(record,nfev=0,njev=0,seconds=0.,starts=0,selected="reuse F1",messages="")
            else:
                params,info=optimize(y,pa,y_radius,groups,warm,method)
                if len(layout)==1:
                    previous=(params,info)
            model=o.maps(params,radius)
            arrays,totals,base=a.areas(y,model[:,domain])
            evals=dict(zip(METRICS,[*base,base[1]+base[3]]))
            if method=="F0":
                info.update(initial=evals["F0"],final=evals["F0"])
            if len(layout)==1:
                assert evals["F1"]==evals["F2"]==evals["F3"]==evals["F4"]
            np.testing.assert_allclose(evals["F3"]-evals["F1"],totals["additional_penalty"],atol=1e-10)
            if method!="F0":
                np.testing.assert_allclose(evals[method],info["final"],rtol=1e-9,atol=1e-9)
            common=dict(**meta,hypothesis=h,objective=method)
            bounds=info["bound_flags"]
            self.rows["optimization_diagnostics"].append(dict(**common,**{k:v for k,v in info.items() if k!="bound_flags"},
                                                              bound_hits=int(bounds.sum())))
            for key,v in evals.items():
                den=float(y@y if key=="F0" else y.sum())
                self.rows["cross_evaluation_matrix"].append(dict(**common,evaluation=key,raw=v,normalized=v/den,
                                                               denominator=den,**totals))
                if key==method:
                    scores[method]=(v,den)
            for k,(group,old,new,flags) in enumerate(zip(layout,warm,params,bounds)):
                others=np.delete(model,k,axis=0)
                contribution=model[k] if not len(others) else np.maximum(model[k]-others.max(axis=0),0)
                region=np.logical_or.reduce([regions[reference.index(j)] for j in group])&domain
                self.rows["direct_fit_parameters"].append(dict(**common,component=k,members=str([labels[j] for j in group]),
                    **dict(zip(o.PARAMETERS,new)),bound_parameters=str(np.asarray(o.PARAMETERS)[flags].tolist())))
                initial_mass=warm_maps[k][domain].sum()
                final_mass=model[k][domain].sum()
                self.rows["component_degeneracy_diagnostics"].append(dict(**common,component=k,members=str([labels[j] for j in group]),
                    initial_amplitude=old[0],final_amplitude=new[0],initial_mass=initial_mass,final_mass=final_mass,
                    mass_ratio=final_mass/initial_mass if initial_mass else np.nan,
                    center_displacement_pa_deg=circular_pa_diff_deg(new[1],old[1]),center_displacement_r_px=new[2]-old[2],
                    initial_sigma_pa=old[3],final_sigma_pa=new[3],initial_sigma_r=old[4],final_sigma_r=new[4],
                    envelope_unique_mass=float(contribution[domain].sum()),seed_recovery=loss(p,model[k],region)["recovered_mass_fraction"]))
            reconstruction=model.max(axis=0) if method in ("F2","F3") else model.sum(axis=0)
            for j,region in zip(reference,regions):
                self.rows["seed_coverage_diagnostics"].append(dict(**common,region=str(labels[j]),
                    **loss(p,reconstruction,region&domain)))
            if meta["dataset"] in ("real","partition"):
                outer=[z for j,z in zip(reference,regions) if labels[j] in (7,8)]
                if outer:
                    self.rows["seed_coverage_diagnostics"].append(dict(**common,region="outer_combined",
                        **loss(p,reconstruction,np.logical_or.reduce(outer)&domain)))
            if truth is not None:
                for j,t in enumerate(truth):
                    share=np.divide(t,p,out=np.zeros_like(p),where=p>0)
                    row=loss(t,reconstruction*share,domain)
                    support=t>=t.max()/2
                    predicted=reconstruction*share>=t.max()/2
                    union=(support|predicted)&domain
                    self.rows["seed_coverage_diagnostics"].append(dict(**common,region=f"truth_{j+1}",
                        truth_half_peak_iou=float((support&predicted&domain).sum()/union.sum()) if union.any() else np.nan,**row))
            if context:
                self.patches(common,model,obs,valid,radius,labels,reference,competitors,frozen,context)
            models[method]=(model,params)
        return scores,models

    def patches(self,meta,model,obs,valid,radius,labels,reference,competitors,frozen,context):
        data,frame,i,baseline=context
        sample=PatchSampling((256,256),data.geometry.sx,data.geometry.sy,radius)
        support=sample.support(valid,frame["val"])
        detection=data.states[i]==1
        ids=np.array(list(range(100,100+len(model)))+[labels[j] for j in frozen])
        outputs=[]
        for method in ("I1","I3"):
            grid,*_=patch_ownership(obs,np.concatenate([model,competitors]),valid,sample,support,
                                   detection,ids,method=="I1")
            fitted=np.isin(grid,ids[:len(model)])
            refs=[labels[j] for j in reference]
            outer=np.isin(baseline[method],[t for t in refs if t!=9])
            trailing=(baseline[method]==9)&(9 in refs)
            other=(baseline[method]>0)&~(outer|trailing)
            self.rows["patch_ownership_diagnostics"].append(dict(**meta,ownership=method,
                outer_reference=int(outer.sum()),outer_retained=int((outer&fitted).sum()),
                trailing_reference=int(trailing.sum()),trailing_retained=int((trailing&fitted).sum()),
                competitor_absorbed=int((other&fitted).sum()),unassigned=int((detection&(grid==0)).sum()),
                **footprint_geometry(fitted.astype(int),support,sample,1)))
            outputs.append((method,grid))
        if meta["case"].endswith("7-8_vs_9") and meta["hypothesis"]=="merged":
            from matplotlib import pyplot as plt
            from experiments.ret_tracking.render_d2i_visualization_v2 import base, track_color, save
            fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained")
            axis=np.arange(64)*4+1.5
            for ax,(method,grid) in zip(axes,outputs):
                base(ax,frame)
                for k in np.unique(grid[grid>0]):
                    ax.contour(axis,axis,grid==k,levels=[.5],colors=["cyan" if k>=100 else track_color(k)])
                ax.set_title(f"{method} | {meta['objective']}")
            fig.suptitle(data.header(i))
            save(fig,self.figures/f"Pair36_merged_{meta['objective']}_rd.png")

    def real(self):
        from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs
        day,pair="20101212",36
        data=Inputs(day)
        directory=o.D2J/day
        fits=pd.read_csv(o.D2I/"tables"/f"{day}_fits.csv.gz").query("pair==36").sort_values("candidate")
        labels=fits.track_id.tolist()
        assert labels==[7,8,9,10]
        i=int(fits.frame.iloc[0])
        with np.load(directory/"display.npz") as f:
            slot=list(f["indices"]).index(i)
            valid=f["valid"][slot]
            radius=f["radius"]
            obs=np.where(valid,f["maps"][slot,0],0.).astype(float)
        seeds=list(fits[["seed_pa","seed_r_px"]].itertuples(index=False,name=None))
        archived=o.maps([json.loads(p) for p in fits.params],radius)
        context=(data,data.frame(i),i,{"I1":data.owners[1][i],"I3":data.owners[3][i]})
        metadata=self.fits.query("dataset=='real' and pair==36")
        import ast
        for name,table in metadata.groupby("case",sort=False):
            rec=table.iloc[0]
            meta=dict(case=name,dataset="real",category=rec.category,pair=36)
            a_index=[labels.index(t) for t in ast.literal_eval(rec.group_a)]
            b_index=[labels.index(t) for t in ast.literal_eval(rec.group_b)]
            self.case(meta,obs,valid,radius,seeds,labels,a_index,b_index,archived,patch_context=context)
        hypotheses={}
        target=np.maximum(obs-archived[3],0)
        domain=o.fit_domains(seeds,[0,1,2],valid,radius)[1][o.BASE]
        layouts=([[0],[1],[2]],[[0,1],[2]],[[0,2],[1]],[[1,2],[0]],[[0,1,2]])
        names=("7 | 8 | 9","78 | 9","79 | 8","89 | 7","789")
        sources=(None,"7-8_vs_9","7-9_vs_8","8-9_vs_7","7-8_vs_9")
        for layout,name,source in zip(layouts,names,sources):
            meta=dict(case="Pair36_partitions",dataset="partition",category="working same CME",pair=36)
            if source is None:
                fit,_=fit_layout(target,domain,radius,seeds,layout)
                warm=fit.params
            else:
                read=metadata[metadata.case.str.endswith(source)&metadata.hypothesis.eq(
                    "merged" if len(layout)==1 else "separate")]
                warm=read[list(o.PARAMETERS)].to_numpy()
            scores,hypotheses[name]=self.hypothesis(meta,name,layout,warm,target,domain,radius,seeds,labels,
                                                   None,obs,valid,archived[3:], [3],context)
            for key,(value,den) in scores.items():
                self.rows["three_seed_partition_results"].append(dict(partition=name,objective=key,raw=value,
                                                                        normalized=value/den,denominator=den))
        draw_models(self.figures/"Pair36_three_seed_partitions.png",target,domain,radius,hypotheses)


def preference(s,m,den):
    delta=s-m
    return "tie" if abs(delta)<=np.finfo(float).eps*max(s,m,den) else "merge" if delta>0 else "separate"


def draw_models(path,p,domain,radius,hypotheses):
    from matplotlib import pyplot as plt
    names=list(hypotheses)
    fig,axes=plt.subplots(5,len(hypotheses)+1,figsize=(3*(len(hypotheses)+1),12),layout="constrained",squeeze=False)
    angles,ri=np.where(domain)
    pa,r=np.arange(angles.min(),angles.max()+1), np.arange(ri.min(),ri.max()+1)
    box=np.ix_(pa,r)
    high=max(p[domain].max(),*[model.sum(axis=0)[domain].max() for h in hypotheses.values() for model,_ in h.values()])
    for row,key in enumerate(METHODS):
        for col,name in enumerate(["Observed",*names]):
            ax=axes[row,col]
            if col==0:
                z=p
            else:
                model,params=hypotheses[name][key]
                z=model.max(axis=0) if key in ("F2","F3") else model.sum(axis=0)
            im=ax.pcolormesh(pa,radius[r],np.where(domain,z,np.nan)[box].T,shading="nearest",vmin=0,vmax=high,cmap="magma")
            if col:
                for g,param in zip(model,params):
                    if g[box].max()>0:
                        ax.contour(pa,radius[r],g[box].T,levels=[g[box].max()*.5],colors="cyan",linewidths=.65)
                        line=centerline(pa,param)
                        line[np.abs(circular_pa_diff_deg(pa,param[1]))>param[3]]=np.nan
                        ax.plot(pa,line,color="white",lw=.5)
            ax.set(title=f"{key} | {name}",ylim=(radius[r[0]],radius[r[-1]]))
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label="Evidence")
    fig.savefig(path,dpi=95)
    plt.close(fig)


def synthetic(experiment):
    originals={c["id"]:c for c in [*o.build_15_cases(),*o.controlled_cases()]}
    radius,_,_=o._grid()
    for name,table in experiment.fits.query("dataset!='real'").groupby("case",sort=False):
        row=table.iloc[0]
        meta=dict(case=name,dataset=row.dataset,category=row.category,pair=0)
        if row.dataset=="sweep":
            if row.separation_deg not in (4,20,28,96,120):
                continue
            meta.update(separation_deg=row.separation_deg,amplitude_ratio=row.amplitude_ratio)
            params=table.query("hypothesis=='separate'")[list(o.PARAMETERS)].to_numpy()
            truth=o.maps(params,radius)
            obs=truth.sum(axis=0)
            valid=np.ones_like(obs,bool)
            seeds=params[:,1:3].tolist()
        else:
            c=originals[name]
            obs,valid,seeds,truth=c["obs"].astype(float),c["val"],list(zip(c["pa"],c["r"])),c.get("truth")
        experiment.case(meta,obs,valid,radius,seeds,[1,2],[0],[1],truth=truth)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    wall=perf_counter()
    out=OUT/args.run_id
    experiment=Experiment(out)
    checks=a.math_controls()
    by_control={row["control"]:row for row in checks}
    observed_sum,observed_envelope=by_control["P=S"],by_control["P=E"]
    assert observed_sum["A4"]>observed_sum["A1"]+observed_sum["duplicate"]
    assert observed_envelope["A4"]<observed_envelope["A1"]+observed_envelope["duplicate"]
    checks.append(dict(control="F3 below F4 when P=E; F3 above F4 when P=S",passed=True))
    pd.DataFrame(checks).to_csv(out/"mathematical_verification.csv",index=False)
    synthetic(experiment)
    experiment.real()
    for name,rows in experiment.rows.items():
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    table=pd.DataFrame(experiment.rows["pairwise_grouping_results"])
    table.query("dataset=='sweep'").to_csv(out/"separation_controls.csv",index=False)
    table.query("dataset=='synthetic'").groupby(["category","objective","preference"]).size().rename("count").reset_index().to_csv(
        out/"synthetic_grouping_summary.csv",index=False)
    for case,(p,domain,radius,models) in experiment.figcases.items():
        draw_models(experiment.figures/f"{case}.png",p,domain,radius,models)
    render_diagnostics(experiment)
    with ZipFile(out/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as archive:
        for f in sorted(experiment.figures.glob("*.png")):
            archive.write(f,f.name)
    runtime=dict(seconds=perf_counter()-wall,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 pairwise_cases=table.case.nunique())
    (out/"runtime.json").write_text(json.dumps(runtime,indent=2))
    print(runtime)


def render_diagnostics(experiment):
    from matplotlib import pyplot as plt
    name="20101212_p036_7-8_vs_9"
    p,d,r,models=experiment.figcases[name]
    sm,_,_=a.areas(p,models["separate"]["F3"][0])
    mm,_,_=a.areas(p,models["merged"]["F3"][0])
    fields=("under_envelope","over_envelope","duplicate")
    o.six_maps(experiment.figures/"Pair36_F3_evidence_diagnostics.png",
        [x[f] for x in (sm,mm) for f in fields],d,r,
        ["Separate unexplained","Separate excess","Separate duplicate","Merged unexplained","Merged excess","Merged duplicate"],
        ["residual","residual","dup"]*2)
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    optimization=pd.DataFrame(experiment.rows["optimization_diagnostics"]).query("case==@name and objective!='F0'")
    components=pd.DataFrame(experiment.rows["component_degeneracy_diagnostics"]).query("case==@name")
    seeds=pd.DataFrame(experiment.rows["seed_coverage_diagnostics"]).query("case==@name and hypothesis=='merged'")
    for h,g in optimization.groupby("hypothesis"):
        axs[0,0].plot(g.objective,g.initial,"--o",label=h+" start")
        axs[0,0].plot(g.objective,g.final,"-o",label=h+" end")
    axs[0,0].legend()
    axs[0,0].set_title("Exact objective (each method's own definition)")
    for region,g in seeds.groupby("region"):
        axs[0,1].plot(g.objective,g.recovered_mass_fraction,".-",label=region)
    axs[0,1].set_title("Merged seed-region recovery")
    axs[0,1].legend()
    for (h,k),g in components.groupby(["hypothesis","component"]):
        axs[1,0].plot(g.objective,g.final_amplitude,".-",label=f"{h} {k}")
        axs[1,1].plot(g.objective,g.final_sigma_r,".-",label=f"{h} {k}")
    axs[1,0].set_title("Amplitude")
    axs[1,1].set_title("Radial width (px)")
    axs[1,1].legend()
    fig.savefig(experiment.figures/"Pair36_component_diagnostics.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    main()
