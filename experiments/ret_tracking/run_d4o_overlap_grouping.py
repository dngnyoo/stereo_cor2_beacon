"""Compare fixed H2 overlap losses using saved R0 evidence and existing solvers."""
import argparse
import ast
from itertools import combinations
import json
from pathlib import Path
import resource
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking.d2h_curved_gaussian import gaussian, loss, peak_regions
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, footprint_geometry
from experiments.ret_tracking.d2j_whole_cme_h2 import BASE, fit_domains, fit_layout, patch_ownership
from experiments.ret_tracking.d4o_overlap_loss import compare_losses, overlap_stats
from experiments.ret_tracking.run_d2g_synthetic_validation import _grid, build_15_cases
from experiments.ret_tracking.run_d2h_synthetic_validation import controlled_cases
from experiments.ret_tracking.run_d2i_patch_ownership import OUT as D2I
from experiments.ret_tracking.run_d2j_whole_cme_h2 import OUT as D2J

OUT = D2I.parent/"ret_d4_overlap_weighted_grouping"
PARAMETERS = ("amplitude","center_pa","center_r_px","sigma_pa","sigma_r_px","b","c")
CONTROLS = {"20240503": {17:[(2,3),(1,3),(2,4)],137:[(13,14)]},
            "20240510": {132:[(18,19)],137:[(18,20),(18,21),(21,22)]}}


def maps(params, radius):
    return np.stack([gaussian(np.arange(360)[:,None], radius[None,:], p) for p in params])


def six_maps(path, data, domain, radius, titles, limit_groups):
    fig, axes = plt.subplots(2,3,figsize=(12,7),layout="constrained")
    pa = np.where(domain)[0]
    dr = float(radius[1]-radius[0])
    # Roll the display to keep the selected circular arc contiguous.
    angles = np.unique(pa)
    gaps = np.diff(np.r_[angles,angles[0]+360])
    shift = int(angles[(np.argmax(gaps)+1)%len(angles)])
    shown = np.roll(domain,-shift,axis=0)
    ix, iy = np.where(shown)
    sx, sy = slice(ix.min(),ix.max()+1),slice(iy.min(),iy.max()+1)
    for ax,layers,title,group in zip(axes.flat,data,titles,limit_groups):
        if layers.ndim==1:
            ax.bar(np.arange(6),layers,color=np.where(layers>0,"tab:red","tab:blue"))
            ax.set(xticks=np.arange(6),xticklabels=[f"L{i}" for i in range(6)],title=title)
            ax.axhline(0,color="black",lw=.6)
            continue
        collection=[np.abs(x[domain]).max(initial=0.) for x,g in zip(data,limit_groups) if g==group]
        high=max(collection) or 1.
        v=np.roll(np.where(domain,layers,np.nan),-shift,axis=0)[sx,sy]
        im=ax.imshow(v.T,origin="lower",aspect="auto",vmin=-high if group=="signed" else 0,vmax=high,
                     cmap="RdBu_r" if group=="signed" else "magma",interpolation="nearest",
                     extent=(sx.start+shift-.5,sx.stop+shift-.5,radius[sy.start]-dr/2,radius[sy.stop-1]+dr/2))
        if title=="Fixed overlap W" and high>0 and np.nanmax(v)>0:
            ax.contour(np.arange(sx.start,sx.stop)+shift,radius[sy],v.T,
                       levels=np.nanmax(v)*np.array([.1,.5]),colors="white",linewidths=.55)
        ax.set(title=title,xlabel="Unwrapped PA (deg)",ylabel="Radius (px)")
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle(path.stem)
    fig.savefig(path,dpi=105)
    plt.close(fig)


class Experiment:
    def __init__(self, directory):
        self.directory=directory
        self.figures=directory/"figures"
        self.figures.mkdir(parents=True,exist_ok=False)
        self.loss_rows=[]
        self.overlaps=[]
        self.coverage=[]
        self.fits=[]
        self.patches=[]
        self.orders=[]
        self.sweep=[]
        self.skips=[]

    def case(self, meta, obs, valid, radius, seeds, labels, first, second, archived=None,
             saved=None, patch_context=None, truth=None, render=False):
        started=perf_counter()
        reference=sorted(first+second)
        selected, domains=fit_domains(seeds,reference,valid,radius)
        frozen_indices=[i for i in range(len(seeds)) if i not in reference]
        # All outside candidates retain their archived maps in both hypotheses.
        # The common ROI includes nearby competitors per D2-J; the remaining tails are retained too.
        competitors=archived[frozen_indices] if frozen_indices else np.zeros((0,*obs.shape))
        background=competitors.sum(axis=0)
        target=np.maximum(obs-background,0)
        models=[]
        params=[]
        for hypothesis,layout in (("separate",[first,second]),("merged",[reference])):
            key=tuple(tuple(g) for g in layout)
            existing=(saved or {}).get(key) if not frozen_indices else None
            if existing is None:
                fit, prediction=fit_layout(target,domains[BASE],radius,seeds,layout)
                par=fit.params
                fit_meta=dict(source="new D2-J additive solver",seconds=fit.seconds,converged=fit.converged,
                              evaluations=fit.evaluations,any_bound=fit.at_bound)
            else:
                par, fit_meta=existing
                prediction=maps(par,radius)
            models.append(prediction)
            params.append(par)
            for group,p in zip(layout,par):
                self.fits.append(dict(**meta,hypothesis=hypothesis,members=json.dumps([labels[i] for i in group]),
                                      **fit_meta,**dict(zip(PARAMETERS,p))))
        a,b=models[0]
        m=models[1][0]
        # Evaluate unit-peak shapes from the parameterization, including zero-amplitude fits.
        unit=params[0].copy()
        unit[:,0]=1.
        ua,ub=maps(unit,radius)
        weights={"amplitude":(a,b),"shape":(ua,ub)}
        plot_values=None
        for margin,domain in domains.items():
            for kind,(x,z) in weights.items():
                w=np.minimum(x,z)
                stats=overlap_stats(x,z,domain)
                self.overlaps.append(dict(**meta,margin=str(margin),weight=kind,**stats,
                                          valid_cells=int(domain.sum()),competitors=len(frozen_indices),
                                          nearby_competitors=len(selected)))
                for subtraction,y in (("clipped",target),("none",obs)):
                    common=dict(**meta,margin=str(margin),weight=kind,subtraction=subtraction)
                    values=compare_losses(y,a,b,m,domain,w,(x[domain]+z[domain]).sum())
                    self.loss_rows.extend(dict(**common,**v) for v in values)
                    if margin==BASE and kind=="amplitude" and subtraction=="clipped":
                        plot_values=values
                    if margin==BASE and subtraction=="clipped" and "separation_deg" in meta:
                        self.sweep.extend(dict(**common,**stats,**v) for v in values)
        domain=domains[BASE]
        for name,region_obs,region in [("whole",target,domain),("full_valid",target,valid),
                         *[(str(labels[i]),target,domain&z) for i,z in
                           zip(reference,peak_regions(target,radius,[seeds[i] for i in reference]))]]:
            self.cover(meta,name,region_obs,region,a+b,m)
        if truth is not None:
            for j,y in enumerate(truth):
                prop=np.divide(y,obs,out=np.zeros_like(obs),where=obs>0)
                self.cover(meta,f"truth_{j+1}",y,domain,(a+b)*prop,m*prop)
        if patch_context is not None:
            self.patch(meta,obs,valid,models,competitors,labels,first,second,frozen_indices,patch_context,render)
        if render:
            path=self.figures/f"{meta['case']}_models.png"
            six_maps(path,[target,a,b,np.minimum(a,b),a+b,m],domain,radius,
                     ["Pair target P","Separate A","Separate B","Fixed overlap W","Separate additive","Merged"],
                     ["evidence","evidence","evidence","weight","evidence","evidence"])
            independent=(target-a)**2+(target-b)**2
            merged=(target-m)**2
            w=np.minimum(a,b)
            delta=np.array([v["normalized_delta"] for v in plot_values])
            six_maps(self.figures/f"{meta['case']}_loss.png",
                     [independent,merged,w*independent,w*merged,w*(independent-merged),delta],domain,radius,
                     ["Independent separate","Merged squared error","L2 separate","L2 merged",
                      "L2 local delta","Normalized L0–L5 delta"],
                     ["raw","raw","weighted","weighted","signed","bar"])
        print(f"{meta['case']}: {perf_counter()-started:.3f}s",flush=True)
        return {v["loss"]:v["preference"] for v in plot_values}

    def cover(self,meta,name,target,region,separate,merged):
        for hypothesis,prediction in (("separate",separate),("merged",merged)):
            y,p=target[region],prediction[region]
            self.coverage.append(dict(**meta,region=name,hypothesis=hypothesis,**loss(target,prediction,region),
                                      absolute_error=np.abs(y-p).sum(),explained_mass=np.minimum(y,p).sum(),
                                      residual_mass=np.maximum(y-p,0).sum(),
                                      underestimate_mass=np.maximum(y-p,0).sum()))

    def patch(self,meta,obs,valid,models,competitors,labels,first,second,frozen,context,render):
        data,frame,i,radius,prior=context
        center=data.geometry
        sampler=PatchSampling((256,256),center.sx,center.sy,radius)
        support=sampler.support(valid,frame["val"])
        detected=data.states[i]==1
        references=[labels[k] for k in first+second]
        panels=[]
        for mode in ("normalized","residual"):
            reference=prior[mode]
            outer=np.isin(reference,[t for t in references if t!=9]) if meta["day"]=="20101212" else np.isin(reference,references)
            trailing=(reference==9)&(9 in references) if meta["day"]=="20101212" else np.zeros_like(outer)
            unrelated=(reference>0)&~(outer|trailing)
            for hypothesis,components in zip(("separate","merged"),models):
                n=len(components)
                ids=([max(labels)+1,max(labels)+2][:n])+[labels[j] for j in frozen]
                grid,*_=patch_ownership(obs,np.concatenate([components,competitors]),valid,sampler,
                                       support,detected,np.asarray(ids),mode=="normalized")
                mask=np.isin(grid,ids[:n])
                geo=footprint_geometry(mask.astype(np.int32),support,sampler,1)
                panels.append((mode,hypothesis,grid,ids[:n]))
                self.patches.append(dict(**meta,method=mode,hypothesis=hypothesis,owned=int(mask.sum()),
                    outer_reference=int(outer.sum()),outer_retained=int((outer&mask).sum()),
                    trailing_reference=int(trailing.sum()),trailing_retained=int((trailing&mask).sum()),
                    combined_reference=int((outer|trailing).sum()),combined_retained=int(((outer|trailing)&mask).sum()),
                    competitor_reference=int(unrelated.sum()),competitor_absorbed=int((unrelated&mask).sum()),
                    **geo))
        if render and meta["pair"] in (36,132,137):
            from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection, save, track_color
            fig,axes=plt.subplots(2,3,figsize=(12,8),layout="constrained")
            coord=np.arange(64)*4+1.5
            for ax in axes.flat:
                base(ax,frame)
            axes[0,0].set_title("Canonical RD")
            detection(axes[1,0],data.states[i],data.meta)
            for ax,(mode,hypothesis,grid,ids) in zip(axes[:,1:].flat,panels):
                for tid in np.unique(grid):
                    if tid>0:
                        color=["cyan","lime"][ids.index(tid)] if tid in ids else track_color(int(tid))
                        ax.contour(coord,coord,grid==tid,levels=[.5],colors=[color],linewidths=.9)
                ax.set_title(f"{mode} / {hypothesis}")
            fig.suptitle(f"{data.header(i)} | {meta['case']}")
            save(fig,self.figures/f"{meta['case']}_rd.png")

    def write(self):
        for name,values in (
            ("pairwise_loss_comparison",self.loss_rows),("overlap_diagnostics",self.overlaps),
            ("seed_coverage_diagnostics",self.coverage),("fit_log",self.fits),
            ("patch_ownership_diagnostics",self.patches),("grouping_order_diagnostics",self.orders),
            ("synthetic_separation_sweep",self.sweep),("skipped_cases",self.skips)):
            pd.DataFrame(values).to_csv(self.directory/f"{name}.csv",index=False)
        with ZipFile(self.directory/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as archive:
            for path in sorted(self.figures.glob("*.png")):
                archive.write(path,path.name)


def archived_fit(table,pair):
    result={}
    current=table[table.pair.eq(pair)&table.margin.eq(str(BASE))]
    for _,rows in current.groupby("variant",sort=False):
        rows=rows.sort_values("component")
        layout=tuple(tuple(ast.literal_eval(x)) for x in rows.members)
        result[layout]=(rows[list(PARAMETERS)].to_numpy(),dict(source="archived D2-J",seconds=0.,
            converged=bool(rows.converged.all()),evaluations=int(rows.evaluations.iloc[0]),
            any_bound=bool(rows.any_bound.any())))
    return result


def run_real(experiment):
    from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs

    for day in ("20101212",*CONTROLS):
        directory=D2J/day
        data=Inputs(day)
        fits=pd.read_csv(D2I/"tables"/f"{day}_fits.csv.gz")
        history=pd.read_csv(directory/"h2.csv.gz")
        with np.load(directory/"display.npz") as f:
            displayed,display_valid,indices=f["maps"][:,0],f["valid"],list(f["indices"])
        prior={mode:np.load(directory/f"J0_{mode}_patch_owners.npy",mmap_mode="r")
               for mode in ("normalized","residual")}
        pairs=range(34,45) if day=="20101212" else CONTROLS[day]
        for pair in pairs:
            saved=fits[fits.pair.eq(pair)].sort_values("candidate")
            labels=saved.track_id.tolist()
            assert len(labels)==len(set(labels))
            i=int(saved.frame.iloc[0])
            slot=indices.index(i)
            assert list(saved.candidate)==list(range(len(labels)))
            assert data.frame(i)["pair_idx"]==pair
            assert pd.Timestamp(saved.timestamp.iloc[0],tz="UTC")==data.frame(i)["timestamp"]
            with np.load(directory/"q"/f"pair_{pair:03}.npz") as q:
                observed=np.max(np.nan_to_num(q["q_out"]),axis=2)
                valid=q["valid"]
                radius=q["radius_px"]
            np.testing.assert_array_equal(valid,display_valid[slot])
            np.testing.assert_allclose(observed[valid],displayed[slot][valid],rtol=1e-6,atol=1e-7)
            obs=np.where(valid,displayed[slot],0.).astype(float)
            seeds=list(saved[["seed_pa","seed_r_px"]].itertuples(index=False,name=None))
            archived=maps(np.asarray([json.loads(p) for p in saved.params]),radius)
            prior_case={mode:grid[slot] for mode,grid in prior.items()}
            for mode,expected in (("normalized",data.owners[1]),("residual",data.owners[3])):
                np.testing.assert_array_equal(prior_case[mode],expected[i])
            context=(data,data.frame(i),i,radius,prior_case)
            reusable=archived_fit(history,pair)

            def case(a,b,category,render):
                name=f"{day}_p{pair:03}_{'-'.join(map(str,a))}_vs_{'-'.join(map(str,b))}"
                meta=dict(case=name,dataset="real",day=day,pair=pair,category=category,group_a=str(a),
                          group_b=str(b),timestamp=str(data.frame(i)["timestamp"]))
                return experiment.case(meta,obs,valid,radius,seeds,labels,
                    [labels.index(t) for t in a],[labels.index(t) for t in b],archived,reusable,context,render=render)

            if day!="20101212":
                for a,b in CONTROLS[day][pair]:
                    case((a,),(b,),"membership uncertain",True)
                continue
            reference=(7,8,9)
            alternatives=list(combinations(reference,2))
            nearby=[(t,c) for c in (10,11) if c in labels for t in reference]
            for a,b in [*alternatives,*nearby]:
                if a not in labels or b not in labels:
                    experiment.skips.append(dict(day=day,pair=pair,group_a=a,group_b=b,reason="missing observed seed"))
                    continue
                category="working same CME" if a in reference and b in reference else "neighbor membership uncertain"
                case((a,),(b,),category,pair in (34,36,39,42,43) or (a,b)==(7,8))
            if all(t in labels for t in reference):
                for a,b in alternatives:
                    rest=next(t for t in reference if t not in (a,b))
                    case((a,b),(rest,),"grouping order second stage",pair in (36,42))
            else:
                experiment.skips.append(dict(day=day,pair=pair,group_a="7/8/9",group_b="",
                                             reason="missing seed for complete three-way comparison"))
    df=pd.DataFrame(experiment.loss_rows)
    df=df[df.dataset.eq("real") & df.category.eq("grouping order second stage")]
    keys=["margin","weight","subtraction","loss"]
    all_losses=pd.DataFrame(experiment.loss_rows).set_index(["case",*keys])
    for row in df.itertuples():
        first=ast.literal_eval(row.group_a)
        prior=f"{row.day}_p{row.pair:03}_{first[0]}_vs_{first[1]}"
        init=all_losses.loc[(prior,*[getattr(row,k) for k in keys])]
        experiment.orders.append(dict(day=row.day,pair=row.pair,first=row.group_a,then=row.group_b,
            **{k:getattr(row,k) for k in keys},first_preference=init.preference,second_preference=row.preference,
            first_delta=init.delta,second_delta=row.delta,
            consolidates_both=init.preference==row.preference=="merge"))


def run_synthetic(experiment):
    radius,pa,r=_grid()
    cases=[c for c in build_15_cases() if c["id"][3:5] in {"02","05","06","09","10","14"}]
    cases.extend(c for c in controlled_cases() if c["id"] in {"H-multi_peak","H-neighbors","H-outer_trailing","H-weak"})
    for c in cases:
        category=("same CME layout" if c["id"] in {"H-multi_peak","H-outer_trailing"} or
                  c["id"][3:5] in {"02","09","10"} else "independent")
        meta=dict(case=c["id"],dataset="synthetic",day="",pair=0,category=category,group_a="(1,)",group_b="(2,)")
        experiment.case(meta,c["obs"].astype(float),c["val"],radius,list(zip(c["pa"],c["r"])),
                        [1,2],[0],[1],truth=c.get("truth"),render=True)
    for ratio in (1.,.2):
        for separation in (4,12,20,28,40,56,72,96,120,150):
            params=np.array([[8.,180-separation/2,65,9,4,0,0],
                             [8*ratio,180+separation/2,65,9,4,0,0]])
            truth=maps(params,radius)
            obs=truth.sum(axis=0)
            valid=np.ones_like(obs,bool)
            meta=dict(case=f"sweep_{ratio:g}_{separation:03}",dataset="sweep",day="",pair=0,
                      category="independent",group_a="(1,)",group_b="(2,)",
                      separation_deg=separation,amplitude_ratio=ratio)
            experiment.case(meta,obs,valid,radius,params[:,1:3].tolist(),[1,2],[0],[1],truth=truth,
                saved={((0,),(1,)):(params,dict(source="analytic zero additive SSE",seconds=0.,
                        converged=True,evaluations=0,any_bound=False))})
    plot_sweep(experiment)


def plot_sweep(experiment):
    sweep=pd.DataFrame(experiment.sweep)
    fig,axes=plt.subplots(4,2,figsize=(12,13),layout="constrained",sharex=True)
    for j,(ratio,rows) in enumerate(sweep[sweep.weight.eq("amplitude")].groupby("amplitude_ratio",sort=False)):
        overlap=rows[rows.loss.eq("L0")]
        for ax,y,title in zip(axes[:2,j],("overlap_mass","overlap_iou"),("Overlap mass","Gaussian overlap IoU")):
            ax.semilogy(overlap.separation_deg,overlap[y],".-")
            ax.set_title(f"{title} | amplitude ratio {ratio:g}")
        for ax,key,title in zip(axes[2:,j],("delta","normalized_delta"),("Raw Δ by loss (units differ)","Normalized Δ")):
            for method,g in rows.groupby("loss"):
                ax.plot(g.separation_deg,g[key],".-",label=method)
            ax.axhline(0,color="gray",lw=.7)
            ax.set_title(title)
            ax.set_yscale("symlog",linthresh=.02)
        axes[2,j].legend(ncol=3,fontsize=8)
        axes[-1,j].set_xlabel("PA separation (deg)")
    fig.savefig(experiment.figures/"synthetic_separation_sweep.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    started=perf_counter()
    experiment=Experiment(OUT/args.run_id)
    run_synthetic(experiment)
    run_real(experiment)
    experiment.write()
    (experiment.directory/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        fit_calls=len({(r["case"],r["hypothesis"]) for r in experiment.fits if r["seconds"]>0}),
        cases=len({r["case"] for r in experiment.loss_rows})),indent=2))
